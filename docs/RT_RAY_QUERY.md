# VkSplat optional ray queries (WS4 feasibility port)

Research role: RG4 enabler. It matters to SceneWeave RG1/RG2 (appearance donors, free-space checks) only if it beats the
projective tests at matched inclusive GPU time (gate G-RT); this document only establishes feasibility and cost.

## Design

* `gs_pipeline.cpp`: `VK_KHR_acceleration_structure`, `ray_query`, `deferred_host_operations` and the
  AS / rayQuery / bufferDeviceAddress features are chained into `vkCreateDevice` **only when the physical device
  supports them** (`DeviceInfo::hasRayQuery`). `VKSPLAT_DISABLE_RT=1` forces the old device. Entry points come from
  `vkGetDeviceProcAddr`. `vksplat.VkSplat.has_ray_query()` reports whether the RT scene and its five shaders loaded.
* Buffers: `createBufferEx(size, buf, extra_usage, device_address)` adds usage bits and
  `VkMemoryAllocateFlagsInfo(DEVICE_ADDRESS)`. Only RT-owned buffers (AS storage, scratch, AABB / vertex / index /
  instance buffers) use it; all existing buffers are created exactly as before.
* `_ComputePipeline` got an optional `as_binding` (default -1): the descriptor layout, pool and set then include one
  `ACCELERATION_STRUCTURE_KHR` descriptor; `executeCompute` rewrites the set when `as_dirty` is set.
* `rt_scene.{h,cpp}` (`RTScene`, owned by `VulkanGSPipeline`, destroyed in `cleanup()` while the device is alive):
  * triangle BLAS from a numpy vertex/index upload (opaque geometry),
  * Gaussian AABB BLAS: kernel `rt_aabb.slang` reads the live `xyz_ws` / `rotations` / `scales_opacs` device buffers and
    writes one k-sigma (default 3) world AABB per splat, no readback. The engine stores *activated* values (linear
    scale std-dev, opacity in [0,1], un-normalized wxyz quaternion; log/logit exist only inside the optimizer's Adam
    state), so no activation is applied; the quaternion is normalized. Splats with opacity < `opacity_min`, non-finite
    parameters or a zero entry in the optional eligibility mask get a zero-extent box at their mean (valid leaf, never
    NaN) and are rejected by the query kernels anyway,
  * one persistent TLAS (capacity 2 instances, mask 0x1 triangles / 0x2 Gaussians, so its handle never changes)
    that is rebuilt after every BLAS change; the BLAS storage is owned by `RTScene`, so the TLAS never dangles,
  * rebuild and UPDATE refit (`ALLOW_UPDATE`, supported on RADV gfx1151). Storage is sized for ~1.25x the splat count
    so appends rebuild in place without reallocation.
* Query kernels (`rt_queries.slang`, inline `RayQuery`, ported from eligsir-native): `rt_nearest_hit`,
  `rt_gaussian_hit` (oriented Gaussian peak response, alpha >= 0.1, returns t, splat index, normal proxy = shortest
  axis facing the ray), `rt_free_space` (camera -> point; class 0 unknown / 1 occluded before the point / 2 supported
  within eps / 3 free-space violation, plus hit t), `rt_donor_query` (K tangent-plane rays around the sample normal,
  nearest Gaussian index + distance per ray). Inputs and outputs live in device buffers.
* Shaders are compiled by `compile_shaders.py` (new groups `rt_aabb.slang`, `rt_queries.slang`, shared
  `rt_common.slang`).

## Python API (`vksplat.VkSplat`)

`has_ray_query()`, `build_rt_triangles(vertices, indices, prefer_fast_trace=True)`,
`build_rt_gaussians(k_sigma=3, opacity_min=0.01, allow_update=True, prefer_fast_trace=False, alpha_min=0.1, max_updates=16)`,
`refit_rt_gaussians(force_rebuild=False) -> bool (True: in-place update; every `max_updates`+1-th refit is a rebuild)`, `set_rt_gaussian_mask(mask|None)`,
`rt_set_rays`, `rt_trace_nearest`, `rt_trace_gaussians`, `rt_free_space_check`, `rt_donor_query`, `rt_batch`,
`rt_get_timings()`. Free-space points are resident separately from the donor samples (`rt_free_space_check(points=...)`
no longer overwrites the donor sample points).
Query inputs may be passed as numpy (uploaded once, then resident) or omitted to reuse the resident ones;
`fetch=False` keeps the results on the device (the numpy readback is the explicit test/bench accessor).
`set_gauss_params` takes its arguments positionally in the C++ order (xyz, rotations, scales, opacities, sh).

## Numbers (AMD Radeon 8060S, RADV, Mesa 26.2.5; `benchmarks/rt_microbench_results.json`)

GPU timestamps, p50 over 20 warm reps (p95 in the JSON). Host load was high during the run (other sessions), so
treat p95 / wall numbers as pessimistic. Gaussian refit = AABB kernel + BLAS UPDATE + TLAS.

| Gaussians | build ms | in-place rebuild ms | refit ms | AS MB | query 4k / 50k / 200k rays ms |
|---|---|---|---|---|---|
| 10k | 0.18 | 0.18 | 0.10 | 2.0 | 0.07 / 0.20 / 0.62 |
| 50k | 0.32 | 0.32 | 0.14 | 9.9 | 0.07 / 0.27 / 0.96 |
| 100k | 0.46 | 0.39 | 0.18 | 19.8 | 0.08 / 0.34 / 1.27 |
| 300k | 1.41 | 1.31 | 0.63 | 59.5 | 0.12 / 0.62 / 2.24 |

| Triangles | build ms (BLAS+TLAS) | nearest-hit 4k / 50k / 200k rays ms |
|---|---|---|
| 10k | 0.49 | 0.03 / 0.07 / 0.19 |
| 100k | 1.14 | 0.05 / 0.15 / 0.44 |
| 300k | 2.92 | 0.08 / 0.37 / 1.32 |
| 1M | 10.06 | 0.12 / 0.70 / 2.45 |

Free-space check, 20k points x 8 cameras vs 100k triangles: 0.34 ms. Donor query, 10k samples x 8 rays vs 100k
Gaussians: 0.69 ms. Query times on uniformly random synthetic scenes; on a trained scene (100k overlapping splats from
a point-cloud init) a 50k-ray Gaussian trace took ~8 ms because rays cross many overlapping AABBs, so query cost is
data dependent. Contention (100k-splat trainer, sequential submits on the one queue): training step 8.3 ms alone,
refit + 50k-ray trace ~50 ms alone, both 57 ms, i.e. the RT work adds its own cost and nothing superlinear.

## Limitations

* Every single-op call (`refit_rt_gaussians`, `rt_trace_*`, ...) is its own submit + fence wait; use `rt_batch` for a
  tick (one submit, one fence). The legacy `rt_set_*` uploads (`uploadDeviceSlice`) and the numpy accessors synchronize by
  design; `rt_batch` stages its inputs and readbacks inside its single submit instead.
* Buffer growth (`ensureBuffer`, `ensureAccel`) takes a `HostGuard`; steady-state calls with unchanged sizes allocate
  no device memory (`as_allocations` stays flat, covered by the stress test).
* GPU timestamps are only read when the op ran as its own batch; inside an outer batch they are -1.
* The BLAS covers every live splat above the opacity threshold; there is no per-state filter. Use
  `set_rt_gaussian_mask` (a host snapshot, must match the splat count) to keep predicted splats from being donors.
* Native sphere primitives are unsupported on RADV gfx1151, hence procedural AABBs with manual intersection.
* AABBs are opacity aware (`alpha_min`, default 0.1) and capped at `k_sigma`: queries with `alpha_thr < alpha_min` are
  refused (rebuild with a smaller `alpha_min`, 0 = plain `k_sigma` boxes). One cull mask per query type, no multi-hit
  compositing (nearest peak only).
* `compile_shaders.py` needs `glslc` for the radix-sort group; the RT groups were compiled with a driver that skips it
  and only the RT entries of `checksum.json` / `manifest.json` were refreshed.

## Performance pass (WS4 perf refinement; RG4 enabler, gate G-RT input)

Trained-scene case (`benchmarks/rt_microbench.py --perf-pass`): ScanNet++ snapshot, 129,276 real splats (activated
opacity from `scales_opacs[:, 3]`; the snapshot's `opacities` key is a constant), 50k camera-like rays, donor 10k x 8,
free space 20k points x 8 cameras vs a 100k-triangle mesh. Same box, host load average ~50, so absolute numbers are
pessimistic and noisy (the same build ranged 1.0-2.8 ms for the 50k-ray trace across minutes). Before = commit
9132f56, after = this pass; interleaved builds, 3 rounds x 20 warm reps, median over rounds of p50 / p95.
Raw rounds and the per-metric summary are in `rt_microbench_results.json` under `perf_pass`.

| Case (trained scene) | before GPU p50 / p95 ms | after GPU p50 / p95 ms | before wall p50 | after wall p50 |
|---|---|---|---|---|
| AABB + BLAS refit + TLAS | 0.25 / 0.25 | 0.24 / 0.31 | 0.44 | 0.42 |
| Gaussian nearest hit, 50k rays | 5.44 / 5.56 | 1.31 / 1.49 | 5.74 | 1.44 |
| Donor query, 10k x 8 | 7.49 / 7.95 | 2.90 / 4.82 | 7.58 | 3.06 |
| Free-space, 20k x 8 vs 100k tris | 0.23 / 0.23 | 0.24-0.59 (load noise, unchanged) | 0.27 | 0.3-0.7 |
| refit + 50k-ray trace (2 calls), wall | | | 5.63 | 1.91 |

Identical results: nearest-hit `t` is bit-equal on the 50k trained-scene rays and the donor distances on 80k rays;
13 (of 50k) / 37 (of 80k) splat indices differ, all on exact-`t` ties.

### What changed

* Candidate count (the cause of the slow trained-scene trace, not the AS build): the AABB of every splat is now
  `k_i = min(k_sigma, sqrt(2 ln(opacity_i / alpha_min))) * 1.002 + 1e-3` sigmas, the exact bound of
  `{alpha >= alpha_min}`; splats below `alpha_min` get a zero box. Valid for every query with `alpha_thr >= alpha_min`
  (default 0.1; smaller thresholds raise instead of silently missing hits). On a trained-like synthetic scene the
  50k-ray trace drops from 2.4 to 0.36 ms (6.6x), on the real snapshot 4.2x.
* Traversal: the Gaussian trace skips triangles (`RAY_FLAG_SKIP_TRIANGLES`), triangle queries force opaque and skip
  procedural primitives, the peak test rejects on `t*` before the cross product / `exp`, and every commit already
  shrinks `TMax`. Free-space keeps nearest-hit `t` (class 1 vs 3 and the reported `t` need the nearest hit), so
  accept-first-hit is not used; donor needs the nearest donor, so neither is it.
* One submit per tick: `rt_batch(refit, force_rebuild, queries=[...], fetch)` stages the inputs, refits, runs at most one
  query per kind (`gaussian`, `nearest`, `free_space`, `donor`) and copies the results into a host-visible buffer inside a
  single command buffer / fence (verified with the sync counters: `queue_submits == 1`). Results equal the legacy
  per-op calls bit for bit. GPU timestamps per phase and per query are in `rt_get_timings()` (`batch_gpu_ms`,
  `batch_ms_*`).
* Readback memory: the batch staging buffer prefers `HOST_CACHED` memory. Write-combined readbacks ran at ~100 MB/s
  (3 MB took ~25 ms).
* Host work per call: BLAS build-size queries are cached by (capacity, flags); the TLAS instance record is only
  rewritten when a BLAS address changes (an UPDATE refit skips the copy and one barrier).
* Hot-path audit of `git diff 5bf9e2d..HEAD`: the only change on the core engine path is the `as_dirty` flag test in
  `executeCompute` (false for every non-RT pipeline) and the optional descriptor binding; no new sync, allocation or
  per-item loop outside RT. RT recording functions contain no sync/readback/allocation (static guard in
  `test_rt_ray_query.py`).

### Inclusive per-tick cost, typical ECPR batch

Refit + Gaussian trace (10k rays) + donor (2k samples x 8) + free space (4k points x 4 cameras), new inputs every
tick, results read back to numpy: legacy per-op calls 4.6 ms wall p50 (6.7 ms before this pass) vs `rt_batch` 1.6 ms
(p95 4.0, load spikes). For the 50k / 10k x 8 / 20k x 8 tick the GPU time (1.3 + 2.9 + 0.3 ms plus 0.2 ms refit)
dominates and the batch only removes the extra submits (wall ~ GPU).

### Findings and remaining bottlenecks

* The "refit + trace ~50 ms" case (100k point-cloud-initialised splats, 50k rays, trained a few steps) is reproduced
  (182 ms before, 40 ms after on this loaded box) and was **BVH-topology drift, not the AS build and not queue
  sharing**: the BLAS was built when every splat sat at opacity 0.1, training then changed opacity / scale, and the UPDATE
  refit kept the stale build-time topology. Trace after UPDATE 245 ms before / 203 ms after this pass, after a rebuild
  19 ms before / **0.61 ms** after (`perf_pass.*.drift_after_training`). The opacity-aware boxes make a fresh build
  ~30x cheaper to trace, and the stale topology is the remaining 330x. Fix: `max_updates` (default 16) forces a full
  in-place rebuild (0.7 ms GPU on 129k splats, no allocation) after that many consecutive UPDATE refits; a training
  tick whose splats change substantially should pass `force_rebuild=True` (rebuild 0.7 ms vs refit 0.25 ms).
* Refit alone is cheap everywhere (0.2 ms GPU); the AS build is never the problem.
* `ALLOW_UPDATE` costs traversal quality even without drift: 50k-ray trace 1.05 ms with UPDATE-capable BVHs vs 0.70 ms when built without
  (PREFER_FAST_TRACE vs FAST_BUILD changes little). For 50k-ray ticks a rebuild (0.7 ms GPU) therefore costs about what
  refit (0.25 ms) + the slower traversal (+0.35 ms) does; refit pays off only for much smaller ray batches (not measured).
* Donor queries (2.9 ms for 80k short rays) remain the largest term: every ray starts inside the map's own overlapping
  Gaussians, so candidate counts stay high; a per-candidate precomputed inverse transform would trade memory for ALU.
* The box is shared (load average ~50): GPU clocks and queue time fluctuate 2-3x between runs of identical builds; use
  the `before`/`after` interleaving and the sync-counter / ratio guards instead of absolute wall times.
* G-RT is not decided here: these are RT-side costs only; the matched projective-test comparison needs the consuming
  SceneWeave experiment (RG2) and its predicted-prior workload.
