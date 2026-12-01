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
`build_rt_gaussians(k_sigma=3, opacity_min=0.01, allow_update=True, prefer_fast_trace=False)`,
`refit_rt_gaussians(force_rebuild=False) -> bool (True: in-place update)`, `set_rt_gaussian_mask(mask|None)`,
`rt_set_rays`, `rt_trace_nearest`, `rt_trace_gaussians`, `rt_free_space_check`, `rt_donor_query`, `rt_get_timings()`.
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

* Every public call is its own submit + fence wait (the existing VkSplat batching); no host sync happens *inside* a
  query, but a caller that needs zero waits has to wrap several ops in one outer command batch (not exposed to Python).
  Ray / point uploads (`uploadDeviceSlice`) and the numpy accessors synchronize by design (input / test boundary).
* Buffer growth (`ensureBuffer`, `ensureAccel`) takes a `HostGuard`; steady-state calls with unchanged sizes allocate
  no device memory (`as_allocations` stays flat, covered by the stress test).
* GPU timestamps are only read when the op ran as its own batch; inside an outer batch they are -1.
* The BLAS covers every live splat above the opacity threshold; there is no per-state filter. Use
  `set_rt_gaussian_mask` (a host snapshot, must match the splat count) to keep predicted splats from being donors.
* Native sphere primitives are unsupported on RADV gfx1151, hence procedural AABBs with manual intersection.
* Fixed 3-sigma AABBs: Gaussians whose alpha threshold needs > 3 sigma (not reachable with alpha >= 0.1, opacity <= 1)
  would be missed. One cull mask per query type, no multi-hit compositing (nearest peak only).
* `compile_shaders.py` needs `glslc` for the radix-sort group; the RT groups were compiled with a driver that skips it
  and only the RT entries of `checksum.json` / `manifest.json` were refreshed.
