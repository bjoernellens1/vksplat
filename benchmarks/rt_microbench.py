#!/usr/bin/env python3
"""Ray-query microbenchmark (rt_scene.cpp): build / refit / query cost of the Gaussian AABB BLAS and the triangle
BLAS on the local GPU, plus RT queries interleaved with a training step (contention).

GPU numbers are device timestamps of the op itself (rt_get_timings); `wall` numbers are the host time of the
whole call including submit + fence wait. p50/p95 over --reps warm repetitions (after --warmup discarded ones).
Usage: PYTHONPATH=<worktree>/vksplat python benchmarks/rt_microbench.py [--quick]
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
VK_DIR = Path(os.environ.get("VKSPLAT_PY_DIR") or REPO / "vksplat")   # build under test (A/B: point at another tree)
sys.path.insert(0, str(VK_DIR))
sys.path.insert(0, str(REPO / "sceneweave"))
import vksplat  # noqa: E402


def pct(x):
    x = np.asarray(x, dtype=np.float64)
    return {"p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)), "n": int(len(x))}


def timed(fn, reps, warmup, gpu_key=None, eng=None):
    gpu, wall = [], []
    for i in range(warmup + reps):
        t0 = time.perf_counter()
        fn()
        w = (time.perf_counter() - t0) * 1e3
        if i >= warmup:
            wall.append(w)
            if gpu_key:
                gpu.append(eng.rt_get_timings()[gpu_key])
    out = {"wall_ms": pct(wall)}
    if gpu_key:
        out["gpu_ms"] = pct(gpu)
    return out


def set_gaussians(m, n, seed=0):
    rng = np.random.default_rng(seed)
    spacing = 2.0 / n ** (1 / 3)
    xyz = rng.uniform(-1, 1, (n, 3)).astype(np.float32)
    rot = rng.normal(size=(n, 4)).astype(np.float32)
    sc = (rng.uniform(0.2, 0.5, (n, 3)) * spacing).astype(np.float32)
    op = rng.uniform(0.3, 1.0, (n, 1)).astype(np.float32)
    # positional: C++ order is (xyz, rotations, scales, opacities, sh)
    m.set_gauss_params(xyz, rot, sc, op, np.zeros((n, 16, 3), np.float32))
    return xyz


def rays(n, seed=1):
    rng = np.random.default_rng(seed)
    o = rng.normal(size=(n, 3)); o = 3.0 * o / np.linalg.norm(o, axis=1, keepdims=True)
    d = rng.uniform(-0.9, 0.9, (n, 3)) - o
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return o.astype(np.float32), d.astype(np.float32)


def mesh(nt, seed=2):
    rng = np.random.default_rng(seed)
    c = rng.uniform(-1, 1, (nt, 3))
    size = 1.0 / nt ** (1 / 3)
    v = (c[:, None, :] + rng.normal(scale=size, size=(nt, 3, 3))).reshape(-1, 3).astype(np.float32)
    return v, np.arange(3 * nt, dtype=np.uint32).reshape(nt, 3)


def bench_gaussians(m, sizes, ray_counts, reps, warmup, res):
    for n in sizes:
        set_gaussians(m, n)
        r = {}
        r["build_fast_trace"] = timed(lambda: m.build_rt_gaussians(3.0, 0.01, True, True), reps, warmup, "build_total_ms", m)
        r["build_fast_build_update"] = timed(lambda: m.build_rt_gaussians(3.0, 0.01, True, False), reps, warmup, "build_total_ms", m)
        r["build_phases_gpu_ms"] = {k: m.rt_get_timings()[k] for k in ("aabb_ms", "blas_ms", "tlas_ms")}
        r["rebuild_in_place"] = timed(lambda: m.refit_rt_gaussians(True), reps, warmup, "build_total_ms", m)
        r["refit_update"] = timed(lambda: m.refit_rt_gaussians(False), reps, warmup, "build_total_ms", m)
        r["refit_phases_gpu_ms"] = {k: m.rt_get_timings()[k] for k in ("aabb_ms", "blas_ms", "tlas_ms")}
        assert m.refit_rt_gaussians(False) is True
        r["as_bytes"] = m.rt_get_timings()["as_bytes"]
        r["query"] = {}
        for k in ray_counts:
            o, d = rays(k)
            m.rt_set_rays(o, d)
            r["query"][str(k)] = timed(lambda: m.rt_trace_gaussians(fetch=False), reps, warmup, "trace_ms", m)
        res["gaussians"][str(n)] = r
        print(f"gaussians {n}: build {r['build_fast_trace']['gpu_ms']['p50']:.2f} ms refit {r['refit_update']['gpu_ms']['p50']:.2f} ms",
              flush=True)


def bench_triangles(m, sizes, ray_counts, reps, warmup, res):
    for nt in sizes:
        v, f = mesh(nt)
        r = {}
        r["build_fast_trace"] = timed(lambda: m.build_rt_triangles(v, f, True), max(5, reps // 4) if nt >= 300_000 else reps,
                                      min(warmup, 2), "build_total_ms", m)
        r["build_phases_gpu_ms"] = {k: m.rt_get_timings()[k] for k in ("blas_ms", "tlas_ms")}
        r["query"] = {}
        for k in ray_counts:
            o, d = rays(k)
            m.rt_set_rays(o, d)
            r["query"][str(k)] = timed(lambda: m.rt_trace_nearest(fetch=False), reps, warmup, "trace_ms", m)
        res["triangles"][str(nt)] = r
        print(f"triangles {nt}: build {r['build_fast_trace']['gpu_ms']['p50']:.2f} ms", flush=True)


def bench_wsq(m, reps, warmup, res):
    """WS3 / WS2 shaped queries: free-space check (points x keyframes) and donor query (samples x K rays)."""
    v, f = mesh(100_000)
    m.build_rt_triangles(v, f)
    rng = np.random.default_rng(3)
    pts = rng.uniform(-1, 1, (20_000, 3)).astype(np.float32)
    cams = (3 * rng.normal(size=(8, 3))).astype(np.float32)
    m.rt_free_space_check(pts, cams, fetch=False)
    res["free_space"] = {"points": 20_000, "cameras": 8, "triangles": 100_000,
                         **timed(lambda: m.rt_free_space_check(fetch=False), reps, warmup, "trace_ms", m)}
    set_gaussians(m, 100_000)
    m.build_rt_gaussians(3.0, 0.01, True, False)
    p = rng.uniform(-0.8, 0.8, (10_000, 3)).astype(np.float32)
    nrm = rng.normal(size=(10_000, 3)).astype(np.float32)
    m.rt_donor_query(p, nrm, 8, max_dist=0.2, fetch=False)
    res["donor_query"] = {"samples": 10_000, "rays_per_sample": 8, "gaussians": 100_000,
                          **timed(lambda: m.rt_donor_query(num_rays=8, max_dist=0.2, fetch=False), reps, warmup, "trace_ms", m)}


def bench_contention(reps, warmup, n_points, res):
    import append_scenario as sc
    with tempfile.TemporaryDirectory() as td:
        ds = sc.build_dataset(Path(td) / "ds", n_points=n_points)
        m = sc.new_trainer(ds, Path(td) / "out")
        n_train = int(m.num_train)
        o, d = rays(50_000)
        m.build_rt_gaussians(3.0, 0.01, True, False)
        m.rt_set_rays(o, d)
        step = [0]

        def train():
            m.train_step(step[0] % n_train, step[0]); step[0] += 1

        def rt():
            m.refit_rt_gaussians(False)
            m.rt_trace_gaussians(fetch=False)

        def both():
            train(); rt()

        a = timed(train, reps, warmup)["wall_ms"]
        b = timed(rt, reps, warmup)["wall_ms"]
        c = timed(both, reps, warmup)["wall_ms"]
        res["contention"] = {
            "splats": n_points,
            "rays": 50_000, "train_step_wall_ms": a, "rt_refit_plus_trace_wall_ms": b,
            "train_then_rt_wall_ms": c,
            "overhead_vs_sum_p50_ms": c["p50"] - a["p50"] - b["p50"],
            "rt_added_to_train_p50_ms": c["p50"] - a["p50"],
        }
        print("contention", json.dumps(res["contention"]), flush=True)
        m.cleanup()


TRAINED_NPZ = Path("/home/bjoern/git/sceneweave-wt/phase34-ecpr/outputs/phase34/snapshots_t1/"
                   "scannetpp_0b031f3119/F40/snapshot/splats.npz")


def load_trained(m, path=TRAINED_NPZ):
    """Real trained map (ScanNet++ snapshot, ~129k splats). The snapshot's `opacities` key is a constant, so the
    activated opacity is read from `scales_opacs[:, 3]` (what the engine stores)."""
    z = np.load(path)
    xyz = np.ascontiguousarray(z["xyz_ws"], np.float32)
    so = z["scales_opacs"].astype(np.float32)
    rot = np.ascontiguousarray(z["rotations"], np.float32)
    # positional: C++ order is (xyz, rotations, scales, opacities, sh)
    m.set_gauss_params(xyz, rot, np.ascontiguousarray(so[:, :3]), np.ascontiguousarray(so[:, 3:4]),
                       np.ascontiguousarray(z["sh_coeffs"], np.float32))
    return xyz, rot, so


def trained_rays(xyz, n, seed=1):
    """Camera-like rays: a few viewpoints inside the map, directions toward random splats."""
    rng = np.random.default_rng(seed)
    lo, hi = xyz.min(0), xyz.max(0)
    cams = rng.uniform(lo + 0.3 * (hi - lo), hi - 0.3 * (hi - lo), (8, 3))
    o = cams[rng.integers(0, len(cams), n)]
    d = xyz[rng.integers(0, len(xyz), n)] - o + rng.normal(scale=0.02, size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return o.astype(np.float32), d.astype(np.float32), cams.astype(np.float32)


def shortest_axis_normals(rot, so):
    q = rot / np.linalg.norm(rot, axis=1, keepdims=True)
    r, x, y, z = q.T
    cols = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + r * z), 2 * (x * z - r * y)], 1),
                     np.stack([2 * (x * y - r * z), 1 - 2 * (x * x + z * z), 2 * (y * z + r * x)], 1),
                     np.stack([2 * (x * z + r * y), 2 * (y * z - r * x), 1 - 2 * (x * x + y * y)], 1)], 1)
    ax = np.argmin(so[:, :3], 1)
    return cols[np.arange(len(q)), ax].astype(np.float32)


def bench_trained(m, reps, warmup, res, label):
    """perf-pass case: real trained scene. AABB + refit, 50k-ray Gaussian nearest hit, donor query (10k x 8) and a
    free-space check (20k points x 8 cams vs a 100k-triangle mesh scaled to the map). GPU = device timestamps of the
    op, wall = host time of the whole call (submit + fence wait). If the batched API exists, the inclusive per-tick
    cost of one ECPR batch (refit + Gaussian trace + donor + free space) is measured as one submit."""
    xyz, rot, so = load_trained(m)
    n = len(xyz)
    out = {"splats": n, "opacity_p50": float(np.median(so[:, 3]))}
    m.build_rt_gaussians(3.0, 0.01, True, False)
    out["build"] = timed(lambda: m.build_rt_gaussians(3.0, 0.01, True, False), reps, warmup, "build_total_ms", m)
    out["refit"] = timed(lambda: m.refit_rt_gaussians(False), reps, warmup, "build_total_ms", m)
    out["refit_phases_gpu_ms"] = {k: m.rt_get_timings()[k] for k in ("aabb_ms", "blas_ms", "tlas_ms")}
    o, d, cams = trained_rays(xyz, 50_000)
    m.rt_set_rays(o, d)
    out["gauss_trace_50k"] = timed(lambda: m.rt_trace_gaussians(fetch=False), reps, warmup, "trace_ms", m)
    t, idx, _ = m.rt_trace_gaussians()
    out["gauss_trace_50k"]["hit_fraction"] = float((t >= 0).mean())
    out["refit_plus_trace_wall_ms"] = timed(lambda: (m.refit_rt_gaussians(False), m.rt_trace_gaussians(fetch=False)),
                                            reps, warmup)["wall_ms"]
    rng = np.random.default_rng(3)
    pts = xyz[rng.integers(0, n, 10_000)]
    nrm = shortest_axis_normals(rot, so)[rng.integers(0, n, 10_000)]
    m.rt_donor_query(pts, nrm, 8, max_dist=0.2, fetch=False)
    out["donor_10k_x8"] = timed(lambda: m.rt_donor_query(num_rays=8, max_dist=0.2, fetch=False), reps, warmup, "trace_ms", m)
    lo, hi = xyz.min(0), xyz.max(0)
    nt = 100_000
    c = rng.uniform(lo, hi, (nt, 3))
    v = (c[:, None, :] + rng.normal(scale=0.05, size=(nt, 3, 3))).reshape(-1, 3).astype(np.float32)
    f = np.arange(3 * nt, dtype=np.uint32).reshape(nt, 3)
    m.build_rt_triangles(v, f)
    fpts = rng.uniform(lo, hi, (20_000, 3)).astype(np.float32)
    m.rt_free_space_check(fpts, cams, fetch=False)
    out["free_space_20k_x8_100k_tris"] = timed(lambda: m.rt_free_space_check(fetch=False), reps, warmup, "trace_ms", m)
    ro, rd, _ = trained_rays(xyz, 10_000, seed=7)
    if hasattr(m, "rt_batch"):
        # sequential legacy calls (4 submits + 4 fences, resident inputs) vs the one-submit batch of the same tick
        seq = lambda: (m.refit_rt_gaussians(False), m.rt_trace_gaussians(fetch=False),
                       m.rt_donor_query(num_rays=8, max_dist=0.2, fetch=False), m.rt_free_space_check(fetch=False))
        out["sequential_refit_gauss_donor_freespace"] = timed(seq, reps, warmup)
        spec = [{"op": "gaussian", "alpha_thr": 0.1}, {"op": "donor", "num_rays": 8, "max_dist": 0.2},
                {"op": "free_space"}]
        run = lambda: m.rt_batch(refit=True, queries=spec, fetch=False)
        run()
        out["batch_refit_gauss_donor_freespace"] = timed(run, reps, warmup, "batch_gpu_ms", m)
        tm = m.rt_get_timings()
        out["batch_phases_gpu_ms"] = {k: tm[k] for k in ("aabb_ms", "blas_ms", "tlas_ms", "batch_gpu_ms",
                                                         "batch_ms_gaussian", "batch_ms_donor", "batch_ms_free_space")}
        fetch_run = lambda: m.rt_batch(refit=True, queries=spec, fetch=True)
        out["batch_with_fetch"] = timed(fetch_run, reps, warmup)
        # typical ECPR tick: new inputs every tick (2k donor samples x 8 rays, 4k free-space points x 4 cams, 10k rays)
        ecpr = [{"op": "gaussian", "origins": ro, "directions": rd, "alpha_thr": 0.1},
                {"op": "donor", "points": pts[:2000], "normals": nrm[:2000], "num_rays": 8, "max_dist": 0.2},
                {"op": "free_space", "points": fpts[:4000], "cameras": cams[:4]}]
        out["ecpr_tick_staged_inputs_with_fetch"] = timed(lambda: m.rt_batch(refit=True, queries=ecpr, fetch=True), reps, warmup)
    # Runs last (it replaces the resident rays / samples). Typical ECPR tick through the legacy per-op API: new inputs
    # every tick (10k rays, 2k donor samples x 8 rays, 4k free-space points x 4 cams), refit + 3 queries with readback.
    legacy_tick = lambda: (m.refit_rt_gaussians(False), m.rt_trace_gaussians(ro, rd),
                           m.rt_donor_query(pts[:2000], nrm[:2000], 8, max_dist=0.2),
                           m.rt_free_space_check(fpts[:4000], cams[:4]))
    legacy_tick()
    out["ecpr_tick_legacy_calls_with_fetch"] = timed(legacy_tick, reps, warmup)
    res.setdefault("perf_pass", {})[label] = out
    print(f"trained[{label}]", json.dumps({k: (v.get('wall_ms') if isinstance(v, dict) else v) for k, v in out.items()
                                           if k not in ('refit_phases_gpu_ms',)}, default=str)[:1500], flush=True)


def bench_drift(label, res, n_points=100_000, steps=10, rays_n=50_000, reps=5):
    """UPDATE-refit drift: the BVH is built from the point-cloud-initialised splats (all at opacity 0.1), the trainer then
    runs `steps` steps (opacities / scales change), and the 50k-ray trace is timed after (a) an UPDATE refit that keeps
    the stale build-time topology and (b) a full in-place rebuild. This is the regime of the 'contention' case."""
    import append_scenario as sc
    with tempfile.TemporaryDirectory() as td:
        ds = sc.build_dataset(Path(td) / "ds", n_points=n_points)
        m = sc.new_trainer(ds, Path(td) / "out")
        n_train = int(m.num_train)
        o, d = rays(rays_n)
        m.build_rt_gaussians(3.0, 0.01, True, False)
        m.rt_set_rays(o, d)
        for i in range(steps):
            m.train_step(i % n_train, i)
        m.refit_rt_gaussians(False)
        stale = timed(lambda: m.rt_trace_gaussians(fetch=False), reps, 1, "trace_ms", m)
        m.refit_rt_gaussians(True)
        fresh = timed(lambda: m.rt_trace_gaussians(fetch=False), reps, 1, "trace_ms", m)
        rebuild = timed(lambda: m.refit_rt_gaussians(True), reps, 1, "build_total_ms", m)
        res.setdefault("perf_pass", {}).setdefault(label, {})["drift_after_training"] = {
            "splats": n_points, "train_steps": steps, "rays": rays_n,
            "trace_after_update_refit": stale, "trace_after_rebuild": fresh, "rebuild_in_place": rebuild}
        print(f"drift[{label}] stale {stale['gpu_ms']['p50']:.2f} ms, rebuilt {fresh['gpu_ms']['p50']:.2f} ms", flush=True)
        m.cleanup()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perf-pass", metavar="LABEL", help="run only the trained-scene perf-pass case and merge it into "
                    "the results JSON under perf_pass[LABEL] (e.g. before / after)")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(REPO / "benchmarks" / "rt_microbench_results.json"))
    a = ap.parse_args()
    reps, warm = (5, 1) if a.quick else (max(a.reps, 20), a.warmup)
    m = vksplat.VkSplat()
    m.initialize(str(VK_DIR / "shader") + "/", -1)
    if not m.has_ray_query():
        sys.exit("device has no VK_KHR_ray_query")
    if a.perf_pass:
        out = Path(a.out)
        res = json.loads(out.read_text()) if out.exists() else {}
        bench_trained(m, reps, warm, res, a.perf_pass)
        m.cleanup()
        bench_drift(a.perf_pass, res, n_points=20_000 if a.quick else 100_000)
        out.write_text(json.dumps(res, indent=1))
        print("wrote", a.out)
        return
    res = {"device": "see log", "reps": reps, "gaussians": {}, "triangles": {}}
    g_sizes = [10_000, 50_000, 100_000, 300_000]
    t_sizes = [10_000, 100_000, 300_000, 1_000_000]
    rays_n = [4_000, 50_000, 200_000]
    if a.quick:
        g_sizes, t_sizes = g_sizes[:2], t_sizes[:2]
    bench_gaussians(m, g_sizes, rays_n, reps, warm, res)
    bench_triangles(m, t_sizes, rays_n, reps, warm, res)
    bench_wsq(m, reps, warm, res)
    m.cleanup()
    bench_contention(reps, warm, 20_000 if a.quick else 100_000, res)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
