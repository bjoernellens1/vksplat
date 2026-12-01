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
sys.path.insert(0, str(REPO / "vksplat"))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(REPO / "benchmarks" / "rt_microbench_results.json"))
    a = ap.parse_args()
    reps, warm = (5, 1) if a.quick else (max(a.reps, 20), a.warmup)
    m = vksplat.VkSplat()
    m.initialize(str(REPO / "vksplat" / "shader") + "/", -1)
    if not m.has_ray_query():
        sys.exit("device has no VK_KHR_ray_query")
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
