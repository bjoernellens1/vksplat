"""Optional Vulkan ray-query support (rt_scene.cpp): parity of the triangle / Gaussian / free-space / donor queries
against float64 numpy references, refit, a rebuild-vs-training lifetime stress test, a static no-sync guard on the
hot path and the unchanged no-RT path. Skipped when the device has no VK_KHR_ray_query."""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import append_scenario as sc  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "vksplat" / "src"


def _new_engine():
    sys.path.insert(0, str(sc.ROOT))
    import vksplat

    m = vksplat.VkSplat()
    m.initialize(str(sc.ROOT / "shader") + "/", -1)
    return m


@pytest.fixture(scope="module")
def eng():
    m = _new_engine()
    if not m.has_ray_query():
        pytest.skip("device has no VK_KHR_ray_query")
    yield m
    m.cleanup()


# ---------------------------------------------------------------- numpy references (float64)

def rot_columns(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    r, x, y, z = q.T
    c0 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + r * z), 2 * (x * z - r * y)], 1)
    c1 = np.stack([2 * (x * y - r * z), 1 - 2 * (x * x + z * z), 2 * (y * z + r * x)], 1)
    c2 = np.stack([2 * (x * z + r * y), 2 * (y * z - r * x), 1 - 2 * (x * x + y * y)], 1)
    return c0, c1, c2


def moller_trumbore(o, d, v, f, tmin=1e-4):
    """nearest hit of every ray over all triangles: (t, tri) with t = -1 on miss"""
    v0, v1, v2 = v[f[:, 0]].astype(np.float64), v[f[:, 1]].astype(np.float64), v[f[:, 2]].astype(np.float64)
    e1, e2 = v1 - v0, v2 - v0
    best_t = np.full(len(o), np.inf)
    best_i = np.full(len(o), -1)
    for s in range(0, len(f), 256):
        sl = slice(s, s + 256)
        p = np.cross(d[:, None, :], e2[None, sl])
        det = np.einsum("tk,rtk->rt", e1[sl], p)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o[:, None, :] - v0[None, sl]
        u = np.einsum("rtk,rtk->rt", tv, p) * inv
        qv = np.cross(tv, e1[None, sl])
        w = np.einsum("rk,rtk->rt", d, qv) * inv
        t = np.einsum("tk,rtk->rt", e2[sl], qv) * inv
        ok &= (u >= 0) & (w >= 0) & (u + w <= 1) & (t > tmin)
        t = np.where(ok, t, np.inf)
        j = t.argmin(1)
        tj = t[np.arange(len(o)), j]
        upd = tj < best_t
        best_t[upd] = tj[upd]
        best_i[upd] = s + j[upd]
    miss = ~np.isfinite(best_t)
    best_t[miss] = -1.0
    best_i[miss] = -1
    return best_t, best_i


def gaussian_nearest(o, d, mean, scale, quat, opac, tmin, tmax, thr):
    c0, c1, c2 = rot_columns(quat.astype(np.float64))
    s = np.maximum(scale.astype(np.float64), 1e-8)
    dm = o[:, None, :] - mean[None]

    def loc(v):
        return np.stack([np.einsum("rnk,nk->rn", v, c) for c in (c0, c1, c2)], -1) / s[None]

    og = loc(dm)
    rg = loc(np.broadcast_to(d[:, None, :], dm.shape))
    A = (rg * rg).sum(-1)
    B = (og * rg).sum(-1)
    t = -B / np.maximum(A, 1e-300)
    cr = np.cross(og, rg)
    d2 = (cr * cr).sum(-1) / np.maximum(A, 1e-300)
    alpha = opac[None].astype(np.float64) * np.exp(-0.5 * d2)
    ok = (A > 1e-12) & (t > tmin) & (t < tmax) & (alpha >= thr)
    t = np.where(ok, t, np.inf)
    j = t.argmin(1)
    tj = t[np.arange(len(o)), j]
    miss = ~np.isfinite(tj)
    return np.where(miss, -1.0, tj), np.where(miss, -1, j)


def make_gaussians(n, seed, dead_frac=0.1):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(-1, 1, (n, 3)).astype(np.float32)
    rot = rng.normal(size=(n, 4)).astype(np.float32)
    rot *= rng.uniform(0.5, 2.0, (n, 1)).astype(np.float32)  # un-normalized in storage, like the engine
    sc_ = rng.uniform(0.02, 0.12, (n, 3)).astype(np.float32)
    op = rng.uniform(0.3, 1.0, n).astype(np.float32)
    op[rng.random(n) < dead_frac] = 0.001  # below the BLAS opacity threshold
    sh = np.zeros((n, 16, 3), np.float32)
    return xyz, rot, sc_, op, sh


def set_gaussians(m, g):
    xyz, rot, sc_, op, sh = g
    # positional: the C++ parameter order is (xyz, rotations, scales, opacities, sh); the py::arg names are misleading
    m.set_gauss_params(xyz, rot, sc_, op[:, None], sh)


def make_rays(n, seed):
    rng = np.random.default_rng(seed)
    o = rng.normal(size=(n, 3)); o = 3.0 * o / np.linalg.norm(o, axis=1, keepdims=True)
    tgt = rng.uniform(-0.9, 0.9, (n, 3))
    d = tgt - o
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return o.astype(np.float32), d.astype(np.float32)


def random_mesh(nv, nt, seed):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-1, 1, (nt, 3))
    v = (centers[:, None, :] + rng.normal(scale=0.12, size=(nt, 3, 3))).reshape(-1, 3).astype(np.float32)
    f = np.arange(3 * nt, dtype=np.uint32).reshape(nt, 3)
    return v, f


def assert_t_parity(t, t_ref, tol, min_frac=0.995):
    both = (t >= 0) & (t_ref >= 0)
    assert ((t >= 0) == (t_ref >= 0)).mean() >= min_frac, "hit/miss disagreement"
    assert (np.abs(t[both] - t_ref[both]) <= tol * (1 + t_ref[both])).mean() >= min_frac


# ---------------------------------------------------------------- tests

def test_triangle_nearest_hit_parity(eng):
    v, f = random_mesh(0, 1500, 1)
    eng.build_rt_triangles(v, f)
    o, d = make_rays(3000, 2)
    t, prim, inst = eng.rt_trace_nearest(o, d)
    t_ref, i_ref = moller_trumbore(o.astype(np.float64), d.astype(np.float64), v, f)
    assert (t_ref >= 0).mean() > 0.2, "test mesh must be hit often enough to mean something"
    assert_t_parity(t, t_ref, 1e-4)
    both = (t >= 0) & (t_ref >= 0) & (np.abs(t - t_ref) < 1e-6)
    assert (prim[both] == i_ref[both]).mean() > 0.999
    assert (inst[t >= 0] == 0).all() and (prim[t < 0] == -1).all()


def test_gaussian_nearest_hit_parity_and_refit(eng):
    g = make_gaussians(1000, 3)
    set_gaussians(eng, g)
    eng.build_rt_gaussians(k_sigma=3.0, opacity_min=0.01, allow_update=True)
    o, d = make_rays(2000, 4)
    t, idx, nrm = eng.rt_trace_gaussians(o, d, alpha_thr=0.1)
    xyz, rot, sc_, op, _ = g
    t_ref, i_ref = gaussian_nearest(o.astype(np.float64), d.astype(np.float64), xyz, sc_, rot, op, 1e-4, 1e6, 0.1)
    assert (t_ref >= 0).mean() > 0.1
    assert_t_parity(t, t_ref, 1e-3)
    agree = (t >= 0) & (t_ref >= 0) & (idx == i_ref)
    assert agree.mean() >= 0.99 * ((t >= 0) & (t_ref >= 0)).mean()
    assert not np.isin(idx[idx >= 0], np.nonzero(op < 0.01)[0]).any(), "dead splats must not be hit"
    # normal proxy: unit, facing the ray origin, along the shortest axis
    c = np.stack(rot_columns(rot[idx[agree]].astype(np.float64)), 1)  # (K, 3 cols, 3)
    axis = np.argmin(sc_[idx[agree]], 1)
    n_ref = c[np.arange(len(axis)), axis]
    n_ref = np.where((n_ref * d[agree]).sum(1, keepdims=True) > 0, -n_ref, n_ref)
    assert np.abs(nrm[agree] - n_ref).max() < 1e-3

    # refit in place after the splats moved (same count -> UPDATE path) must match the new reference
    g2 = list(g)
    g2[0] = (g[0] + np.random.default_rng(5).normal(scale=0.05, size=g[0].shape)).astype(np.float32)
    set_gaussians(eng, g2)
    assert eng.refit_rt_gaussians() is True
    t2, idx2, _ = eng.rt_trace_gaussians(o, d, alpha_thr=0.1)
    t2_ref, _ = gaussian_nearest(o.astype(np.float64), d.astype(np.float64), g2[0], sc_, rot, op, 1e-4, 1e6, 0.1)
    assert_t_parity(t2, t2_ref, 1e-3)
    # forced rebuild gives the same answer as the refit
    assert eng.refit_rt_gaussians(force_rebuild=True) is False
    t3, _, _ = eng.rt_trace_gaussians(o, d, alpha_thr=0.1)
    assert_t_parity(t3, t2, 1e-5, 0.999)


def test_free_space_check_parity(eng):
    v, f = random_mesh(0, 600, 6)
    eng.build_rt_triangles(v, f)
    rng = np.random.default_rng(7)
    pts = rng.uniform(-1, 1, (700, 3)).astype(np.float32)
    cams = (3.0 * rng.normal(size=(4, 3))).astype(np.float32)
    eps = 0.02
    t, cls = eng.rt_free_space_check(pts, cams, eps=eps)
    assert t.shape == cls.shape == (700, 4)
    P = np.repeat(pts, len(cams), 0).astype(np.float64)
    C = np.tile(cams, (len(pts), 1)).astype(np.float64)
    L = np.linalg.norm(P - C, axis=1)
    t_ref, _ = moller_trumbore(C, (P - C) / L[:, None], v, f)
    cls_ref = np.where(t_ref < 0, 0, np.where(t_ref < L - eps, 1, np.where(t_ref <= L + eps, 2, 3)))
    t, cls = t.reshape(-1), cls.reshape(-1)
    assert_t_parity(t, t_ref, 1e-4)
    assert (cls == cls_ref).mean() >= 0.995
    assert {0, 1, 3} <= set(np.unique(cls_ref)), "reference must exercise unknown, occluded and violation"
    # a point lying on a triangle is "supported" from every camera that sees it
    tri = v[f[:5]].astype(np.float64)
    on = tri.mean(1).astype(np.float32)
    _, cls_on = eng.rt_free_space_check(on, cams, eps=eps)
    assert (cls_on == 2).sum() + (cls_on == 1).sum() >= cls_on.size - 1


def test_donor_query_parity_and_mask(eng):
    g = make_gaussians(1000, 8, dead_frac=0.0)
    set_gaussians(eng, g)
    eng.build_rt_gaussians(allow_update=False)
    xyz, rot, sc_, op, _ = g
    rng = np.random.default_rng(9)
    pts = rng.uniform(-0.8, 0.8, (300, 3)).astype(np.float32)
    nrm = rng.normal(size=(300, 3)).astype(np.float32)
    K = 8
    idx, dist = eng.rt_donor_query(pts, nrm, num_rays=K, max_dist=0.5, alpha_thr=0.1)
    assert idx.shape == dist.shape == (300, K)
    n = nrm.astype(np.float64); n /= np.linalg.norm(n, axis=1, keepdims=True)
    a = np.where(np.abs(n[:, :1]) < 0.9, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    ang = np.arange(K) * 2 * np.pi / K
    D = np.cos(ang)[None, :, None] * t1[:, None] + np.sin(ang)[None, :, None] * t2[:, None]
    O = np.repeat(pts.astype(np.float64), K, 0)
    t_ref, i_ref = gaussian_nearest(O, D.reshape(-1, 3), xyz, sc_, rot, op, 1e-4, 0.5, 0.1)
    assert (t_ref >= 0).mean() > 0.05
    assert_t_parity(dist.reshape(-1), t_ref, 1e-3)
    both = (dist.reshape(-1) >= 0) & (t_ref >= 0)
    assert (idx.reshape(-1)[both] == i_ref[both]).mean() >= 0.99

    # eligibility mask: excluded splats are never returned as donors
    mask = np.ones(len(xyz), np.uint32); mask[::2] = 0
    eng.set_rt_gaussian_mask(mask)
    eng.build_rt_gaussians(allow_update=False)
    idx_m, _ = eng.rt_donor_query(pts, nrm, num_rays=K, max_dist=0.5, alpha_thr=0.1)
    hit = idx_m[idx_m >= 0]
    assert len(hit) > 0 and (hit % 2 == 1).all()
    eng.set_rt_gaussian_mask(None)


def test_lifetime_stress_rebuild_with_training():
    with tempfile.TemporaryDirectory() as td:
        ds = sc.build_dataset(Path(td) / "ds", n_points=1500)
        mod = sc.new_trainer(ds, Path(td) / "out")
        if not mod.has_ray_query():
            pytest.skip("device has no VK_KHR_ray_query")
        v, f = random_mesh(0, 400, 10)
        mod.build_rt_triangles(v, f)
        mod.build_rt_gaussians(allow_update=True)
        o, d = make_rays(512, 11)
        n_train = int(mod.num_train)
        vram0 = None
        allocs0 = None
        for it in range(50):
            mod.train_step(it % n_train, it)
            if it % 2:
                mod.refit_rt_gaussians(force_rebuild=True)
            else:
                mod.refit_rt_gaussians()
            mod.rt_trace_gaussians(o, d, fetch=False)
            mod.rt_trace_nearest(o, d, fetch=False)
            if it == 1:
                vram0 = mod.get_vram_usage()
                allocs0 = mod.rt_get_timings()["as_allocations"]
        t, idx, _ = mod.rt_trace_gaussians(o, d)  # fetch after the loop: no fault, sane output
        assert np.isfinite(t).all()
        stats = mod.rt_get_timings()
        assert stats["gaussian_builds"] + stats["gaussian_refits"] >= 50
        assert stats["as_allocations"] == allocs0, "rebuilds of an unchanged scene must reuse the AS storage"
        assert mod.get_vram_usage() == vram0, "device memory grew across rebuilds (leak)"
        mod.cleanup()


def test_hot_path_has_no_sync_or_readback():
    """Static guard: the trace / build / refit functions of rt_scene.cpp contain no readback, wait or host guard
    (HostGuard only inside the grow-only allocation helpers and release)."""
    text = (SRC / "rt_scene.cpp").read_text()
    text = re.sub(r"//[^\n]*", "", text)
    forbidden = ["downloadDeviceSlice", "fetch(", "vkQueueWaitIdle", "vkDeviceWaitIdle", "vkWaitForFences",
                 "HostGuard", "HOST_GUARD", "vkMapMemory", "resizeDeviceBuffer"]
    for fn in ["traceNearest", "traceGaussians", "freeSpaceCheck", "donorQuery", "runAabbKernel", "rebuildTLAS", "recordBlas"]:
        m = re.search(r"\bRTScene::" + fn + r"\(.*?\n}\n", text, re.S)
        assert m, fn
        for bad in forbidden:
            assert bad not in m.group(0), f"{fn} must not contain {bad}"
    # the host-side input uploads and the explicit result accessor are the only readback / upload sites
    assert text.count("downloadDeviceSlice") == 1


def test_no_rt_path_is_unchanged():
    code = (
        "import sys, vksplat; m = vksplat.VkSplat(); m.initialize(sys.argv[2], -1);"
        "print('RT', m.has_ray_query())\n"
        "try:\n m.build_rt_gaussians()\nexcept Exception as e:\n print('ERR', e)\n"
    )
    env = dict(os.environ, VKSPLAT_DISABLE_RT="1", PYTHONPATH=str(sc.ROOT))
    out = subprocess.run([sys.executable, "-c", code, "x", str(sc.ROOT / "shader") + "/"], env=env,
                         capture_output=True, text=True, timeout=120)
    assert "RT False" in out.stdout and "ERR" in out.stdout and "unavailable" in out.stdout, out.stdout + out.stderr
