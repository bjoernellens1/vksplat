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


def _fn_body(text, fn):
    m = re.search(r"\bRTScene::" + fn + r"\(.*?\n}\n", text, re.S)
    assert m, fn
    return m.group(0)


def test_hot_path_has_no_sync_readback_or_allocation():
    """Static guard: the trace / build / refit / batch recording functions of rt_scene.cpp contain no readback, wait,
    host guard, device allocation or per-call container allocation (HostGuard only inside the grow-only allocation
    helpers and release); the batched tick records into ONE DeviceGuard and has no sync inside it."""
    text = (SRC / "rt_scene.cpp").read_text()
    text = re.sub(r"//[^\n]*", "", text)
    sync = ["downloadDeviceSlice", "uploadDeviceSlice", "fetch(", "vkQueueWaitIdle", "vkDeviceWaitIdle",
            "vkWaitForFences", "vkQueueSubmit", "HostGuard", "HOST_GUARD", "vkMapMemory", "resizeDeviceBuffer"]
    alloc = ["vkCreateBuffer", "vkAllocateMemory", "createBuffer", "ensureBuffer(", "ensureResult(", "ensureAccel(",
             "ensureScratch(", "ensureStage(", "queryBlasSizes(", "queryTlasSizes(", "std::vector", "std::string",
             "std::make_unique", "new "]
    for fn in ["traceNearest", "traceGaussians", "freeSpaceCheck", "donorQuery", "runAabbKernel", "rebuildTLAS",
               "recordBlas", "recordGaussians", "recordQuery", "stageVec3", "gaussianPass"]:
        body = _fn_body(text, fn)
        for bad in sync:
            assert bad not in body, f"{fn} must not contain {bad}"
    for fn in ["recordGaussians", "recordQuery", "stageVec3", "rebuildTLAS", "recordBlas", "runAabbKernel"]:
        body = _fn_body(text, fn)
        for bad in alloc:
            assert bad not in body, f"{fn} must not allocate ({bad})"
    # BLAS size queries are cached: only prepareGaussians may call the driver, and only behind the cache key
    assert "queryBlasSizes(" not in _fn_body(text, "gaussianPass")
    prep = _fn_body(text, "prepareGaussians")
    assert prep.count("queryBlasSizes(") == 1 and "gauss_sizes_capacity_ != capacity" in prep
    # the batch: host half (allocations) strictly before its single DeviceGuard; nothing that syncs or allocates after
    body = _fn_body(text, "runBatch")
    assert body.count("DeviceGuard") == 1 and body.count("vkQueueSubmit") == 0
    for bad in sync:
        assert bad not in body, f"runBatch must not contain {bad}"
    rec = body[body.index("DeviceGuard dg"):body.index("commitGaussians(plan)")]
    for bad in alloc + sync:
        assert bad not in rec, f"runBatch recording half must not contain {bad}"
    # the staging buffer is cached host memory (readbacks from write-combined memory are ~100 MB/s)
    assert "VK_MEMORY_PROPERTY_HOST_CACHED_BIT" in _fn_body(text, "ensureStage")
    # the host-side input uploads and the explicit result accessor are the only readback / upload sites
    assert text.count("downloadDeviceSlice") == 1
    # the Python batch entry point makes no single-op sync calls and releases the GIL around the one submit
    bind = (SRC / "python_bindings.cpp").read_text()
    m = re.search(r"py::dict rt_batch\(.*?\n    }\n", bind, re.S)
    assert m and "runBatch(" in m.group(0) and "gil_scoped_release" in m.group(0)
    for bad in ["setRays(", "setPoints(", "setCameras(", "downloadDeviceSlice", "fetch("]:
        assert bad not in m.group(0)


def test_shader_traversal_flags_and_extent():
    """Static guard on the shaders: triangle queries force opaque / skip procedural, the Gaussian trace skips
    triangles and never needs a closest-hit stage, and the AABB kernel uses the opacity-aware extent."""
    q = (SRC.parent / "slang" / "rt_queries.slang").read_text()
    assert q.count("RT_TRIANGLE_FLAGS") >= 5 and "RAY_FLAG_FORCE_OPAQUE" in q
    assert q.count("RAY_FLAG_SKIP_TRIANGLES") >= 2
    assert "RAY_FLAG_NONE" not in re.sub(r"//[^\n]*", "", q), "every query must pass explicit traversal flags"
    a = (SRC.parent / "slang" / "rt_aabb.slang").read_text()
    assert "rt_alpha_extent(" in a and "alpha_min" in a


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


# ---------------------------------------------------------------- performance pass (alpha-aware AABBs, batched tick)

def make_trained_like(n, seed=0):
    """Surfel scene shaped like a trained map: flat splats on the walls / floor / ceiling of a 4 x 3 x 2.5 m room,
    heavy-tailed tangent scales, a few large low-opacity floaters, Beta-distributed opacity. Returns the splat tuple
    plus camera-like rays (4 viewpoints, directions toward random surfels)."""
    rng = np.random.default_rng(seed)
    ext = np.array([4.0, 3.0, 2.5])
    face = rng.integers(0, 6, n)
    axis, side = face % 3, (face // 3).astype(np.float64)
    xyz = rng.uniform(0, 1, (n, 3)) * ext
    xyz[np.arange(n), axis] = side * ext[axis]
    xyz += rng.normal(scale=0.01, size=(n, 3))
    q = np.zeros((n, 4)); q[:, 0] = 1.0  # identity: local z = world z
    # rotate local z onto the face normal axis (x: about y, y: about -x), then a random spin about the normal
    for ax, quat in ((0, (0.7071068, 0, 0.7071068, 0)), (1, (0.7071068, -0.7071068, 0, 0))):
        q[axis == ax] = quat
    spin = rng.uniform(0, 2 * np.pi, n)
    qs = np.stack([np.cos(spin / 2), np.zeros(n), np.zeros(n), np.sin(spin / 2)], 1)
    w1, x1, y1, z1 = q.T; w2, x2, y2, z2 = qs.T
    q = np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                  w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)
    tang = np.exp(rng.normal(np.log(0.03), 0.6, n))
    sc_ = np.stack([tang, tang * rng.uniform(0.5, 1.0, n), np.full(n, 0.004)], 1)
    op = rng.beta(0.8, 1.4, n)
    big = rng.random(n) < 0.02   # floaters: large and faint
    sc_[big] *= 8.0
    op[big] = rng.uniform(0.02, 0.3, big.sum())
    cams = rng.uniform(0.3, 0.7, (4, 3)) * ext
    o = cams[rng.integers(0, 4, 50_000)]
    d = xyz[rng.integers(0, n, 50_000)] - o
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    g = (xyz.astype(np.float32), q.astype(np.float32), sc_.astype(np.float32), op.astype(np.float32),
         np.zeros((n, 16, 3), np.float32))
    return g, o.astype(np.float32), d.astype(np.float32), cams.astype(np.float32)


def test_alpha_aware_extent_is_exact_and_rejects_lower_thresholds(eng):
    """The opacity-aware box is a bound of {alpha >= alpha_min}: identical hits to the plain 3-sigma box for every
    alpha_thr >= alpha_min, on a scene with a wide opacity range; a lower threshold is refused, not answered wrongly."""
    g, o, d, _ = make_trained_like(4000, seed=21)
    set_gaussians(eng, g)
    o, d = o[:4000], d[:4000]
    res = {}
    for name, amin in (("plain", 0.0), ("aware", 0.1)):
        eng.build_rt_gaussians(k_sigma=3.0, opacity_min=0.01, allow_update=False, alpha_min=amin)
        res[name] = {a: eng.rt_trace_gaussians(o, d, alpha_thr=a) for a in (0.1, 0.3, 0.7)}
    n_hit = 0
    for a in (0.1, 0.3, 0.7):
        tp, ip, np_ = res["plain"][a]
        ta, ia, na = res["aware"][a]
        assert ((tp >= 0) == (ta >= 0)).all(), f"hit set differs at alpha_thr={a}"
        both = tp >= 0
        n_hit += int(both.sum())
        assert np.abs(tp[both] - ta[both]).max() <= 1e-6 * (1 + np.abs(tp[both]).max())
        assert (ip[both] == ia[both]).mean() >= 0.999
    assert n_hit > 1000
    # the same hits against the float64 reference (threshold exactly at the build's alpha_min)
    xyz, rot, sc_, op, _ = g
    t_ref, _ = gaussian_nearest(o.astype(np.float64), d.astype(np.float64), xyz, sc_, rot, op, 1e-4, 1e6, 0.1)
    assert_t_parity(res["aware"][0.1][0], t_ref, 1e-3)
    eng.build_rt_gaussians(k_sigma=3.0, opacity_min=0.01, allow_update=False, alpha_min=0.1)
    with pytest.raises(Exception, match="alpha_min"):
        eng.rt_trace_gaussians(o, d, alpha_thr=0.05)
    eng.build_rt_gaussians(k_sigma=3.0, opacity_min=0.01, allow_update=False, alpha_min=0.0)
    eng.rt_trace_gaussians(o, d, alpha_thr=0.05)  # plain boxes accept any threshold reachable within k_sigma


def test_batch_matches_single_calls_in_one_submit(eng):
    """rt_batch = refit + queries (+ staged inputs, + readback) in ONE submit / fence and bit-identical results."""
    g = make_gaussians(1500, 31)
    set_gaussians(eng, g)
    v, f = random_mesh(0, 500, 32)
    eng.build_rt_triangles(v, f)
    eng.build_rt_gaussians(allow_update=True)
    o, d = make_rays(1200, 33)
    rng = np.random.default_rng(34)
    pts = rng.uniform(-0.8, 0.8, (400, 3)).astype(np.float32)
    nrm = rng.normal(size=(400, 3)).astype(np.float32)
    fpts = rng.uniform(-1, 1, (300, 3)).astype(np.float32)
    cams = (3.0 * rng.normal(size=(3, 3))).astype(np.float32)
    qs = [{"op": "gaussian", "origins": o, "directions": d, "alpha_thr": 0.1},
          {"op": "nearest"},   # shares the staged rays
          {"op": "free_space", "points": fpts, "cameras": cams, "eps": 0.02},
          {"op": "donor", "points": pts, "normals": nrm, "num_rays": 6, "max_dist": 0.4}]
    # reference: the legacy per-op calls (each its own submit)
    assert eng.refit_rt_gaussians() is True
    ref_g = eng.rt_trace_gaussians(o, d)
    ref_n = eng.rt_trace_nearest()
    ref_f = eng.rt_free_space_check(fpts, cams, eps=0.02)
    ref_d = eng.rt_donor_query(pts, nrm, num_rays=6, max_dist=0.4)
    out = eng.rt_batch(refit=True, queries=qs, fetch=True)   # grows/ stages once
    assert out["refit_in_place"] is True
    eng.reset_sync_counters()
    out = eng.rt_batch(refit=True, queries=qs, fetch=True)
    c = eng.get_sync_counters()
    assert c["queue_submits"] == 1 and c["fence_wait_calls"] == 1, c   # staged inputs + refit + 4 queries + readback
    for got, ref in ((out["gaussian"], ref_g), (out["nearest"], ref_n), (out["free_space"], ref_f), (out["donor"], ref_d)):
        for a, b in zip(got, ref):
            assert a.shape == b.shape and np.array_equal(a, b)
    tm = eng.rt_get_timings()
    assert tm["batch_gpu_ms"] > 0 and tm["batch_ms_donor"] > 0 and tm["aabb_ms"] >= 0
    # resident inputs, no readback: still one submit; fetch=False returns no arrays
    eng.reset_sync_counters()
    out2 = eng.rt_batch(refit=True, queries=[{"op": "gaussian"}, {"op": "donor", "num_rays": 6, "max_dist": 0.4}], fetch=False)
    assert set(out2) == {"refit_in_place"} and eng.get_sync_counters()["queue_submits"] == 1
    with pytest.raises(Exception, match="one query per kind"):
        eng.rt_batch(queries=[{"op": "gaussian"}, {"op": "gaussian"}])
    with pytest.raises(Exception, match="unknown rt_batch op"):
        eng.rt_batch(queries=[{"op": "bogus"}])


def test_max_updates_forces_periodic_rebuild(eng):
    g = make_gaussians(800, 41)
    set_gaussians(eng, g)
    eng.build_rt_gaussians(allow_update=True, max_updates=2)
    assert [eng.refit_rt_gaussians() for _ in range(7)] == [True, True, False, True, True, False, True]
    eng.build_rt_gaussians(allow_update=True)   # default max_updates=16: every 17th refit is a rebuild
    assert [eng.refit_rt_gaussians() for _ in range(18)] == [True] * 16 + [False, True]
    eng.build_rt_gaussians(allow_update=True, max_updates=0)   # 0: never forced
    assert all(eng.refit_rt_gaussians() for _ in range(20))


def _best_trace_ms(m, reps=12):
    vals = []
    for _ in range(reps):
        m.rt_trace_gaussians(fetch=False)
        vals.append(m.rt_get_timings()["trace_ms"])
    return min(vals), float(np.median(vals))


# Measured on the AMD Radeon 8060S (RADV), 100k trained-like surfels, 50k camera rays, load average ~50, GPU timestamps:
# 0.36 ms (min and p50) with the opacity-aware boxes vs 2.4 ms with plain 3-sigma boxes. The bounds are ~3x / ~8x the
# measured aware numbers (the GPU is shared; a loaded box was seen at 3x): the absolute bounds are ~5x / ~14x and a
# measurement is retried, the back-to-back ratio against the plain boxes (~6.6x) is the load-robust check.
TRACE_50K_MIN_BOUND_MS = 2.0
TRACE_50K_P50_BOUND_MS = 5.0


def test_trained_scene_trace_perf_pin(eng):
    """Regression pin for the candidate-count fix: the 50k-ray Gaussian trace on a trained-like 100k-splat scene stays
    far below its pre-pass cost, and the opacity-aware boxes are at least 2x faster than the plain ones (back-to-back)."""
    g, o, d, _ = make_trained_like(100_000, seed=5)
    set_gaussians(eng, g)
    eng.rt_set_rays(o, d)
    for attempt in range(3):   # a load spike on the shared GPU is retried; a real regression fails every attempt
        eng.build_rt_gaussians(allow_update=False, alpha_min=0.1)
        _best_trace_ms(eng, 3)  # warm
        aware_min, aware_p50 = _best_trace_ms(eng)
        eng.build_rt_gaussians(allow_update=False, alpha_min=0.0)
        _best_trace_ms(eng, 3)
        plain_min, _ = _best_trace_ms(eng)
        if (aware_min < TRACE_50K_MIN_BOUND_MS and aware_p50 < TRACE_50K_P50_BOUND_MS
                and aware_min <= 0.5 * plain_min):
            break
    else:
        pytest.fail(f"trained-like 50k-ray trace regressed: aware min/p50 {aware_min:.2f}/{aware_p50:.2f} ms, "
                    f"plain min {plain_min:.2f} ms")
    # one-submit tick on the same scene: refit + trace + donor stays one submit and well under the per-op sum
    eng.build_rt_gaussians(allow_update=True, alpha_min=0.1)
    eng.reset_sync_counters()
    eng.rt_batch(refit=True, queries=[{"op": "gaussian"}], fetch=False)
    assert eng.get_sync_counters()["queue_submits"] == 1
