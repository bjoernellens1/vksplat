"""Per-Gaussian param-mask alignment: masks/count must follow every splat count or order change (append,
Morton permutation, remove_uids compaction, MCMC relocate/add, RAM snapshot restore)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "vksplat" / "build"), str(REPO_ROOT / "vksplat"), str(REPO_ROOT / "sceneweave")):
    if p not in sys.path:
        sys.path.insert(0, p)

import vksplat  # noqa: E402,F401
import append_scenario as sc  # noqa: E402

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(os.environ.get("RUN_GPU_TESTS", "0") != "1", reason="GPU test (set RUN_GPU_TESTS=1)"),
]

PG_ALL = 63
PG_SH_ONLY = 48  # SH_DC | SH_REST: geometry (pos, scale, rot, opacity) frozen


def _geom(mod):
    return np.concatenate(
        [np.asarray(a, dtype=np.float32).reshape(len(mod.get_splat_uids()), -1)
         for a in (mod.xyz_ws, mod.rotations, mod.scales, mod.opacities)], axis=1)


def _by_uid(mod):
    return dict(zip(mod.get_splat_uids().tolist(), _geom(mod)))


def _state(mod):
    st = mod.get_per_gaussian_param_mask_state()
    n = int(st["num_splats"])
    assert st["active"]
    assert st["count"] == n == st["host_size"] == len(mod.get_splat_uids()), st
    return st


def _mask_by_uid(mod):
    return dict(zip(mod.get_splat_uids().tolist(), _state(mod)["masks"].tolist()))


@pytest.fixture()
def ds(tmp_path):
    return sc.build_dataset(tmp_path / "ds", n_points=512, w=96, h=64, structured=True)


@pytest.fixture()
def make_trainer(ds, tmp_path):
    modules = []

    def create(**config):
        mod = sc.new_trainer(ds, tmp_path / "out", **config)
        modules.append(mod)
        return mod

    yield create
    for mod in reversed(modules):
        mod.cleanup()


def _train(mod, steps, first=1):
    for s in range(first, first + steps):
        mod.train_step(s % int(mod.num_train), s)


def test_a_append_keeps_frozen_geometry_and_explicit_masks(make_trainer):
    mod = make_trainer()
    n0 = len(mod.get_splat_uids())
    mod.set_per_gaussian_param_masks(np.full(n0, PG_SH_ONLY, dtype=np.uint32))
    rng = np.random.default_rng(3)
    m = 64
    batch = sc.make_batch(rng, m, 7)
    add_masks = np.where(np.arange(m) % 2 == 0, PG_ALL, PG_SH_ONLY).astype(np.uint32)
    mod.append_splats_preserving_optimizer(*batch, None, add_masks)
    st = _state(mod)
    assert st["count"] == n0 + m
    mod.append_splats_preserving_optimizer(*sc.make_batch(rng, 16, 8))  # no mask -> PG_MASK_ALL
    st = _state(mod)
    assert st["count"] == n0 + m + 16
    assert (st["masks"][n0:n0 + m] == add_masks).all() and (st["masks"][n0 + m:] == PG_ALL).all()
    uids = mod.get_splat_uids().tolist()
    before = _by_uid(mod)
    _train(mod, 8)
    after = _by_uid(mod)
    drift = {u: float(np.abs(after[u] - before[u]).max()) for u in uids}
    frozen = [u for u, mk in _mask_by_uid(mod).items() if mk == PG_SH_ONLY]
    free = [u for u, mk in _mask_by_uid(mod).items() if mk == PG_ALL]
    max_frozen = max(drift[u] for u in frozen)
    max_free = max(drift[u] for u in free[:32] + free[-8:])
    print(f"frozen_n={len(frozen)} max_frozen_drift={max_frozen} free_n={len(free)} max_free_drift={max_free}")
    assert max_frozen == 0.0
    assert any(drift[u] > 0.0 for u in free if u in uids[n0:]), "appended ALL rows must train (positive control)"
    _state(mod)


def test_b_permutation_keeps_masks_on_same_uids(make_trainer):
    mod = make_trainer()
    n0 = len(mod.get_splat_uids())
    rng = np.random.default_rng(5)
    masks = np.where(rng.random(n0) < 0.5, PG_SH_ONLY, PG_ALL).astype(np.uint32)
    mod.set_per_gaussian_param_masks(masks)
    uids0 = mod.get_splat_uids().copy()
    ref = dict(zip(uids0.tolist(), masks.tolist()))
    mod.append_splats_preserving_optimizer(*sc.make_batch(rng, 40, 9), None, np.full(40, PG_SH_ONLY, np.uint32))
    ref.update({u: PG_SH_ONLY for u in mod.get_splat_uids()[n0:].tolist()})
    before = _by_uid(mod)
    refine_every = int(mod.get_train_config()["refine_every"]) if hasattr(mod, "get_train_config") else 100
    order_before = mod.get_splat_uids().copy()
    _train(mod, 3)
    mod.train_step(0, refine_every)  # step % refine_every == 0 -> Morton re-permutation
    order_after = mod.get_splat_uids().copy()
    permuted = not np.array_equal(order_before, order_after)
    print("morton_permuted_order:", permuted)
    assert permuted, "Morton step did not reorder splats; test would be vacuous"
    assert _mask_by_uid(mod) == ref
    after = _by_uid(mod)
    drift_frozen = max(float(np.abs(after[u] - before[u]).max()) for u, mk in ref.items() if mk == PG_SH_ONLY)
    print("post-morton max frozen-uid geometry drift:", drift_frozen)
    assert drift_frozen == 0.0


@pytest.mark.parametrize("method", ["compact_retracted", "remove_uids"])
def test_compaction_keeps_masks_on_same_uids(make_trainer, method):
    mod = make_trainer()
    if not hasattr(mod, method):
        pytest.skip(f"{method} requires the UID compaction provider from 5bf9e2d")
    uids = mod.get_splat_uids()
    masks = np.where(np.arange(len(uids)) % 2, PG_ALL, PG_SH_ONLY).astype(np.uint32)
    mod.set_per_gaussian_param_masks(masks)
    ref = _mask_by_uid(mod)
    victims = uids[::7]
    if method == "compact_retracted":
        states = mod.get_splat_states()
        states[::7] = 4  # RETRACTED
        mod.set_splat_states(states)
        mod.compact_retracted()
    else:
        mod.remove_uids(victims)
    for v in victims.tolist():
        ref.pop(v)
    assert _mask_by_uid(mod) == ref
    before = _by_uid(mod)
    _train(mod, 4, first=200)
    after = _by_uid(mod)
    drift_frozen = max(float(np.abs(after[u] - before[u]).max()) for u, mk in ref.items() if mk == PG_SH_ONLY)
    print("post-compaction max frozen-uid geometry drift:", drift_frozen)
    assert drift_frozen == 0.0


def test_c_legacy_no_masks_unchanged(make_trainer):
    mod = make_trainer()
    rng = np.random.default_rng(1)
    mod.append_splats_preserving_optimizer(*sc.make_batch(rng, 32, 7))
    st = mod.get_per_gaussian_param_mask_state()
    assert not st["active"] and st["count"] == 0
    _train(mod, 3)
    mod.train_step(0, int(mod.get_train_config()["refine_every"]) if hasattr(mod, "get_train_config") else 100)
    st = mod.get_per_gaussian_param_mask_state()
    assert not st["active"] and st["count"] == 0, "legacy path must not activate masks"
    assert _geom(mod).shape[0] == len(mod.get_splat_uids())
    n = len(mod.get_splat_uids())
    unmasked = mod.snapshot_optimizer_state()
    mod.set_per_gaussian_param_masks(np.full(n, PG_SH_ONLY, dtype=np.uint32))
    mod.restore_optimizer_state(unmasked)
    assert not mod.get_per_gaussian_param_mask_state()["active"]
    mod.set_per_gaussian_param_masks(np.full(n, PG_SH_ONLY, dtype=np.uint32))
    mod.clear_per_gaussian_param_masks()
    mod.append_splats_preserving_optimizer(*sc.make_batch(rng, 16, 8))
    assert not mod.get_per_gaussian_param_mask_state()["active"]


def test_d_count_follows_snapshot_restore(make_trainer):
    mod = make_trainer()
    n0 = len(mod.get_splat_uids())
    rng = np.random.default_rng(2)
    masks0 = np.where(np.arange(n0) % 3 == 0, PG_SH_ONLY, PG_ALL).astype(np.uint32)
    mod.set_per_gaussian_param_masks(masks0)
    ago = mod.snapshot_ago_state()
    ram = mod.ago_offload_snapshot_to_ram()
    opt = mod.snapshot_optimizer_state()
    for snap in (ago, opt):
        saved_masks = snap["per_gaussian_param_masks"]
        assert saved_masks.strides == (masks0.itemsize,)
        np.testing.assert_array_equal(saved_masks, masks0)
    legacy = dict(opt)
    legacy.pop("per_gaussian_param_masks")
    mod.restore_optimizer_state(legacy)  # current masks stay attached to the same UID sequence
    uids0 = mod.get_splat_uids()
    legacy["splat_uids"] = uids0[::-1].copy()
    with pytest.raises(ValueError, match="changed splat UID order"):
        mod.restore_optimizer_state(legacy)
    with pytest.raises(ValueError, match="changed splat UID order"):
        mod.restore_ago_state(legacy)
    assert np.array_equal(mod.get_splat_uids(), uids0)
    swapped = dict(opt, splat_uids=uids0[::-1].copy(), per_gaussian_param_masks=masks0[::-1].copy())
    mod.restore_optimizer_state(swapped)
    assert np.array_equal(mod.get_splat_uids(), swapped["splat_uids"])
    assert np.array_equal(_state(mod)["masks"], swapped["per_gaussian_param_masks"])
    mod.append_splats_preserving_optimizer(*sc.make_batch(rng, 24, 7))
    assert _state(mod)["count"] == n0 + 24
    np.testing.assert_array_equal(opt["per_gaussian_param_masks"], masks0)
    mod.restore_optimizer_state(opt)  # restores exact original masks and UID order
    st = _state(mod)
    assert st["count"] == n0 and (st["masks"] == masks0).all()
    mod.append_splats_preserving_optimizer(*sc.make_batch(rng, 24, 7))
    mod.restore_ago_state(ago)
    st = _state(mod)
    assert st["count"] == n0 and (st["masks"] == masks0).all()
    mod.set_per_gaussian_param_masks(np.full(n0, PG_ALL, dtype=np.uint32))
    assert mod.ago_restore_snapshot_from_ram(ram)
    assert np.array_equal(_state(mod)["masks"], masks0)
    evicted = mod.ago_offload_snapshot_to_ram(evict_gpu=True)
    assert not mod.get_per_gaussian_param_mask_state()["active"]
    assert mod.ago_restore_snapshot_from_ram(evicted)
    assert np.array_equal(_state(mod)["masks"], masks0)


@pytest.mark.parametrize("strategy", ["mcmc", "default"])
def test_e_densify_relocate_prune_keep_count_and_inheritance(make_trainer, strategy):
    mod = make_trainer(strategy=strategy, refine_start_iter=0, refine_stop_iter=100000,
                       refine_every=2, cap_max=2000, grow_factor=1.2, reset_every=100000,
                       grow_grad2d=0.0, prune_opa=0.05)
    n0 = len(mod.get_splat_uids())
    rng = np.random.default_rng(4)
    mod.set_per_gaussian_param_masks(np.where(rng.random(n0) < 0.5, PG_SH_ONLY, PG_ALL).astype(np.uint32))
    sizes = [n0]
    for s in range(1, 41):
        mod.train_step(s % int(mod.num_train), s)
        st = _state(mod)  # count == host_size == num_splats == len(uids) after every step
        sizes.append(st["num_splats"])
    print(strategy, "splat counts over steps: min", min(sizes), "max", max(sizes), "final", sizes[-1])
    assert len(set(sizes)) > 1, "no densify/relocate/prune happened; test would be vacuous"
