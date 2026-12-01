"""Opt-in PerSplat candidate ABI and same-input serial oracle."""

import sys

import numpy as np
import pytest

import append_scenario as sc


def test_probe_rejects_unscoped_work_without_initializing_vulkan():
    sys.path.insert(0, str(sc.ROOT))
    try:
        import vksplat
    finally:
        sys.path.pop(0)

    mod = vksplat.VkSplat()
    assert mod.get_persplat_backward_probe_receipt() == {"status": "no_completed_probe_step"}
    with pytest.raises(ValueError, match="off, legacy or deterministic"):
        mod.set_persplat_backward_probe("auto")
    for mode in ("legacy", "deterministic"):
        mod.set_persplat_backward_probe(mode)
        with pytest.raises(vksplat.RuntimeError, match="cannot start"):
            mod.start_async_opt_worker()
        with pytest.raises(vksplat.RuntimeError, match="exactly one slot"):
            mod.train_steps_slots([0, 0], 1)
        with pytest.raises(vksplat.RuntimeError, match="completed deterministic raster"):
            mod.replay_persplat_probe_oracle(1, 0, 30, 2, 0)
    mod.set_persplat_backward_probe("off")
    assert mod.get_persplat_backward_probe_receipt() == {"status": "no_completed_probe_step"}


def test_windowed_probe_rejects_oversized_limits_without_initializing_vulkan():
    sys.path.insert(0, str(sc.ROOT))
    try:
        import vksplat
    finally:
        sys.path.pop(0)
    mod = vksplat.VkSplat()
    for limits in ({"max_windows": 0}, {"max_windows": 10}, {"scratch_budget_bytes": 0},
                   {"scratch_budget_bytes": 872_449}):
        with pytest.raises(ValueError, match="scratch budget exceed"):
            mod.set_persplat_backward_probe("windowed", **limits)
    mod.set_persplat_backward_probe("windowed", max_windows=3, scratch_budget_bytes=872_448)
    assert mod.get_persplat_backward_probe_receipt() == {"status": "no_completed_probe_step"}
    with pytest.raises(vksplat.RuntimeError, match="cannot start"):
        mod.start_async_opt_worker()

    mod.set_persplat_backward_probe("windowed_extended", max_windows=48, scratch_budget_bytes=872_448)
    assert mod.get_persplat_backward_probe_receipt() == {"status": "no_completed_probe_step"}
    for limits in ({"max_windows": 0}, {"max_windows": 49}, {"scratch_budget_bytes": 0},
                   {"scratch_budget_bytes": 872_449}):
        with pytest.raises(ValueError, match="scratch budget exceed"):
            mod.set_persplat_backward_probe("windowed_extended", **limits)
    with pytest.raises(vksplat.RuntimeError, match="cannot start"):
        mod.start_async_opt_worker()


def test_tile_scope_requires_a_completed_deterministic_probe():
    sys.path.insert(0, str(sc.ROOT))
    try:
        import vksplat
    finally:
        sys.path.pop(0)

    mod = vksplat.VkSplat()
    mod.set_persplat_backward_probe("deterministic")
    with pytest.raises(vksplat.RuntimeError, match="completed deterministic raster"):
        mod.snapshot_persplat_probe_partials(1, 0, 30, 2, 0)
    with pytest.raises(vksplat.RuntimeError, match="completed deterministic raster"):
        mod.replay_persplat_probe_oracle(1, 0, 30, 2, 0, tile=1)


def test_probe_matches_serial_oracle_on_each_of_two_native_steps(tmp_path):
    dataset = sc.build_dataset(tmp_path / "ds", n_points=65)
    mod = sc.new_trainer(dataset, tmp_path / "out")
    try:
        import vksplat

        mod.force_backward_variant(1)
        mod.set_external_strategy_mode(True)
        mod.set_persplat_backward_probe("deterministic")
        for step in (1, 2):
            work_before = mod.get_work_counters()
            loss = mod.train_steps_slots([0], step)
            receipt = mod.get_persplat_backward_probe_receipt()
            work_after = mod.get_work_counters()
            assert np.isfinite(loss)
            assert receipt["status"] == "deterministic", receipt
            assert receipt["fallback"] is None
            assert receipt["step"] == step and receipt["native_slot"] == 0
            assert receipt["intersections"] == work_after["tile_intersections_last"]
            assert work_after["backward_dispatches"] - work_before["backward_dispatches"] == 1
            assert work_after["backward_tiles_dispatched"] - work_before["backward_tiles_dispatched"] == receipt["tiles"]
            assert receipt["candidate_aux_dispatches"] == 3 * receipt["radix_passes"] + 2
            assert receipt["validation_readback_bytes"] == 4 * (receipt["intersections"] + receipt["tiles"] + 1)
            assert 0 < receipt["scratch_buffer_bytes"] <= 872_448
            assert receipt["scratch_device_bytes"] >= receipt["scratch_buffer_bytes"]
            assert receipt["step_fence_waits"] <= work_after["fence_waits_total"] - work_before["fence_waits_total"]

            gradients = {name: np.asarray(getattr(mod, name)).copy()
                         for name in ("v_xy_vs", "v_inv_cov_vs_opacity", "v_rgb")}
            assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in gradients.values())
            assert any(np.count_nonzero(v) for v in gradients.values())
            before_oracle = mod.get_work_counters()
            with pytest.raises(vksplat.RuntimeError, match="completed deterministic raster"):
                mod.replay_persplat_probe_oracle(step, 0, receipt["intersections"], receipt["tiles"],
                                                 receipt["map_generation"] + 1)
            mod.replay_persplat_probe_oracle(step, 0, receipt["intersections"], receipt["tiles"],
                                             receipt["map_generation"])
            for name, value in gradients.items():
                assert value.tobytes() == np.asarray(getattr(mod, name)).tobytes(), name
            after_oracle = mod.get_work_counters()
            assert after_oracle["backward_dispatches"] - before_oracle["backward_dispatches"] == receipt["tiles"]
            assert mod.get_persplat_backward_probe_receipt() == receipt
    finally:
        mod.cleanup()
