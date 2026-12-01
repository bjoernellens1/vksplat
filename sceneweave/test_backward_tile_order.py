"""Diagnostic-only ordered replay of a completed PerSplat backward input."""

import sys

import numpy as np
import pytest

import append_scenario as sc


def test_ordered_replay_rejects_uninitialized_inputs():
    sys.path.insert(0, str(sc.ROOT))
    try:
        import vksplat
    finally:
        sys.path.pop(0)
    mod = vksplat.VkSplat()
    with pytest.raises(vksplat.RuntimeError, match="extent"):
        mod.replay_first_backward_tile_order(1, 1, 0, False)


def test_ordered_replay_preserves_map_and_counts_actual_dispatches(tmp_path):
    dataset = sc.build_dataset(tmp_path / "ds", n_points=65)
    mod = sc.new_trainer(dataset, tmp_path / "out")
    try:
        mod.force_backward_variant(1)
        mod.set_external_strategy_mode(True)
        mod.train_steps_slots([0], 1)
        counts = mod.get_work_counters()
        intersections = counts["tile_intersections_last"]
        tiles = counts["backward_tiles_total"]
        sorted_inputs = mod.snapshot_sorted_raster_inputs(intersections, tiles)
        before = mod.snapshot_optimizer_state()
        generation = sorted_inputs["map_generation"]

        mod.replay_first_backward_tile_order(intersections, tiles, generation, False)
        gradients_a = np.asarray(mod.v_inv_cov_vs_opacity).copy()
        mod.replay_first_backward_tile_order(intersections, tiles, generation, False)
        gradients_b = np.asarray(mod.v_inv_cov_vs_opacity).copy()
        assert gradients_a.shape == gradients_b.shape == (len(before["splat_uids"]), 4)
        assert np.isfinite(gradients_a).all()
        assert np.array_equal(gradients_a.view(np.uint32), gradients_b.view(np.uint32))

        after = mod.snapshot_optimizer_state()
        for name in ("splat_uids", "xyz_ws", "rotations", "scales_opacs", "sh_coeffs", "g_rotations"):
            assert before[name].tobytes() == after[name].tobytes(), name
        replayed_inputs = mod.snapshot_sorted_raster_inputs(intersections, tiles)
        for name in ("keys", "splat_rows", "splat_uids", "tile_offsets"):
            assert sorted_inputs[name].tobytes() == replayed_inputs[name].tobytes(), name

        later = mod.get_work_counters()
        assert later["backward_dispatches"] - counts["backward_dispatches"] == 2 * tiles
        assert later["backward_tiles_dispatched"] - counts["backward_tiles_dispatched"] == 2 * tiles
        assert later["backward_tiles_total"] - counts["backward_tiles_total"] == 2 * tiles
        for key in ("forward_passes", "tile_intersections_total", "backward_sparse_passes"):
            assert counts[key] == later[key], key
    finally:
        mod.cleanup()
