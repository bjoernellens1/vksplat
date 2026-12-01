"""Opt-in snapshots of the current raster's logical sorted input prefixes."""

import sys

import numpy as np
import pytest

import append_scenario as sc


@pytest.mark.parametrize("intersections,tiles", [(0, 1), (1, 0), (1, 1)])
def test_sorted_inputs_reject_invalid_or_uninitialized_extent(intersections, tiles):
    sys.path.insert(0, str(sc.ROOT))
    try:
        import vksplat
    finally:
        sys.path.pop(0)
    mod = vksplat.VkSplat()
    with pytest.raises((ValueError, vksplat.RuntimeError), match="extent"):
        mod.snapshot_sorted_raster_inputs(intersections, tiles)


def test_sorted_inputs_are_logical_prefixes_after_native_step(tmp_path):
    dataset = sc.build_dataset(tmp_path / "ds", n_points=65)
    mod = sc.new_trainer(dataset, tmp_path / "out")
    from vksplat import RuntimeError as VkSplatError

    try:
        mod.force_backward_variant(1)
        mod.set_external_strategy_mode(True)
        mod.train_steps_slots([0], 1)
        checkpoint = mod.snapshot_optimizer_state()
        counts = mod.get_work_counters()
        intersections = counts["tile_intersections_last"]
        tiles = counts["backward_tiles_total"]
        with pytest.raises(VkSplatError, match="extent"):
            mod.snapshot_sorted_raster_inputs(intersections + 1, tiles)

        inputs = mod.snapshot_sorted_raster_inputs(intersections, tiles)
        keys, rows, uids = (inputs[name] for name in ("keys", "splat_rows", "splat_uids"))
        offsets = inputs["tile_offsets"]
        assert intersections > 0 and tiles > 0
        assert inputs["num_intersections"] == intersections
        assert inputs["num_tiles"] == tiles
        assert keys.dtype == np.uint32, "This paired fixture pins the 32-bit tile/depth key shader"
        assert keys.shape == rows.shape == uids.shape == (intersections,)
        assert rows.dtype == np.int32 and uids.dtype == np.uint64
        assert offsets.dtype == np.int32 and offsets.shape == (tiles + 1,)
        for array in (keys, rows, uids, offsets):
            assert array.flags.owndata and array.flags.c_contiguous
            assert array.strides == (array.dtype.itemsize,)
        assert offsets[0] == 0 and offsets[-1] == intersections
        assert np.all(keys[1:] >= keys[:-1])
        assert np.all(np.diff(offsets) >= 0)
        depth_bits = min(23, int(31.99 - np.log2(tiles)))
        assert np.array_equal(keys >> depth_bits, np.repeat(np.arange(tiles), np.diff(offsets)))
        assert inputs["num_splats"] == len(checkpoint["splat_uids"])
        assert np.array_equal(uids, checkpoint["splat_uids"][rows])

        after = mod.get_work_counters()
        assert {k: v for k, v in after.items() if k != "fence_waits_total"} == {
            k: v for k, v in counts.items() if k != "fence_waits_total"
        }
    finally:
        mod.cleanup()
