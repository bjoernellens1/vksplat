"""Checked singleton C7b handoff to the incumbent production trainer."""

import os
import sys

import numpy as np
import pytest

import append_scenario as sc


def test_checked_c7b_refuses_missing_and_stale_uids_without_a_device():
    sys.path.insert(0, str(sc.ROOT))
    try:
        import vksplat
    finally:
        sys.path.pop(0)

    owner = vksplat.VkSplat()
    generation = owner.get_map_generation()
    for expected in (0, generation, generation + 1):
        assert owner.read_c7b_opacity_bits_by_uid(43, expected, 1008) is None
        result = owner.checked_c7b_decay_opacity_by_uid(43, expected, 1008, 0x3F333333)
        assert result["proposed"] == result["missing_uids"] == 1
        assert result["applied"] == result["skipped_protected"] == 0
        assert result["rejected_stale_generation"] is (expected != generation)
        assert result["map_generation"] == generation
        assert result["committed_uids"] == []
        assert result["queue_submissions"] == result["backward_dispatches"] == 0


def test_checked_group_tail_refuses_uninitialized_map():
    sys.path.insert(0, str(sc.ROOT))
    try:
        import vksplat
    finally:
        sys.path.pop(0)

    owner = vksplat.VkSplat()
    with pytest.raises(vksplat.RuntimeError, match="device"):
        owner.read_device_group_tail_checked(0, owner.get_map_generation())


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get("RUN_GPU_TESTS") != "1", reason="requires leased Vulkan")
def test_checked_group_tail_reads_only_current_resident_appended_rows(tmp_path):
    ds = sc.build_dataset(tmp_path / "ds", n_points=256, w=64, h=48)
    owner = sc.new_trainer(ds, tmp_path / "out")
    import vksplat

    try:
        rng = np.random.default_rng(7)
        first = len(owner.get_splat_uids())
        before_groups = owner.get_device_group_ids()
        before_generation = owner.get_map_generation()
        owner.append_splats_preserving_optimizer(*sc.make_batch(rng, 3, 1008))
        owner.append_splats_preserving_optimizer(*sc.make_batch(rng, 2, 3))
        generation = owner.get_map_generation()
        uids = owner.get_splat_uids().copy()

        with pytest.raises(ValueError, match="generation"):
            owner.read_device_group_tail_checked(first, before_generation)
        with pytest.raises(ValueError, match="range"):
            owner.read_device_group_tail_checked(len(uids), generation)
        owner.start_async_opt_worker()
        try:
            with pytest.raises(vksplat.RuntimeError, match="optimizer"):
                owner.read_device_group_tail_checked(first, generation)
        finally:
            owner.stop_async_opt_worker()
        groups = owner.read_device_group_tail_checked(first, generation)
        expected = np.array([1008, 1008, 1008, 3, 3], dtype=np.int32)
        np.testing.assert_array_equal(groups, expected)
        assert groups.dtype == np.int32 and groups.flags.owndata
        np.testing.assert_array_equal(
            owner.read_device_group_tail_checked(0, generation), np.concatenate((before_groups, expected)),
        )
        np.testing.assert_array_equal(owner.read_device_group_tail_checked(first + 3, generation), expected[-2:])
        assert owner.get_map_generation() == generation
        np.testing.assert_array_equal(owner.get_splat_uids(), uids)
    finally:
        owner.cleanup()


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get("RUN_GPU_TESTS") != "1", reason="requires leased Vulkan")
def test_checked_c7b_rechecks_resident_role_before_edit(tmp_path):
    ds = sc.build_dataset(tmp_path / "ds", n_points=256, w=64, h=48)
    owner = sc.new_trainer(ds, tmp_path / "out")
    try:
        group = 1008
        protected = (1, 2, 3, 4, 5, 0x00040000, 0x00040003, 0x100)
        eligible = (0, 0x00010000, 0xFFFFFFFF)
        count = len(protected) + len(eligible)
        batch = sc.make_batch(np.random.default_rng(7), count, group)
        batch[4].fill(0.70)
        owner.append_splats_preserving_optimizer(*batch)
        owner.set_group_state(group, 1)
        uids = owner.get_splat_uids()
        rows = np.arange(len(uids) - count, len(uids))
        old = int(np.float32(0.70).view(np.uint32))
        generation = owner.get_map_generation()
        assert owner.read_c7b_opacity_bits_by_uid(int(uids[rows[0]]), generation, group) == old

        states = owner.get_splat_states()
        states[rows] = (*protected, *eligible)
        owner.set_splat_states(states)
        imagined_uid = int(uids[rows[len(protected)]])
        for group_state in (0, 2, 3, 4):
            owner.set_group_state(group, group_state)
            generation = owner.get_map_generation()
            assert owner.read_c7b_opacity_bits_by_uid(imagined_uid, generation, group) is None
            refused = owner.checked_c7b_decay_opacity_by_uid(imagined_uid, generation, group, old)
            assert refused["applied"] == refused["queue_submissions"] == 0
        owner.set_group_state(group, 1)
        generation = owner.get_map_generation()
        before = owner.snapshot_optimizer_state()
        for row in rows[:len(protected)]:
            uid = int(uids[row])
            assert owner.read_c7b_opacity_bits_by_uid(uid, generation, group) is None
            refused = owner.checked_c7b_decay_opacity_by_uid(uid, generation, group, old)
            assert refused["proposed"] == refused["skipped_protected"] == 1
            assert refused["applied"] == refused["missing_uids"] == 0
            assert refused["queue_submissions"] == refused["backward_dispatches"] == 0
            assert refused["map_generation"] == generation and refused["committed_uids"] == []

        for row in rows[len(protected):]:
            uid = int(uids[row])
            assert owner.read_c7b_opacity_bits_by_uid(uid, generation, group) == old
            accepted = owner.checked_c7b_decay_opacity_by_uid(uid, generation, group, old)
            assert accepted["applied"] == 1 and accepted["committed_uids"] == [uid]
            assert accepted["opacity_after_bits"] == int(np.float32(1e-4).view(np.uint32))
            assert accepted["adam_m_after_bits"] == accepted["adam_v_after_bits"] == 0
            assert accepted["queue_submissions"] > 0 and accepted["backward_dispatches"] == 0
            before["scales_opacs"][row, 3] = np.float32(1e-4)
            before["g_scales_opacs"].reshape(-1, 8)[row, [3, 7]] = 0.0

        after = owner.snapshot_optimizer_state()
        for key in ("splat_uids", "splat_group_ids", "splat_states", "xyz_ws", "sh_coeffs", "rotations",
                    "scales_opacs", "g_xyz_ws", "g_sh_coeffs_1", "g_sh_coeffs_2", "g_rotations", "g_scales_opacs"):
            assert after[key].tobytes() == before[key].tobytes(), key
    finally:
        owner.cleanup()


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get("RUN_GPU_TESTS") != "1", reason="requires leased Vulkan")
@pytest.mark.parametrize("opacity", [0.70, 0.99])
def test_checked_c7b_changes_only_the_authorized_device_opacity(tmp_path, opacity):
    ds = sc.build_dataset(tmp_path / "ds", n_points=256, w=64, h=48)
    owner = sc.new_trainer(ds, tmp_path / "out")
    try:
        group = 1008
        batch = sc.make_batch(np.random.default_rng(7), 2, group)
        batch[4].fill(opacity)
        owner.append_splats_preserving_optimizer(*batch)
        uids = owner.get_splat_uids()
        row = len(uids) - 2
        uid = int(uids[row])
        generation = owner.get_map_generation()
        old = int(np.float32(opacity).view(np.uint32))
        assert owner.read_c7b_opacity_bits_by_uid(uid, generation, group) is None
        normal = owner.checked_c7b_decay_opacity_by_uid(uid, generation, group, old)
        assert normal["skipped_protected"] == 1 and normal["queue_submissions"] == 0
        owner.set_group_state(group, 1)
        snap = owner.snapshot_optimizer_state()
        moments = snap["g_scales_opacs"].reshape(-1, 8)
        moments[row, [3, 7]] = [0.1, 0.2]
        owner.restore_optimizer_state(snap)
        generation = owner.get_map_generation()
        assert owner.read_c7b_opacity_bits_by_uid(uid, generation, group + 1) is None
        assert owner.read_c7b_opacity_bits_by_uid(uid, generation, group) == old
        wrong = owner.checked_c7b_decay_opacity_by_uid(uid, generation, group, old + 1)
        assert wrong["applied"] == wrong["queue_submissions"] == 0
        result = owner.checked_c7b_decay_opacity_by_uid(uid, generation, group, old)
        assert result["applied"] == 1 and result["committed_uids"] == [uid]
        assert result["map_generation"] == generation
        assert result["queue_submissions"] > 0 and result["backward_dispatches"] == 0
        assert result["adam_m_after_bits"] == result["adam_v_after_bits"] == 0
        assert result["opacity_before_bits"] == old
        observed = np.uint32(result["opacity_after_bits"]).view(np.float32)
        initial = float(np.float32(opacity))
        expected = 1.0 / (1.0 + np.exp(12.0 - np.log(initial / (1.0 - initial))))
        if opacity == 0.70:
            assert result["opacity_after_bits"] == int(np.float32(1e-4).view(np.uint32))
        else:
            assert observed > np.float32(1e-4)
            assert observed == pytest.approx(expected, rel=5e-6, abs=0)
        retry = owner.checked_c7b_decay_opacity_by_uid(uid, generation, group, old)
        assert retry["applied"] == retry["queue_submissions"] == 0

        after = owner.snapshot_optimizer_state()
        snap["scales_opacs"][row, 3] = observed
        moments[row, [3, 7]] = 0.0
        for key in ("splat_uids", "splat_group_ids", "xyz_ws", "sh_coeffs", "rotations", "scales_opacs",
                    "g_xyz_ws", "g_sh_coeffs_1", "g_sh_coeffs_2", "g_rotations", "g_scales_opacs"):
            assert after[key].tobytes() == snap[key].tobytes(), key
    finally:
        owner.cleanup()
