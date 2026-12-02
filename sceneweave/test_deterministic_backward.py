"""Opt-in PerSplat candidate ABI and same-input serial oracle."""

import json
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


def test_streaming_windowed_probe_limits_without_initializing_vulkan():
    import vksplat

    mod = vksplat.VkSplat()
    mod.set_persplat_backward_probe("windowed_streaming")
    mod.set_persplat_backward_probe("windowed_streaming", max_windows=2700)
    assert mod.get_persplat_backward_probe_receipt() == {"status": "no_completed_probe_step"}
    for limits in ({"max_windows": 0}, {"max_windows": 2701}, {"scratch_budget_bytes": 0},
                   {"scratch_budget_bytes": 872_449}):
        with pytest.raises(ValueError, match="scratch budget exceed"):
            mod.set_persplat_backward_probe("windowed_streaming", **limits)
    with pytest.raises(ValueError, match="legacy group freeze requires windowed"):
        mod.set_persplat_backward_probe("windowed_streaming", allow_legacy_group_freeze=True)
    with pytest.raises(vksplat.RuntimeError, match="cannot start"):
        mod.start_async_opt_worker()


def test_legacy_group_freeze_is_a_windowed_opt_in_without_initializing_vulkan():
    sys.path.insert(0, str(sc.ROOT))
    try:
        import vksplat
    finally:
        sys.path.pop(0)

    mod = vksplat.VkSplat()
    for mode in ('off', 'legacy', 'deterministic', 'windowed_extended'):
        with pytest.raises(ValueError, match='legacy group freeze requires windowed'):
            mod.set_persplat_backward_probe(mode, allow_legacy_group_freeze=True)
    mod.set_persplat_backward_probe('windowed', allow_legacy_group_freeze=True)
    with pytest.raises(vksplat.RuntimeError, match='cannot start'):
        mod.start_async_opt_worker()
    with pytest.raises(vksplat.RuntimeError, match='completed deterministic raster'):
        mod.replay_persplat_probe_oracle(1, 0, 30, 2, 0)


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


_RASTER_FIELDS = ('pixel_state', 'n_contributors', 'v_pixel_state')
_GRADIENT_FIELDS = ('v_xy_vs', 'v_inv_cov_vs_opacity', 'v_rgb')
_OPTIMIZER_WORDS = {'g_xyz_ws': 6, 'g_rotations': 8, 'g_scales_opacs': 8}
_SH_MOMENTS = ('g_sh_coeffs_1', 'g_sh_coeffs_2')


def _capture_arrays(mod, fields):
    return {field: np.array(getattr(mod, field), copy=True) for field in fields}


def _assert_exact(before, after):
    assert before.keys() == after.keys()
    for key in before:
        a, b = before[key], after[key]
        assert (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes()), key


def _assert_group_step(before, after, gradient):
    assert np.count_nonzero(gradient['v_xy_vs'][0])
    assert np.count_nonzero(gradient['v_rgb'][1])
    assert not np.count_nonzero(gradient['v_xy_vs'][1:])
    assert not np.count_nonzero(gradient['v_inv_cov_vs_opacity'][1:])
    assert not np.count_nonzero(gradient['v_rgb'][2:])
    _assert_exact({'uid': before['splat_uids']}, {'uid': after['splat_uids']})
    geometry = ('xyz_ws', 'rotations', 'scales_opacs')
    _assert_exact({f: before[f][1:] for f in geometry}, {f: after[f][1:] for f in geometry})
    assert before['xyz_ws'][0].tobytes() != after['xyz_ws'][0].tobytes()
    assert before['sh_coeffs'][1].tobytes() != after['sh_coeffs'][1].tobytes()
    _assert_exact({'sh': before['sh_coeffs'][2:]}, {'sh': after['sh_coeffs'][2:]})
    for field, words in _OPTIMIZER_WORDS.items():
        a, b = (s[field].reshape(-1, words)[1:4] for s in (before, after))
        assert np.all(a != 0)
        _assert_exact({field: a}, {field: b})
    for field in _SH_MOMENTS:
        # Four active rows occupy one SH block, interleaved by float4 coefficient.
        a, b = (s[field].reshape(12, -1, 4)[:, 1:4] for s in (before, after))
        assert np.all(a != 0) and a[:, 0].tobytes() != b[:, 0].tobytes()
        _assert_exact({field: a[:, 1:]}, {field: b[:, 1:]})


def test_windowed_legacy_group_freeze_preserves_incumbent_permissions(tmp_path):
    dataset = sc.build_dataset(tmp_path / 'ds', n_points=4, structured=True)
    (dataset / 'sparse/0/points3D.txt').write_text(
        '1 -.53 0 .11 170 40 56 .01 1 0\n'
        '2 -.45 .02 .02 45 172 64 .01 1 0\n'
        '3 -.40 .01 -.04 58 51 171 .01 1 0\n'
        '4 .81 .01 -.01 180 170 45 .01 1 0\n', encoding='utf-8',
    )
    group_ids = np.array([0, 1, 2, 2], dtype=np.int32)
    group_states = np.array([0, 1, 2], dtype=np.uint32)
    moments = (*_OPTIMIZER_WORDS, *_SH_MOMENTS)
    shape_fields = (*_RASTER_FIELDS, *_GRADIENT_FIELDS)
    reports = {}
    for mode in ('off', 'windowed'):
        mod = sc.new_trainer(dataset, tmp_path / mode)
        try:
            import vksplat

            mod.force_backward_variant(1)
            mod.set_external_strategy_mode(True)
            xyz = np.array(mod.xyz_ws, copy=True)
            assert xyz.shape == (4, 3)
            scale = np.linalg.norm(xyz[0] - xyz[3]) / np.linalg.norm(np.array([1.34, .01, -.12]))
            mod.set_gauss_params(xyz, np.tile(np.array([[1., 0, 0, 0]], dtype=np.float32), (4, 1)),
                                  np.full((4, 3), scale * .038, dtype=np.float32),
                                  np.full((4, 1), .65, dtype=np.float32), np.array(mod.sh_coeffs, copy=True))
            # Allocate moment buffers through actual training without changing parameter rows.
            mod.set_ago_param_mask(0)
            assert np.isfinite(mod.train_steps_slots([0], 1))
            mod.set_ago_param_mask(31)
            state = mod.snapshot_optimizer_state()
            for field in moments:
                state[field] = np.full_like(state[field], 0.0009765625)
            mod.restore_optimizer_state(state)
            mod.set_splat_group_ids(group_ids)
            mod.set_group_states(np.arange(3, dtype=np.int32), group_states)
            mod.render_train(0)
            visible = np.array(mod.pixel_state)[..., 3]
            mod.set_group_state(2, 4)  # Only this forward visibility control excludes the LOCKED rows.
            mod.render_train(0)
            excluded = np.array(mod.pixel_state)[..., 3]
            mod.set_group_state(2, 2)
            np.testing.assert_array_equal(mod.get_device_group_ids(), group_ids)
            np.testing.assert_array_equal(mod.get_device_group_state(), group_states)
            before = mod.snapshot_optimizer_state()
            if mode == 'windowed':
                mod.set_persplat_backward_probe(mode, max_windows=9, scratch_budget_bytes=872_448,
                                                allow_legacy_group_freeze=True)
            work_before = mod.get_work_counters()
            loss = mod.train_steps_slots([0], 2)
            work_after = mod.get_work_counters()
            assert np.isfinite(loss)
            actual = _capture_arrays(mod, shape_fields)
            assert all(np.isfinite(v).all() for v in actual.values())
            after = mod.snapshot_optimizer_state()
            gradient = {f: actual[f] for f in _GRADIENT_FIELDS}
            _assert_group_step(before, after, gradient)
            tiles = work_after['backward_tiles_total'] - work_before['backward_tiles_total']
            assert tiles == 12
            layout = mod.snapshot_sorted_raster_inputs(work_after['tile_intersections_last'], tiles)
            offsets, rows = layout['tile_offsets'], layout['splat_rows']
            row_sets = [set(rows[lo:hi].tolist()) for lo, hi in zip(offsets[:-1], offsets[1:], strict=True)]
            # A lower transmittance than the excluded control proves visible protected contribution.
            visibility_delta = (visible.reshape(48, 64) < excluded.reshape(48, 64))
            contributing = []
            for tile, subset in enumerate(row_sets):
                y, x = tile // 4 * 16, tile % 4 * 16
                if visibility_delta[y:y+16, x:x+16].any():
                    contributing.append(subset)
            assert {0, 1, 2} in contributing and {3} in contributing
            reports[mode] = (loss, {f: actual[f] for f in _RASTER_FIELDS},
                             {f: layout[f] for f in ('tile_offsets', 'splat_rows', 'splat_uids', 'keys')})
            receipt = mod.get_persplat_backward_probe_receipt()
            (tmp_path / f'{mode}_receipt.json').write_text(json.dumps({
                'loss': loss, 'before': work_before, 'after': work_after, 'probe': receipt,
                'device_group_ids': mod.get_device_group_ids().tolist(),
                'device_group_state': mod.get_device_group_state().tolist(),
                'visible_protected_tiles': [sorted(ids) for ids in contributing],
            }, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            np.savez(tmp_path / f'{mode}_typed.npz', **actual, visible=visible, excluded=excluded,
                     **{f'before_{f}': before[f] for f in moments}, **{f'after_{f}': after[f] for f in moments})
            if mode == 'windowed':
                assert receipt['status'] == 'deterministic' and receipt['fallback'] is None, receipt
                assert receipt['legacy_group_freeze_flags'] == 3
                assert receipt['emitter_dispatches'] == 1
                assert work_after['backward_dispatches'] - work_before['backward_dispatches'] == 1
                scope = (2, 0, receipt['intersections'], tiles, receipt['map_generation'])
                mod.replay_persplat_probe_oracle(*scope)
                _assert_exact(gradient, _capture_arrays(mod, _GRADIENT_FIELDS))
                assert mod.get_work_counters()['backward_dispatches'] - work_after['backward_dispatches'] == tiles
                mod.set_group_state(1, 0)
                with pytest.raises(vksplat.RuntimeError, match='completed deterministic raster'):
                    mod.replay_persplat_probe_oracle(*scope)
        finally:
            mod.cleanup()
    (ref_loss, ref_raster, ref_layout), (ordered_loss, ordered_raster, ordered_layout) = reports.values()
    assert np.float32(ref_loss).tobytes() == np.float32(ordered_loss).tobytes()
    _assert_exact(ref_raster, ordered_raster)
    _assert_exact(ref_layout, ordered_layout)
