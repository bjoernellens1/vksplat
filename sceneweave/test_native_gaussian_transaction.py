"""Exercise the checked native Gaussian publication boundary on a Vulkan map."""

import numpy as np
import pytest

import append_scenario as sc


def _uids(values=()):
    return np.asarray(values, dtype=np.uint64)


def _batch(uids=(), group=0, seed=42):
    return (_uids(uids), *sc.make_batch(np.random.default_rng(seed), len(uids), group))


def _moments_by_row(snap, key, width):
    raw = np.asarray(snap[key]).reshape(-1)
    n = int(snap["num_splats"])
    if key.startswith("g_sh"):
        # The live native shader packs SH in 32-row blocks of float4 bands.
        return raw.reshape(-1, 12, 32, 4).transpose(0, 2, 1, 3).reshape(-1, width)[:n]
    return raw.reshape(-1, width)[:n]


def _make_trainer(tmp_path):
    ds = sc.build_dataset(tmp_path / "ds", n_points=65)
    mod = sc.new_trainer(ds, tmp_path / "out")
    mod.set_ago_telemetry_enabled(True)
    mod.train_step(0, 0)
    return mod


@pytest.fixture
def legacy_transaction_trainer(tmp_path):
    mod = _make_trainer(tmp_path)
    try:
        yield mod
    finally:
        mod.cleanup()


def test_mixed_gaussian_transaction_preserves_survivors_and_adam(legacy_transaction_trainer):
    mod = legacy_transaction_trainer
    before = mod.snapshot_ago_state()
    generation = mod.get_map_generation()
    uids = before["splat_uids"]
    birth = np.arange(before["next_splat_uid"], before["next_splat_uid"] + 3, dtype=np.uint64)
    update = _batch(uids[[31, 64]], group=5)
    insert = _batch(birth, group=7, seed=91)
    receipt = mod.apply_gaussian_transaction(generation, uids[[0, 32]], *update, *insert)
    after = mod.snapshot_ago_state()

    keep = np.delete(np.arange(len(uids)), [0, 32])
    untouched = np.isin(keep, [31, 64], invert=True)
    n = len(keep) + len(birth)
    assert receipt["num_splats"] == n
    assert receipt["map_generation"] == mod.get_map_generation() == generation + 1
    np.testing.assert_array_equal(after["splat_uids"], np.concatenate((uids[keep], birth)))
    updated_slots = np.flatnonzero(~untouched)
    new_slots = np.arange(len(keep), n)
    for key, update_col in (("xyz_ws", 1), ("sh_coeffs", 2), ("rotations", 3)):
        np.testing.assert_array_equal(after[key][:len(keep)][untouched], before[key][keep[untouched]])
        np.testing.assert_array_equal(after[key][updated_slots], update[update_col])
        np.testing.assert_array_equal(after[key][new_slots], insert[update_col])
    before_so = before["scales_opacs"]
    after_so = after["scales_opacs"]
    np.testing.assert_array_equal(after_so[:len(keep)][untouched], before_so[keep[untouched]])
    np.testing.assert_array_equal(after_so[updated_slots], np.column_stack((update[4], update[5])))
    np.testing.assert_array_equal(after_so[new_slots], np.column_stack((insert[4], insert[5])))
    assert np.all(after["splat_group_ids"][updated_slots] == 5)
    assert np.all(after["splat_group_ids"][new_slots] == 7)
    for key, width in (("g_xyz_ws", 6), ("g_sh_coeffs_1", 48), ("g_sh_coeffs_2", 48),
                       ("g_rotations", 8), ("g_scales_opacs", 8), ("ago_telemetry", 8)):
        expected = _moments_by_row(before, key, width)
        actual = _moments_by_row(after, key, width)
        if key == "g_xyz_ws":
            assert np.any(expected[keep[untouched]])
        np.testing.assert_array_equal(actual[:len(keep)][untouched], expected[keep[untouched]])
        assert not np.any(actual[updated_slots]), key
        assert not np.any(actual[new_slots]), key
    mod.train_step(1, 1)
    assert np.isfinite(np.asarray(mod.xyz_ws)).all()


def test_invalid_or_aborted_transaction_keeps_live_state_and_allows_retry(legacy_transaction_trainer):
    mod = legacy_transaction_trainer
    before = mod.snapshot_optimizer_state()
    generation = mod.get_map_generation()
    uids = before["splat_uids"]
    update = _batch(uids[[2]])
    insert = _batch([before["next_splat_uid"]])
    args = (generation, uids[[1]], *update, *insert)

    with pytest.raises(ValueError, match="generation"):
        mod.apply_gaussian_transaction(generation + 1, *args[1:])
    with pytest.raises(ValueError, match="UID"):
        mod.apply_gaussian_transaction(generation, uids[[2]], *update, *insert)
    from vksplat import RuntimeError as VkRuntimeError

    callbacks = []
    for stage in ("before_submit", "after_fence", "before_publication"):
        mod._fail_next_gaussian_transaction_for_test(stage)
        with pytest.raises(VkRuntimeError, match="Injected"):
            mod.apply_gaussian_transaction(*args, before_publish=lambda: callbacks.append(stage))
        assert not callbacks
        assert not mod.native_transaction_quarantined()
        assert mod.get_map_generation() == generation
        after = mod.snapshot_optimizer_state()
        for key in ("splat_uids", "xyz_ws", "rotations", "sh_coeffs", "scales_opacs",
                    "g_xyz_ws", "g_sh_coeffs_1", "g_sh_coeffs_2", "g_rotations", "g_scales_opacs"):
            np.testing.assert_array_equal(after[key], before[key])
        assert after["next_splat_uid"] == before["next_splat_uid"]
    assert mod.apply_gaussian_transaction(*args)["map_generation"] == generation + 1


def test_retract_to_empty_then_insert_and_preserve_noop_generation(legacy_transaction_trainer):
    mod = legacy_transaction_trainer
    before = mod.snapshot_optimizer_state()
    generation = mod.get_map_generation()
    empty = _batch()
    no_op = mod.apply_gaussian_transaction(generation, _uids(), *empty, *empty)
    assert no_op["map_generation"] == generation
    retired = mod.apply_gaussian_transaction(generation, before["splat_uids"], *empty, *empty)
    assert retired["num_splats"] == 0
    assert not len(mod.get_splat_uids())
    with pytest.raises(ValueError, match="UID"):
        mod.apply_gaussian_transaction(retired["map_generation"], _uids(), *empty,
                                       *_batch(before["splat_uids"][:1]))
    born = _batch([before["next_splat_uid"]])
    result = mod.apply_gaussian_transaction(retired["map_generation"], _uids(), *empty, *born)
    assert result["num_splats"] == 1
    np.testing.assert_array_equal(mod.get_splat_uids(), born[0])
    mod.train_step(1, 1)


def test_checked_transaction_binding_available_without_a_device():
    import vksplat

    mod = vksplat.VkSplat()
    assert hasattr(mod, "apply_gaussian_transaction")
    assert not mod.native_transaction_quarantined()

    with pytest.raises(RuntimeError, match="initialized"):
        mod.apply_gaussian_transaction(mod.get_map_generation(), _uids(), *_batch(), *_batch([1]))



def test_tentative_verification_requires_authorization_and_preserves_live_state(legacy_transaction_trainer):
    mod = legacy_transaction_trainer
    empty = _batch()
    old = mod.snapshot_ago_state()
    birth = _batch([old["next_splat_uid"]])
    start = mod.get_map_generation()
    insert = mod.apply_gaussian_transaction(start, _uids(), *empty, *birth, tentative_insert_uids=birth[0])
    assert insert["map_generation"] == start + 1
    assert mod.get_splat_states()[-1] == 0
    assert mod.get_splat_uids()[-1] == birth[0][0]
    mod.train_step(1, 1)

    pending = mod.snapshot_ago_state()
    args = (insert["map_generation"], _uids(), *empty, *empty)
    with pytest.raises(ValueError, match="physical authorization"):
        mod.apply_gaussian_transaction(*args, verified_uids=birth[0])
    with pytest.raises(ValueError, match="tentative UID"):
        mod.apply_gaussian_transaction(*args, verified_uids=old["splat_uids"][:1], before_publish=lambda: None)

    def reject():
        assert mod.get_map_generation() == insert["map_generation"]
        assert mod.get_splat_states()[-1] == 0
        raise ValueError("injected paired Rust commit failure")

    with pytest.raises(ValueError, match="paired Rust"):
        mod.apply_gaussian_transaction(*args, verified_uids=birth[0], before_publish=reject)
    assert mod.get_map_generation() == insert["map_generation"]
    assert mod.get_splat_states()[-1] == 0
    assert not mod.native_transaction_quarantined()

    verified = mod.apply_gaussian_transaction(*args, verified_uids=birth[0], before_publish=lambda: None)
    assert verified["map_generation"] == insert["map_generation"] + 1
    assert mod.get_splat_states()[-1] == 3
    confirmed = mod.snapshot_ago_state()
    for key in ("splat_uids", "xyz_ws", "rotations", "sh_coeffs", "scales_opacs",
                "g_xyz_ws", "g_sh_coeffs_1", "g_sh_coeffs_2", "g_rotations", "g_scales_opacs", "ago_telemetry"):
        np.testing.assert_array_equal(pending[key], confirmed[key])

    kept = mod.apply_gaussian_transaction(verified["map_generation"], birth[0], *empty, *empty)
    np.testing.assert_array_equal(mod.get_splat_uids(), old["splat_uids"])
    assert kept["map_generation"] == verified["map_generation"] + 1
    mod.train_step(2, 2)
    assert np.isfinite(np.asarray(mod.xyz_ws)).all()


def test_unconfirmed_submission_quarantines_without_publication(legacy_transaction_trainer):
    from vksplat import RuntimeError as VkRuntimeError

    mod = legacy_transaction_trainer
    generation = mod.get_map_generation()
    before = mod.snapshot_optimizer_state()
    callbacks = []
    empty = _batch()
    birth = _batch([before["next_splat_uid"]])
    args = (generation, _uids(), *empty, *birth)
    mod._fail_next_gaussian_transaction_for_test("unconfirmed_submission")
    with pytest.raises(VkRuntimeError, match="unconfirmed"):
        mod.apply_gaussian_transaction(*args, before_publish=lambda: callbacks.append(True))
    assert mod.native_transaction_quarantined()
    assert mod.get_map_generation() == generation
    np.testing.assert_array_equal(mod.get_splat_uids(), before["splat_uids"])
    assert callbacks == []
    with pytest.raises(RuntimeError, match="quarantined"):
        mod.apply_gaussian_transaction(*args)
    with pytest.raises(RuntimeError, match="quarantined"):
        mod.train_step(1, 1)


_GEOMETRY_MOMENTS = {"g_xyz_ws": 6, "g_rotations": 8}
_PRESERVED_MOMENTS = {"g_sh_coeffs_1": 48, "g_sh_coeffs_2": 48, "g_scales_opacs": 8}
_PERMISSION_ROWS = [31, 32, 33, 46, 64]
_GEOMETRY_METADATA = (
    "splat_uids", "splat_group_ids", "group_state", "splat_states",
    "per_gaussian_param_masks", "device_group_ids", "device_group_states",
    "device_splat_states", "device_param_masks",
)


def _checked_geometry_snapshot(mod):
    snap = mod.snapshot_ago_state()
    snap["device_group_ids"] = mod.get_device_group_ids()[:snap["num_splats"]]
    uids = snap["splat_uids"][_PERMISSION_ROWS]
    authority = mod.read_checked_geometry_permissions(uids)
    np.testing.assert_array_equal(authority["uids"], uids)
    np.testing.assert_array_equal(authority["group_ids"], snap["device_group_ids"][_PERMISSION_ROWS])
    snap["geometry_generation"] = authority["map_generation"]
    snap["optimizer_cursor"] = authority["optimizer_cursor"]
    for key in ("group_states", "splat_states", "param_masks"):
        snap[f"device_{key}"] = np.asarray(authority[key], dtype=np.uint32)
    return snap


@pytest.fixture
def checked_geometry_fixture(tmp_path):
    mod = _make_trainer(tmp_path)
    try:
        seed = mod.snapshot_ago_state()
        n = seed["num_splats"]
        assert n == 65
        # A checked edit targets tentative rows 31 and 64. Row 32 is verified
        # in the same hypothesis group, across the native SH packing boundary.
        # Row 33 is measured in a separate group. Row 46 is tentative but
        # has only SH permission, so a matching geometry request must fail.
        seed["splat_group_ids"] = np.full(n, -1, dtype=np.int32)
        seed["splat_group_ids"][_PERMISSION_ROWS] = [7, 7, 8, 7, 7]
        seed["splat_states"] = np.full(n, 0xFFFFFFFF, dtype=np.uint32)
        seed["splat_states"][_PERMISSION_ROWS] = [0, 3, 5, 0, 0]
        seed["per_gaussian_param_masks"] = np.full(n, 63, dtype=np.uint32)
        seed["per_gaussian_param_masks"][_PERMISSION_ROWS] = [31, 48, 63, 48, 23]
        # Use the normal native snapshot restore to author nonzero, distinguishable
        # raw Adam lanes, including rotation lanes that can be zero in a tiny scene.
        for index, key in enumerate({**_GEOMETRY_MOMENTS, **_PRESERVED_MOMENTS}, 1):
            source = np.asarray(seed[key])
            seed[key] = (index + np.arange(source.size, dtype=np.float32) / 4096).reshape(source.shape)
        mod.restore_ago_state(seed)
        mod.set_group_state(7, 1)
        mod.set_group_state(8, 0)
        before = _checked_geometry_snapshot(mod)
        np.testing.assert_array_equal(before["device_group_ids"][_PERMISSION_ROWS], [7, 7, 8, 7, 7])
        np.testing.assert_array_equal(before["device_group_states"], [1, 1, 0, 1, 1])
        np.testing.assert_array_equal(before["device_splat_states"], [0, 3, 5, 0, 0])
        np.testing.assert_array_equal(before["device_param_masks"], [31, 48, 63, 48, 23])
        np.testing.assert_array_equal(before["splat_states"][_PERMISSION_ROWS], before["device_splat_states"])
        np.testing.assert_array_equal(
            before["per_gaussian_param_masks"][_PERMISSION_ROWS], before["device_param_masks"],
        )
        for key, width in {**_GEOMETRY_MOMENTS, **_PRESERVED_MOMENTS}.items():
            _assert_native_bytes(before[key], seed[key], key)
            assert np.all(_moments_by_row(before, key, width)[_PERMISSION_ROWS] != 0), key
        yield mod, before
    finally:
        mod.cleanup()


def _assert_native_bytes(actual, expected, key):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, key
    np.testing.assert_array_equal(
        np.ascontiguousarray(actual).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
        err_msg=key,
    )


def _geometry_request(snap, rows):
    uids = snap["splat_uids"][rows]
    xyz = snap["xyz_ws"][rows] + np.asarray([0.125, -0.0625, 0.03125], dtype=np.float32)
    quats = np.zeros((len(rows), 4), dtype=np.float32)
    quats[np.arange(len(rows)), 1 + np.asarray(rows) % 2] = 1
    return (
        snap["geometry_generation"], snap["optimizer_cursor"], uids, snap["splat_group_ids"][rows],
        snap["splat_states"][rows], snap["per_gaussian_param_masks"][rows], xyz, quats,
    )


def test_checked_geometry_binding_refuses_an_uninitialized_session():
    import vksplat

    mod = vksplat.VkSplat()
    callbacks = []
    with pytest.raises(RuntimeError, match="initialized"):
        mod.apply_checked_geometry_transaction(
            mod.get_map_generation(), 0, _uids([1]), np.asarray([7], dtype=np.int32),
            np.asarray([0], dtype=np.uint32), np.asarray([31], dtype=np.uint32),
            np.zeros((1, 3), dtype=np.float32), np.asarray([[1, 0, 0, 0]], dtype=np.float32),
            before_publish=lambda: callbacks.append(True),
        )
    assert callbacks == []
    assert not mod.native_transaction_quarantined()


def _assert_checked_geometry_unchanged(mod, before, generation):
    assert mod.get_map_generation() == generation
    assert not mod.native_transaction_quarantined()
    after = _checked_geometry_snapshot(mod)
    for key in ("num_splats", "next_splat_uid", "step", "geometry_generation", "optimizer_cursor"):
        assert after[key] == before[key], key
    for key in (
        *_GEOMETRY_METADATA, "xyz_ws", "rotations", "sh_coeffs", "scales_opacs",
        *_GEOMETRY_MOMENTS, *_PRESERVED_MOMENTS,
    ):
        _assert_native_bytes(after[key], before[key], key)


def test_checked_geometry_preserves_verified_same_hypothesis_neighbor(checked_geometry_fixture):
    mod, before = checked_geometry_fixture
    rows = [64, 31]  # Receipt must preserve caller UID ordering.
    args = _geometry_request(before, rows)
    generation, cursor, uids, _, _, _, xyz, quats = args
    callbacks = []
    receipt = mod.apply_checked_geometry_transaction(*args, before_publish=lambda: callbacks.append(True))
    after = _checked_geometry_snapshot(mod)
    assert callbacks == [True]
    assert receipt == {
        "map_generation": generation + 1,
        "num_splats": before["num_splats"],
        "optimizer_cursor": cursor,
        "committed_uids": uids.tolist(),
    }
    assert mod.get_map_generation() == generation + 1
    assert after["geometry_generation"] == generation + 1
    for key in ("num_splats", "next_splat_uid", "step", "optimizer_cursor"):
        assert after[key] == before[key], key
    for key, replacement in (("xyz_ws", xyz), ("rotations", quats)):
        expected = before[key].copy()
        assert np.all(np.any(expected[rows] != replacement, axis=1))
        expected[rows] = replacement
        _assert_native_bytes(after[key], expected, key)
    for key, width in _GEOMETRY_MOMENTS.items():
        expected = before[key].copy()
        expected.reshape(-1, width)[rows] = 0
        _assert_native_bytes(after[key], expected, key)
    for key in (*_GEOMETRY_METADATA, "sh_coeffs", "scales_opacs", *_PRESERVED_MOMENTS):
        _assert_native_bytes(after[key], before[key], key)


def test_checked_geometry_refuses_stale_or_protected_uid_batches(checked_geometry_fixture):
    mod, before = checked_geometry_fixture
    args = _geometry_request(before, [64, 31])
    generation, cursor, uids, groups, states, masks, xyz, quats = args
    callbacks = []
    requests = {
        "stale map generation": (generation - 1, *args[1:]),
        "wrong optimizer cursor": (generation, cursor + 1, *args[2:]),
        "duplicate UID": (generation, cursor, np.repeat(uids[:1], 2), groups, states, masks, xyz, quats),
        "missing UID": (generation, cursor, _uids([uids[0], before["next_splat_uid"] + 17]), groups, states, masks, xyz, quats),
        "wrong group": (generation, cursor, uids, groups + 1, states, masks, xyz, quats),
        "wrong state": (generation, cursor, uids, groups, states + 1, masks, xyz, quats),
        "wrong mask": (generation, cursor, uids, groups, states, masks ^ 1, xyz, quats),
        "verified neighbor": _geometry_request(before, [32]),
        "measured row": _geometry_request(before, [33]),
        "mixed tentative and verified": _geometry_request(before, [64, 32]),
    }
    for label, request in requests.items():
        with pytest.raises(ValueError):
            mod.apply_checked_geometry_transaction(*request, before_publish=lambda: callbacks.append(label))
        assert callbacks == [], label
        _assert_checked_geometry_unchanged(mod, before, generation)


def test_checked_geometry_refuses_matching_appearance_only_mask(checked_geometry_fixture):
    mod, before = checked_geometry_fixture
    args = _geometry_request(before, [64, 46])
    # Both UIDs are tentative in group 7. The caller exactly matches the SH-only
    # permission read back for row 46, so a mismatch alone cannot explain refusal.
    assert args[3].tolist() == [7, 7]
    assert args[4].tolist() == [0, 0]
    assert args[5].tolist() == [23, 48]
    assert before["device_param_masks"][_PERMISSION_ROWS.index(46)] == args[5][1]
    callbacks = []
    with pytest.raises(ValueError, match="geometry|permission|mask"):
        mod.apply_checked_geometry_transaction(*args, before_publish=lambda: callbacks.append(True))
    assert callbacks == []
    _assert_checked_geometry_unchanged(mod, before, args[0])


def test_checked_geometry_refuses_nested_legacy_reanchor_before_mutation(checked_geometry_fixture):
    mod, before = checked_geometry_fixture
    args = _geometry_request(before, [64, 31])
    generation = args[0]
    x = before["xyz_ws"][[32]] + np.asarray([0.25, 0.125, -0.5], dtype=np.float32)
    q = np.asarray([[0, 0, 0, 1]], dtype=np.float32)
    scales = before["scales_opacs"][[32], :3].copy()
    empty_sh_dc = np.empty((0, 3), dtype=np.float32)
    no_state_change = np.empty(0, dtype=np.uint32)
    payload = (x, scales, q, empty_sh_dc, no_state_change)
    callback_attempts = []
    nested_calls = (
        (mod.reanchor_splats_by_uid, (before["splat_uids"][[32]], generation)),
        (mod.reanchor_splats_sparse, (np.asarray([32], dtype=np.uint32),)),
    )
    for entry, identity in nested_calls:
        def reenter():
            callback_attempts.append(entry.__name__)
            entry(*identity, *payload)

        with pytest.raises(RuntimeError, match="publication callback"):
            mod.apply_checked_geometry_transaction(*args, before_publish=reenter)
        _assert_checked_geometry_unchanged(mod, before, generation)
    assert callback_attempts == ["reanchor_splats_by_uid", "reanchor_splats_sparse"]


def test_checked_geometry_refuses_old_cursor_after_repeated_optimizer_label(checked_geometry_fixture):
    mod, _ = checked_geometry_fixture
    nominal_step = 7
    mod.train_step(0, nominal_step)
    before = _checked_geometry_snapshot(mod)
    args = _geometry_request(before, [64, 31])
    mod.train_step(0, nominal_step)
    current = _checked_geometry_snapshot(mod)
    assert current["step"] == before["step"]
    assert current["geometry_generation"] == before["geometry_generation"]
    assert current["optimizer_cursor"] > before["optimizer_cursor"]
    assert np.any(current["g_xyz_ws"] != before["g_xyz_ws"])
    for key in _GEOMETRY_METADATA:
        _assert_native_bytes(current[key], before[key], key)
    callbacks = []
    with pytest.raises(ValueError, match="cursor|optimizer"):
        mod.apply_checked_geometry_transaction(*args, before_publish=lambda: callbacks.append(True))
    assert callbacks == []
    _assert_checked_geometry_unchanged(mod, current, args[0])


def test_checked_geometry_confirmed_failures_allow_same_request_retry(checked_geometry_fixture):
    from vksplat import RuntimeError as VkRuntimeError

    mod, before = checked_geometry_fixture
    args = _geometry_request(before, [64, 31])
    generation = args[0]
    callbacks = []

    def attempted_publish():
        callbacks.append(True)

    for stage in ("before_submit", "after_fence", "before_publication"):
        mod._fail_next_gaussian_transaction_for_test(stage)
        with pytest.raises(VkRuntimeError, match="Injected"):
            mod.apply_checked_geometry_transaction(*args, before_publish=attempted_publish)
        assert callbacks == [], stage
        _assert_checked_geometry_unchanged(mod, before, generation)

    def refuse_publication():
        callbacks.append(False)
        raise ValueError("paired publication refused")

    with pytest.raises(ValueError, match="paired publication refused"):
        mod.apply_checked_geometry_transaction(*args, before_publish=refuse_publication)
    assert callbacks == [False]
    _assert_checked_geometry_unchanged(mod, before, generation)
    receipt = mod.apply_checked_geometry_transaction(*args, before_publish=attempted_publish)
    assert callbacks == [False, True]
    assert receipt["map_generation"] == generation + 1
    assert receipt["committed_uids"] == args[2].tolist()
    _assert_native_bytes(_checked_geometry_snapshot(mod)["xyz_ws"][[64, 31]], args[6], "retry XYZ")


def test_checked_geometry_unconfirmed_submission_is_sticky(checked_geometry_fixture):
    from vksplat import RuntimeError as VkRuntimeError

    mod, before = checked_geometry_fixture
    args = _geometry_request(before, [64, 31])
    callbacks = []

    def attempted_publish():
        callbacks.append(True)

    mod._fail_next_gaussian_transaction_for_test("unconfirmed_submission")
    with pytest.raises(VkRuntimeError, match="unconfirmed"):
        mod.apply_checked_geometry_transaction(*args, before_publish=attempted_publish)
    assert mod.native_transaction_quarantined()
    assert mod.get_map_generation() == args[0]
    _assert_native_bytes(mod.get_splat_uids(), before["splat_uids"], "host UID publication")
    assert callbacks == []
    with pytest.raises(RuntimeError, match="quarantined"):
        mod.apply_checked_geometry_transaction(*args, before_publish=attempted_publish)
    with pytest.raises(RuntimeError, match="quarantined"):
        mod.train_step(1, 1)
    assert mod.native_transaction_quarantined()
    assert callbacks == []
