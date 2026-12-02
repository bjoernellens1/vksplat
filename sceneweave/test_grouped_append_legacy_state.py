"""Synthetic Vulkan regression for grouped appends after evidence-state activation."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from append_scenario import build_dataset

LEGACY_GROUP = 0xFFFFFFFF
MEASURED = 5
GROUP_CASES = {
    "normal_default": (3, None, LEGACY_GROUP, True),
    "imagined_default": (10, None, LEGACY_GROUP, False),
    "ungrouped_default": (-1, None, MEASURED, True),
    "explicit_unobserved_normal": (3, 0, 0, False),
    "explicit_trainable_imagined": (10, 2, 2, True),
}


def _get_params(snapshot):
    n = snapshot["num_splats"]
    return {
        "xyz": snapshot["xyz_ws"].reshape(n, -1)[:, :3],
        "rotation": snapshot["rotations"].reshape(n, 4),
        "scale_opacity": snapshot["scales_opacs"].reshape(n, 4),
        "sh": snapshot["sh_coeffs"].reshape(n, 16, 3),
    }


def _train_and_read_back(mod):
    bootstrap = mod.snapshot_optimizer_state()
    count = bootstrap["num_splats"]
    initial_uids = bootstrap["splat_uids"].copy()
    params = _get_params(bootstrap)
    groups = np.full(count, -1, dtype=np.int32)
    groups[:8] = 10
    mod.set_splat_group_ids(groups)
    initial_states = np.full(count, MEASURED, dtype=np.uint32)
    initial_states[:8] = 3  # Existing metric-verified predictive rows.
    mod.set_splat_states(initial_states)
    mod.set_group_state(3, 0)
    mod.set_group_state(10, 1)

    width = 12
    rows = {}
    for index, (case, (group_id, explicit_state, _, _)) in enumerate(GROUP_CASES.items()):
        offset = np.array([0.004 * (index + 1), 0.004, 0.0], dtype=np.float32)
        sh = np.zeros((width, 16, 3), dtype=np.float32)
        sh[:, 0, :] = 0.5
        explicit_args = () if explicit_state is None else (np.full(width, explicit_state, dtype=np.uint32),)
        appended = mod.append_splats_preserving_optimizer(
            params["xyz"][:width] + offset,
            sh,
            params["rotation"][:width],
            np.ascontiguousarray(params["scale_opacity"][:width, :3]),
            np.full(width, 1.7346, dtype=np.float32),
            np.full(width, group_id, dtype=np.int32),
            *explicit_args,
        )
        assert appended == count + width
        rows[case] = slice(count, appended)
        count = appended

    before = mod.snapshot_optimizer_state()
    assert np.array_equal(before["splat_uids"][:len(initial_uids)], initial_uids)
    assert len(set(before["splat_uids"])) == count
    assert np.array_equal(before["splat_states"][:len(initial_states)], initial_states)
    for case, (group_id, _, _, _) in GROUP_CASES.items():
        assert np.all(before["splat_group_ids"][rows[case]] == group_id)
    backward_before = mod.get_work_counters()["backward_dispatches"]
    for step in range(3, 7):
        mod.train_step(0, step)
    backward_delta = mod.get_work_counters()["backward_dispatches"] - backward_before
    after = mod.snapshot_optimizer_state()
    assert backward_delta == 4
    assert np.array_equal(after["splat_uids"], before["splat_uids"])
    assert np.array_equal(after["splat_states"], before["splat_states"])

    before_params, after_params = _get_params(before), _get_params(after)
    results = {}
    for case, (_, _, expected, trainable) in GROUP_CASES.items():
        selected = rows[case]
        state = np.unique(before["splat_states"][selected]).tolist()
        delta = {key: float(np.max(np.abs(after_params[key][selected] - values[selected])))
                 for key, values in before_params.items()}
        # A nonzero SH update provides an observed-gradient check even for frozen geometry.
        geometric_deltas = [delta[key] for key in ("xyz", "rotation", "scale_opacity")]
        optimizer_behavior = delta["sh"] > 0 and (
            delta["xyz"] > 0 if trainable else max(geometric_deltas) == 0
        )
        results[case] = {"states": state, "expected_state": expected,
                         "max_native_parameter_delta": delta, "optimizer_behavior_passed": optimizer_behavior,
                         "passed": state == [expected] and optimizer_behavior}
    return {"backward_dispatches": backward_delta, "cases": results,
            "passed": all(row["passed"] for row in results.values())}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--binding-dir", type=Path, required=True)
    parser.add_argument("--shader-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.binding_dir), str(args.shader_dir.parent)]
    import vksplat
    from simple_trainer import TrainerConfig, join_dir

    binding = Path(vksplat.__file__).resolve()
    assert binding.parent == args.binding_dir.resolve()
    args.output.mkdir()
    dataset = build_dataset(args.output / "colmap", n_points=64)
    config = TrainerConfig(
        dataset_dir=str(dataset), image_dir=join_dir(str(dataset), "images"), mask_dir="",
        sparse_dir=join_dir(str(dataset), "sparse/0"), output_dir=str(args.output / "trainer"),
        train_steps=20, max_steps=120, enable_viewer=False, save_train_renders=False,
    )
    mod = vksplat.VkSplat()
    mod.initialize(f"{args.shader_dir.resolve()}/", -1)
    try:
        mod.set_train_config(asdict(config))
        for step in range(3):
            mod.train_step(0, step)
        receipt = _train_and_read_back(mod)
    finally:
        mod.cleanup()
    with (args.output / "receipt.json").open("x") as output:
        json.dump({"binding": str(binding), **receipt}, output, indent=2, allow_nan=False)
        output.write("\n")
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
