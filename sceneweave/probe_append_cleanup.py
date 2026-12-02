"""Exercise the normal Python append and immediate explicit cleanup boundary."""

import argparse
import ctypes
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np


def run(args):
    runtime = args.runtime.resolve()
    sys.path.insert(0, str(runtime))
    from simple_trainer import TrainerConfig

    import vksplat

    assert Path(vksplat.__file__).resolve().parent == runtime
    native = ctypes.CDLL(None)
    observed_submits = native.mock_submits if args.mock else native.observe_submits
    trainer = vksplat.VkSplat()
    trainer.initialize(str(runtime / "shader") + "/", 0)
    closed = False
    try:
        fixture = args.fixture.resolve()
        config = TrainerConfig(
            dataset_dir=str(fixture),
            image_dir=str(fixture / "images") + "/",
            sparse_dir=str(fixture / "sparse/0") + "/",
            mask_dir="",
            output_dir=str(args.out),
            train_steps=100,
            max_steps=50000,
            enable_viewer=False,
            save_train_renders=False,
        )
        config.data_factor = 1
        config.refine_start_iter, config.refine_stop_iter = 100000, 200000
        trainer.set_train_config(asdict(config))
        trainer.set_async_frame_upload(False)
        trainer.clear_train_frames()
        generation = trainer.get_map_generation()
        seed = trainer.get_splat_uids().tolist()
        assert seed == list(range(1, 17))

        pose = np.eye(4, dtype=np.float32)
        pose[:3, 3] = [0.5, 0.25, 0.125]
        rgba = np.zeros((2, 2, 4), dtype=np.uint8)
        rgba.flat[3] = 255
        slot = trainer.append_train_frame(rgba, pose, 7, 8, 1, 2, "row0")
        trainer.set_train_depth(slot, np.array([[1, 1], [2, 2]], dtype=np.float32))
        count = args.rows
        xyz = np.broadcast_to(np.array([0, 0.01, 0.5], np.float32), (count, 3)).copy()
        xyz[:, 0] = np.arange(count, dtype=np.float32) * np.float32(0.005)
        sh = np.zeros((count, 16, 3), dtype=np.float32)
        sh[:, 0, :] = [0.12, 0.13, 0.14]
        rotation = np.zeros((count, 4), dtype=np.float32)
        rotation[:, 0] = 1
        scale = np.broadcast_to(
            np.array([0.01, 0.02, 0.03], np.float32), (count, 3)
        ).copy()
        opacity = np.full(count, 0.85, dtype=np.float32)
        groups = np.full(count, 3, dtype=np.int32)
        if args.mock:
            native.mock_cleanup_watch_next_submit()
        before = observed_submits()
        live = trainer.append_splats_preserving_optimizer(
            xyz, sh, rotation, scale, opacity, groups
        )
        append_work = observed_submits() - before
        assert append_work == 1 and live == count + len(seed)
        assert (
            trainer.get_map_generation() == generation + 1
            and trainer.get_splat_uids().tolist() == list(range(1, live + 1))
        )
        if args.mock:
            assert (
                native.mock_cleanup_pending()
                and native.mock_cleanup_completed_waits() == 0
            )
        before_cleanup = observed_submits()
        if args.retry:
            fallback_before = native.mock_queue_idle_fallbacks()
            native.mock_cleanup_block_full_waits(1)
            before_destroy = native.mock_buffer_count()
            try:
                trainer.cleanup()
            except vksplat.RuntimeError as error:
                assert "retirement" in str(error)
            else:
                closed = True
                raise AssertionError(
                    "Cleanup returned while whole-queue retirement was unconfirmed"
                )
            assert (
                native.mock_cleanup_pending()
                and native.mock_buffer_count() == before_destroy
            )
            assert native.mock_cleanup_unsafe_destroys() == 0
            assert native.mock_queue_idle_fallbacks() == fallback_before + 1
            assert native.mock_cleanup_append_fence_waits() == 0
            native.mock_cleanup_block_full_waits(0)
            native.mock_fail_next_device_idle()
        trainer.cleanup()
        closed = True
        cleanup_work = observed_submits() - before_cleanup
        assert cleanup_work == 0
        if args.mock:
            assert native.mock_cleanup_unsafe_destroys() == 0, (
                "Destroyed a buffer before the append retired"
            )
            assert (
                native.mock_cleanup_pending() == 0
                and native.mock_cleanup_completed_waits() == 1
            )
            assert native.mock_released()
        if args.retry:
            assert native.mock_queue_idle_fallbacks() == fallback_before + 2
            assert native.mock_cleanup_append_fence_waits() == 0
        return {
            "rows": count,
            "seed_rows": len(seed),
            "slot": slot,
            "append_submissions": append_work,
            "cleanup_submissions": cleanup_work,
            "generation_before": generation,
            "generation_after": generation + 1,
            "last_uid": live,
            "mock": args.mock,
            "retry": args.retry,
            "immediate_cleanup": True,
        }
    finally:
        if not closed:
            if args.mock:
                native.mock_cleanup_block_full_waits(0)
            trainer.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime", "fixture", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--rows", type=int, choices=(33, 500), default=33)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    if args.retry and not args.mock:
        parser.error("--retry requires the CPU mock")
    args.out.mkdir(parents=True, exist_ok=False)
    print(json.dumps(run(args), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
