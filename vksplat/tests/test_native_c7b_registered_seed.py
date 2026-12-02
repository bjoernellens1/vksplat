"""Verify exact header emission and that tampered registered inputs cannot generate it."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def main(checkpoint: Path, receipt: Path) -> None:
    generator = Path(__file__).with_name("generate_native_c7b_registered_seed.py")

    def generate(source: Path, manifest: Path, output: Path) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(generator), str(source), str(manifest), str(output)],
            text=True,
            capture_output=True,
        )

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        header = root / "registered.inc"
        result = generate(checkpoint, receipt, header)
        assert result.returncode == 0, result.stderr
        original = header.read_text()
        with np.load(checkpoint, allow_pickle=False) as arrays:
            for name, field in (
                ("kRegisteredXyz", "xyz_ws"),
                ("kRegisteredSh", "sh_coeffs"),
                ("kRegisteredRotations", "rotations"),
                ("kRegisteredScalesOpacity", "scales_opacs"),
            ):
                body = original.split(name + " = {\n", 1)[1].split("};", 1)[0]
                floats = [float.fromhex(value.strip().removesuffix("f")) for value in body.split(",") if value.strip()]
                assert np.asarray(floats, dtype="<f4").tobytes() == arrays[field].tobytes()

        rejected = root / "rejected.inc"
        bad_receipt = root / "bad.json"
        bad_receipt.write_bytes(receipt.read_bytes() + b"\n")
        result = generate(checkpoint, bad_receipt, rejected)
        assert result.returncode != 0 and "receipt SHA-256 mismatch" in result.stderr
        assert not rejected.exists()

        bad_checkpoint = root / "bad.npz"
        bad_checkpoint.write_bytes(checkpoint.read_bytes() + b"\x00")
        result = generate(bad_checkpoint, receipt, rejected)
        assert result.returncode != 0 and "checkpoint SHA-256 mismatch" in result.stderr
        assert not rejected.exists()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
