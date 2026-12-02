"""Generate a private C7b fixture header from the pinned pre-edit checkpoint."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np


RECEIPT_SHA256 = "8b518a2a24ab00d5ace8c9d8a84eafb65a382f24f86d38422038de1675916b20"
GEOMETRY = {
    "xyz_ws": ("kRegisteredXyz", (56, 3)),
    "sh_coeffs": ("kRegisteredSh", (56, 16, 3)),
    "rotations": ("kRegisteredRotations", (56, 4)),
    "scales_opacs": ("kRegisteredScalesOpacity", (56, 4)),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked_geometry(checkpoint: Path, receipt: Path) -> dict[str, np.ndarray]:
    manifest = receipt.read_bytes()
    if sha256(manifest) != RECEIPT_SHA256:
        raise ValueError("registered C7b receipt SHA-256 mismatch")
    meta = json.loads(manifest)
    if (meta["schema"], meta["generation"], meta["uid_count"], meta["target_uid"],
            meta["verified_uids"], meta["measured_uid"]) != (
            "sceneweave.phase33.c7b_typed_control.v1", 6, 56, 43, [45, 46, 54, 55], 56):
        raise ValueError("registered C7b role or generation mismatch")
    capture = checkpoint.read_bytes()
    if sha256(capture) != meta["raw_before_npz"]["sha256"]:
        raise ValueError("registered C7b checkpoint SHA-256 mismatch")

    fields = meta["actual_before_fields"]
    with np.load(io.BytesIO(capture), allow_pickle=False) as bundle:
        if set(bundle.files) != fields.keys():
            raise ValueError("registered C7b checkpoint field mismatch")
        for field, info in fields.items():
            value = bundle[field]
            if (value.shape != tuple(info["shape"]) or value.dtype.str != info["format"]
                    or sha256(value.tobytes()) != info["sha256"]):
                raise ValueError(f"registered C7b checkpoint field mismatch: {field}")
        if (not np.array_equal(bundle["splat_uids"], np.arange(1, 57, dtype="<u8"))
                or not np.array_equal(bundle["device_group_ids"], [-1] * 16 + [1008] * 39 + [3])
                or bundle["device_group_state"][1008] != 1
                or bundle["scales_opacs"].view("<u4")[42, 3] != 0x3F333333):
            raise ValueError("registered C7b UID, group, or opacity preimage mismatch")
        geometry = {field: bundle[field] for field in GEOMETRY}
    for field, (_, shape) in GEOMETRY.items():
        value = geometry[field]
        if value.shape != shape or value.dtype.str != "<f4" or not np.isfinite(value).all():
            raise ValueError(f"invalid registered C7b geometry: {field}")
    return geometry


def generate(checkpoint: Path, receipt: Path, header: Path) -> None:
    geometry = checked_geometry(checkpoint, receipt)
    lines = ["// Generated from the pinned C7b pre-edit checkpoint. Do not edit."]
    for field, (name, _) in GEOMETRY.items():
        selected = geometry[field].reshape(-1)
        lines.append(f"constexpr std::array<float, {len(selected)}> {name} = {{")
        literals = [float(value).hex() + "f" for value in selected]
        lines.extend("    " + ", ".join(literals[i:i + 4]) + "," for i in range(0, len(literals), 4))
        lines.append("};")
    result = "\n".join(lines) + "\n"
    if not header.exists() or header.read_text(encoding="utf-8") != result:
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("header", type=Path)
    args = parser.parse_args()
    try:
        generate(args.checkpoint, args.receipt, args.header)
    except (OSError, ValueError) as error:
        parser.error(str(error))
