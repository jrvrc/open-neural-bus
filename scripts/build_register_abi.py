"""Generate the ONB-Register-ABI-v1 bundle (golden vectors, meta, checksums, zip).

Static files (REGISTER_ABI.md, register_abi.schema.json, reference_register_abi.py, LICENSE) are
authored in-tree; this script deterministically regenerates the derived artifacts and packages the
release asset to be uploaded separately (mirroring ``canon-v1``).

Usage:
    python scripts/build_register_abi.py
Outputs:
    specs/register-abi-v1/{golden_vectors.safetensors,golden_vectors.json,register_meta.json,CHECKSUMS.sha256}
    dist/ONB-Register-ABI-v1.zip
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import zipfile

import torch
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC_DIR = os.path.join(ROOT, "specs", "register-abi-v1")
DIST_DIR = os.path.join(ROOT, "dist")
ABI_NAME = "ONB-Register-ABI-v1"
ABI_VERSION = "1"
K_BUS = 256
RANK = 64
N = 4
SEED = 20261210


def _load_reference():
    path = os.path.join(SPEC_DIR, "reference_register_abi.py")
    spec = importlib.util.spec_from_file_location("onb_register_abi_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    os.makedirs(SPEC_DIR, exist_ok=True)
    os.makedirs(DIST_DIR, exist_ok=True)
    shutil.copyfile(os.path.join(ROOT, "LICENSE"), os.path.join(SPEC_DIR, "LICENSE"))

    ref = _load_reference()
    g = torch.Generator().manual_seed(SEED)
    v = {
        "h_bus": torch.randn(N, K_BUS, generator=g),
        "w_write": torch.randn(K_BUS, K_BUS, generator=g),
        "w_down": torch.randn(RANK, K_BUS, generator=g),
        "w_reg_down": torch.randn(RANK, K_BUS, generator=g),
        "w_up": torch.randn(K_BUS, RANK, generator=g),
    }
    v["R"] = ref.write_register(v["h_bus"], v["w_write"])
    v["delta_add"] = ref.read_delta_additive(
        v["h_bus"], v["w_down"], v["w_reg_down"], v["w_up"], v["R"]
    )
    v["delta_only"] = ref.read_delta_register_only(v["h_bus"], v["w_reg_down"], v["w_up"], v["R"])

    vec_path = os.path.join(SPEC_DIR, "golden_vectors.safetensors")
    save_file({k: t.contiguous() for k, t in v.items()}, vec_path)
    vec_sha = _sha256(vec_path)

    golden = {
        "abi": ABI_NAME,
        "register_abi": ABI_VERSION,
        "seed": SEED,
        "k_bus": K_BUS,
        "rank": RANK,
        "n": N,
        "dtype": "float32",
        "tensors": {k: list(t.shape) for k, t in v.items()},
        "descriptions": {
            "h_bus": "canonical S_bus hidden vectors at the slot",
            "w_write": "writer head weight",
            "w_down": "reader down-projection weight",
            "w_reg_down": "reader register-projection weight",
            "w_up": "reader up-projection weight",
            "R": "expected normalize(W_write @ h_bus^T)",
            "delta_add": "expected additive reader delta",
            "delta_only": "expected register-only reader delta",
        },
        "golden_vectors_sha256": vec_sha,
    }
    with open(os.path.join(SPEC_DIR, "golden_vectors.json"), "w") as f:
        json.dump(golden, f, indent=2)

    meta = {
        "register_abi": ABI_VERSION,
        "abi_name": ABI_NAME,
        "onb_spec": "0.1.0",
        "k_bus": K_BUS,
        "rank": RANK,
        "canon_id_required": "ONB-Canon-v1",
        "write_slot_convention": "cascade_slot - 1",
        "read_slots": "slot >= cascade_slot",
        "intermediate": "single_token",
        "writer": "register_head: R = normalize(W_write @ h_bus[write_slot])",
        "reader_default": "additive: delta_bus = W_up @ SiLU(W_down @ h_bus + W_reg_down @ R)",
        "reader_register_only": "delta_bus = W_up @ SiLU(W_reg_down @ R)",
        "manifest_fields": [
            "register_abi", "register_writer", "register_reader",
            "register_only", "expects_register",
        ],
        "golden_vectors": "golden_vectors.safetensors",
        "golden_vectors_sha256": vec_sha,
        "license": "Apache-2.0",
        "homepage": "https://github.com/jrvrc/open-neural-bus/releases/tag/register-abi-v1",
        "huggingface_dataset": None,
    }
    with open(os.path.join(SPEC_DIR, "register_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    files = sorted(
        f for f in os.listdir(SPEC_DIR)
        if os.path.isfile(os.path.join(SPEC_DIR, f)) and f != "CHECKSUMS.sha256"
    )
    lines = [f"{_sha256(os.path.join(SPEC_DIR, f))}  {f}" for f in files]
    with open(os.path.join(SPEC_DIR, "CHECKSUMS.sha256"), "w") as f:
        f.write("\n".join(lines) + "\n")

    zip_path = os.path.join(DIST_DIR, f"{ABI_NAME}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files + ["CHECKSUMS.sha256"]:
            zf.write(os.path.join(SPEC_DIR, f), arcname=f"{ABI_NAME}/{f}")

    checks = ref.conformance_check(v)
    print(f"wrote {vec_path} (sha256={vec_sha})")
    print(f"wrote {zip_path}")
    for k, val in checks.items():
        print(f"  conformance {k} = {val:.3e}")


if __name__ == "__main__":
    main()