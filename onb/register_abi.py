"""Loader / verifier for the published ONB-Register-ABI specification bundles.

Mirrors :mod:`onb.canon`: the normative definition and golden vectors are distributed as a separate
release asset (``ONB-Register-ABI-v1.zip``) and/or a Hugging Face dataset, then loaded and verified
here. The repository code only *consumes* the standard; it does not embed a private copy.

Usage::

    from onb.register_abi import load_register_abi, verify_register_abi
    bundle = load_register_abi("1")            # GitHub release asset
    bundle = load_register_abi("./specs/register-abi-v1")   # local dir
    bundle = load_register_abi("jrvr16f84/ONB-Register-ABI-v1")  # HF dataset (optional)
    report = verify_register_abi(bundle)
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from safetensors.torch import load_file

REGISTER_ABI_VERSION = "1"
DEFAULT_REGISTER_ABI = REGISTER_ABI_VERSION
REGISTER_ABI_RELEASE_URLS: Dict[str, str] = {
    "1": "https://github.com/jrvrc/open-neural-bus/releases/download/register-abi-v1/ONB-Register-ABI-v1.zip",
}


@dataclass
class RegisterABIBundle:
    abi: str
    meta: Dict
    vectors: Dict[str, torch.Tensor]
    root: str


def is_supported_register_abi(value: object) -> bool:
    return str(value) in REGISTER_ABI_RELEASE_URLS or str(value) == REGISTER_ABI_VERSION


def _default_cache_root() -> str:
    base = os.environ.get("ONB_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "onb"))
    return os.path.join(base, "register_abi")


def _find_root(directory: str) -> str:
    if os.path.isfile(os.path.join(directory, "register_meta.json")):
        return directory
    for entry in sorted(os.listdir(directory)):
        sub = os.path.join(directory, entry)
        if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "register_meta.json")):
            return sub
    raise FileNotFoundError(f"Could not find register_meta.json inside '{directory}'.")


def _download_and_extract_zip(url: str, dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    tmp_zip = None
    try:
        fd, tmp_zip = tempfile.mkstemp(suffix=".zip")
        os.close(fd)
        urllib.request.urlretrieve(url, tmp_zip)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(dest_dir)
    finally:
        if tmp_zip and os.path.exists(tmp_zip):
            os.remove(tmp_zip)
    return _find_root(dest_dir)


def _resolve(abi_ref: str, cache_dir: Optional[str] = None) -> str:
    if os.path.isdir(abi_ref):
        return _find_root(abi_ref)

    cache_root = cache_dir or _default_cache_root()

    if os.path.isfile(abi_ref) and abi_ref.endswith(".zip"):
        stem = os.path.splitext(os.path.basename(abi_ref))[0]
        target = os.path.join(cache_root, stem)
        if not os.path.isdir(target):
            os.makedirs(target, exist_ok=True)
            with zipfile.ZipFile(abi_ref, "r") as zf:
                zf.extractall(target)
        return _find_root(target)

    if abi_ref in REGISTER_ABI_RELEASE_URLS:
        target = os.path.join(cache_root, abi_ref)
        if os.path.isdir(target):
            try:
                return _find_root(target)
            except FileNotFoundError:
                import shutil
                shutil.rmtree(target, ignore_errors=True)
        return _download_and_extract_zip(REGISTER_ABI_RELEASE_URLS[abi_ref], target)

    if "/" in abi_ref:
        try:
            from huggingface_hub import snapshot_download
            hf_dir = snapshot_download(repo_id=abi_ref, repo_type="dataset")
            return _find_root(hf_dir)
        except ImportError as exc:
            raise ImportError(
                f"Cannot download HuggingFace dataset '{abi_ref}' without `huggingface_hub` installed."
            ) from exc

    raise FileNotFoundError(
        f"Unknown register ABI '{abi_ref}'. Pass a local directory, .zip path, "
        f"HuggingFace dataset repo ID, or one of: {list(REGISTER_ABI_RELEASE_URLS.keys())}."
    )


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_register_abi(
    abi_ref: str = DEFAULT_REGISTER_ABI,
    cache_dir: Optional[str] = None,
    device: str | torch.device = "cpu",
    verify_checksum: bool = True,
) -> RegisterABIBundle:
    """Load a register ABI bundle from a local path, .zip, GitHub Release asset, or HF dataset."""
    root = _resolve(abi_ref, cache_dir=cache_dir)
    with open(os.path.join(root, "register_meta.json"), "r") as f:
        meta = json.load(f)

    vec_name = meta.get("golden_vectors", "golden_vectors.safetensors")
    vec_path = os.path.join(root, vec_name)
    expected = meta.get("golden_vectors_sha256")
    if verify_checksum and expected:
        actual = _sha256(vec_path)
        if actual != expected:
            raise ValueError(f"Register ABI golden-vector SHA-256 mismatch: {actual} != {expected}")

    vectors = load_file(vec_path, device=str(device))
    return RegisterABIBundle(abi=str(meta.get("register_abi", abi_ref)), meta=meta,
                             vectors=vectors, root=root)


def verify_register_abi(bundle: RegisterABIBundle) -> Dict[str, float]:
    """Structural + numerical conformance checks against the bundle's golden vectors."""
    v = {k: t.float() for k, t in bundle.vectors.items()}
    k_bus = int(bundle.meta.get("k_bus", v["R"].shape[-1]))
    report = {
        "k_bus": float(k_bus),
        "register_dim_ok": float(v["R"].shape[-1] == k_bus),
        "register_unit_norm_max_err": float((v["R"].norm(dim=-1) - 1.0).abs().max()),
    }
    return report