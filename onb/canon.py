"""Canonical multi-family anchor frame (ONB-Canon-v1) loader, verifier, and builder."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .anchors import ANCHOR_PROBES

DEFAULT_CANON_ID = "ONB-Canon-v1"
CANON_RELEASE_URLS: Dict[str, str] = {
    "ONB-Canon-v1": "https://github.com/jrvrc/open-neural-bus/releases/download/canon-v1/ONB-Canon-v1.zip",
}


def compute_probes_sha256(probes: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(probes).encode("utf-8")).hexdigest()


@dataclass
class CanonBundle:
    canon_id: str
    k_bus: int
    n_slots: int
    probes: List[str]
    probes_sha256: str
    anchors: Dict[int, torch.Tensor]
    meta: Dict


def _default_cache_root() -> str:
    base = os.environ.get("ONB_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "onb"))
    return os.path.join(base, "canon")


def _find_canon_root(directory: str) -> str:
    if os.path.isfile(os.path.join(directory, "anchors.safetensors")):
        return directory
    for entry in sorted(os.listdir(directory)):
        sub = os.path.join(directory, entry)
        if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "anchors.safetensors")):
            return sub
    raise FileNotFoundError(f"Could not find anchors.safetensors inside '{directory}'.")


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
    return _find_canon_root(dest_dir)


def _resolve_canon_dir(canon_ref: str, cache_dir: Optional[str] = None) -> str:
    if os.path.isdir(canon_ref):
        return _find_canon_root(canon_ref)

    cache_root = cache_dir or _default_cache_root()

    if os.path.isfile(canon_ref) and canon_ref.endswith(".zip"):
        stem = os.path.splitext(os.path.basename(canon_ref))[0]
        target = os.path.join(cache_root, stem)
        if not os.path.isdir(target):
            os.makedirs(target, exist_ok=True)
            with zipfile.ZipFile(canon_ref, "r") as zf:
                zf.extractall(target)
        return _find_canon_root(target)

    if canon_ref in CANON_RELEASE_URLS:
        target = os.path.join(cache_root, canon_ref)
        if os.path.isdir(target):
            try:
                return _find_canon_root(target)
            except FileNotFoundError:
                shutil.rmtree(target, ignore_errors=True)
        return _download_and_extract_zip(CANON_RELEASE_URLS[canon_ref], target)

    if "/" in canon_ref:
        try:
            from huggingface_hub import snapshot_download
            hf_dir = snapshot_download(repo_id=canon_ref, repo_type="dataset")
            return _find_canon_root(hf_dir)
        except ImportError as exc:
            raise ImportError(
                f"Cannot download HuggingFace dataset '{canon_ref}' without `huggingface_hub` installed."
            ) from exc

    raise FileNotFoundError(
        f"Unknown canonical frame '{canon_ref}'. Pass a local directory, .zip path, "
        f"HuggingFace dataset repo ID, or one of: {list(CANON_RELEASE_URLS.keys())}."
    )


def load_canon(
    canon_ref: str = DEFAULT_CANON_ID,
    cache_dir: Optional[str] = None,
    device: str | torch.device = "cpu",
    verify_checksum: bool = True,
) -> CanonBundle:
    """Loads a canonical anchor frame from a local path, .zip, GitHub Release, or HF dataset."""
    root = _resolve_canon_dir(canon_ref, cache_dir=cache_dir)

    with open(os.path.join(root, "canon_meta.json"), "r") as f:
        meta = json.load(f)
    with open(os.path.join(root, "probes.json"), "r") as f:
        probes = json.load(f)

    sha = compute_probes_sha256(probes)
    expected_sha = meta.get("probes_sha256")
    if verify_checksum and expected_sha and sha != expected_sha:
        raise ValueError(f"Canonical probes SHA-256 mismatch: {sha} != {expected_sha}")

    raw = load_file(os.path.join(root, "anchors.safetensors"), device=str(device))
    anchors = {int(k.split("_")[1]): v for k, v in raw.items()}

    return CanonBundle(
        canon_id=str(meta.get("canon_id", os.path.basename(root))),
        k_bus=int(meta["k_bus"]),
        n_slots=int(meta["n_slots"]),
        probes=probes,
        probes_sha256=sha,
        anchors=anchors,
        meta=meta,
    )


def save_canon(bundle: CanonBundle, directory: str) -> None:
    os.makedirs(directory, exist_ok=True)
    meta = dict(bundle.meta)
    meta.update({
        "canon_id": bundle.canon_id,
        "onb_spec": "0.1.0",
        "k_bus": bundle.k_bus,
        "n_slots": bundle.n_slots,
        "n_probes": len(bundle.probes),
        "probes_sha256": bundle.probes_sha256,
    })
    with open(os.path.join(directory, "canon_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(directory, "probes.json"), "w") as f:
        json.dump(bundle.probes, f, indent=2)
    save_file(
        {f"anchor_{s}": t.detach().float().cpu() for s, t in bundle.anchors.items()},
        os.path.join(directory, "anchors.safetensors"),
    )


def build_canonical_frame(
    model_ids: Sequence[str],
    device: str | torch.device = "cpu",
    canon_id: str = DEFAULT_CANON_ID,
    k_kernel: int = 48,
    k_bus: int = 256,
    n_slots: int = 6,
    anchor_train_split: float = 0.8,
    gpa_iters: int = 5,
    batch_size: int = 32,
    torch_dtype: Optional[torch.dtype] = None,
) -> CanonBundle:
    """Builds a consensus canonical anchor frame via Gram-Eigen init + Generalized Procrustes."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .subspaces import calibrate_host, procrustes_align

    if torch_dtype is None:
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        else:
            torch_dtype = torch.float32

    probes = list(ANCHOR_PROBES)
    n_probes = len(probes)
    n_train = int(n_probes * anchor_train_split)
    donor_anchors: Dict[str, Dict[int, torch.Tensor]] = {}

    for model_id in model_ids:
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True
        ).to(device)
        model.eval()

        prof = calibrate_host(
            model,
            tok,
            device=device,
            model_name=model_id,
            k_kernel=k_kernel,
            k_bus=k_bus,
            n_slots=n_slots,
            reference_anchors=None,
            anchor_train_split=anchor_train_split,
            batch_size=batch_size,
            probes=probes,
        )
        donor_anchors[model_id] = {
            s: t.detach().float().cpu() for s, t in prof.reference_anchors.items()
        }
        del model, tok, prof
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    canon_anchors: Dict[int, torch.Tensor] = {}
    donor_val_cos: Dict[str, Dict[int, float]] = {m: {} for m in model_ids}

    for slot_idx in range(n_slots):
        mats = [donor_anchors[m][slot_idx] for m in model_ids]
        g_avg = torch.zeros((n_probes, n_probes), dtype=torch.float32)
        for mat in mats:
            x = F.normalize(mat, dim=-1)
            g_avg += x @ x.T
        g_avg /= len(mats)

        evals, evecs = torch.linalg.eigh(g_avg)
        top_idx = torch.argsort(evals, descending=True)[:k_bus]
        top_vals = evals[top_idx].clamp_min(1e-8).sqrt()
        z = evecs[:, top_idx] * top_vals
        z = z / z.norm(dim=-1).mean().clamp_min(1e-6)

        for _ in range(gpa_iters):
            aligned = []
            for mat in mats:
                r = procrustes_align(mat[:n_train], z[:n_train])
                aligned.append(mat @ r)
            z = sum(aligned) / len(aligned)
            z = z / z.norm(dim=-1).mean().clamp_min(1e-6)

        canon_anchors[slot_idx] = z
        for m, mat in zip(model_ids, mats):
            r = procrustes_align(mat[:n_train], z[:n_train])
            pred_val = F.normalize(mat[n_train:] @ r, dim=-1)
            true_val = F.normalize(z[n_train:], dim=-1)
            donor_val_cos[m][slot_idx] = round(float((pred_val * true_val).sum(dim=-1).mean().item()), 4)

    return CanonBundle(
        canon_id=canon_id,
        k_bus=k_bus,
        n_slots=n_slots,
        probes=probes,
        probes_sha256=compute_probes_sha256(probes),
        anchors=canon_anchors,
        meta={
            "k_kernel": k_kernel,
            "anchor_train_split": anchor_train_split,
            "donor_models": list(model_ids),
            "donor_val_cos": donor_val_cos,
        },
    )
