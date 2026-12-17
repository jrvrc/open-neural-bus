"""Download and validate the published ONB CAD copilot bundle from Hugging Face."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional

DEFAULT_HF_REPO = "jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct"
DEFAULT_REPO_TYPE = "model"

REQUIRED_FILES = (
    "host_profile.pt",
    "sensors/cad_intent.pt",
    "sensors/cad_safety.pt",
    "writers/cad_security/manifest.json",
    "writers/cad_security/keys.safetensors",
    "writers/cad_security/weights.safetensors",
    "writers/cad_verify/manifest.json",
    "writers/cad_verify/keys.safetensors",
    "writers/cad_verify/weights.safetensors",
    "writers/cad_executive/manifest.json",
    "writers/cad_executive/keys.safetensors",
    "writers/cad_executive/weights.safetensors",
    "cad/schema.sql",
    "cad/cad.db",
    "eval/report.json",
)


class HfBundleError(RuntimeError):
    """Raised when the published bundle is unavailable or incomplete."""


def _snapshot_download(**kwargs: Any) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - exercised without the cad extra
        raise HfBundleError(
            "huggingface_hub is required to download the CAD bundle; install with "
            "`pip install -e '.[cad]'`"
        ) from exc
    return snapshot_download(**kwargs)


def validate_hf_bundle(root: str | Path) -> dict[str, Path]:
    """Return key bundle paths after checking every required relative artifact."""
    root = Path(root)
    paths = {name: root / name for name in REQUIRED_FILES}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise HfBundleError(
            f"incomplete ONB CAD bundle at {root}: missing {', '.join(missing)}"
        )
    return {
        "root": root,
        "profile": paths["host_profile.pt"],
        "sensor_dir": root / "sensors",
        "writer_dir": root / "writers",
        "catalog_dir": root / "cad",
        "report": paths["eval/report.json"],
    }


def download_hf_bundle(
    repo_id: str = DEFAULT_HF_REPO,
    *,
    repo_type: str = DEFAULT_REPO_TYPE,
    revision: Optional[str] = None,
    local_dir: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = None,
    token: Optional[str] = None,
    downloader: Optional[Callable[..., str | Path]] = None,
) -> Path:
    """Download the published CAD bundle and verify its complete layout.

    ``downloader`` is injectable so offline tests can mock Hugging Face without
    importing ``huggingface_hub`` or making a network request.
    """
    kwargs: dict[str, Any] = {"repo_id": repo_id, "repo_type": repo_type}
    if revision:
        kwargs["revision"] = revision
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    if token:
        kwargs["token"] = token
    downloaded = Path((downloader or _snapshot_download)(**kwargs))
    validate_hf_bundle(downloaded)
    return downloaded


def bundle_summary(root: str | Path) -> Mapping[str, object]:
    """Lightweight relative-path summary suitable for logs and smoke tests."""
    paths = validate_hf_bundle(root)
    return {
        "root": str(paths["root"]),
        "profile": paths["profile"].relative_to(paths["root"]).as_posix(),
        "sensor_dir": paths["sensor_dir"].relative_to(paths["root"]).as_posix(),
        "writer_dir": paths["writer_dir"].relative_to(paths["root"]).as_posix(),
        "catalog_dir": paths["catalog_dir"].relative_to(paths["root"]).as_posix(),
        "report": paths["report"].relative_to(paths["root"]).as_posix(),
    }
