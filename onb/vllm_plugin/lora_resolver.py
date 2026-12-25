"""Fail-closed signed-cartridge LoRA resolver for vLLM (``LoRAResolver``).

Resolves an ONB cartridge bundle (``cartridge.yaml`` signed with an Ed25519
manifest signature) into a vLLM ``LoRARequest`` pointing at its unmerged
``adapter_config.json`` / adapter weights.  Validation is fail-closed:

* unsigned manifests are rejected (unless an explicit development
  ``allow_unsigned=True`` is passed);
* tampered manifests (signature or payload SHA-256 mismatch) are always
  rejected;
* declared cartridge checksums and adapter-file checksums are verified;
* merged adapters are rejected (ONB keeps modulators unmerged);
* adapter layers must lie strictly above the cartridge's ``L_fork`` unless the
  cartridge is explicitly registered as legacy v1 prefill-safe
  (``legacy_v1_overlap=True`` constructor flag or manifest metadata
  ``legacy_v1_overlap`` / ``legacy_v1_prefill_safe`` plus
  ``prefill_disabled: true``).
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

from ..cartridge_yaml import CartridgeSpec, validate_cartridge_yaml
from ..fork import (
    FORK_SCHEMA,
    ForkContractError,
    ForkDescriptor,
    build_fork_descriptor,
    sensor_taps_from_feature,
)
from ..permissions import (
    ManifestSignatureError,
    require_valid_manifest,
    verify_manifest_signature,
)


class LoRAResolutionError(ValueError):
    """Raised when an ONB cartridge cannot be safely resolved as a LoRA."""


def _load_vllm_lora_resolver_base() -> type:
    if importlib.util.find_spec("vllm") is None:
        return object
    try:
        from vllm.lora.resolver import LoRAResolver  # type: ignore

        return LoRAResolver
    except Exception:
        return object


_VLLM_LoRAResolverBase = _load_vllm_lora_resolver_base()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _stable_lora_id(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    value = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
    return value or 1


@dataclass
class ResolvedLoRA:
    """CPU-safe resolved ONB LoRA request shim (also cached for live vLLM)."""

    lora_name: str
    lora_int_id: int
    lora_path: str
    base_model_name: Optional[str] = None
    adapter_name: str = ""
    bundle_id: Optional[str] = None
    layer_indices: Tuple[int, ...] = ()
    fork: Optional[ForkDescriptor] = None
    rank: Optional[int] = None
    alpha: Optional[float] = None
    target_modules: Tuple[str, ...] = ()
    merged: bool = False
    prefill_disabled: bool = True
    legacy_v1_overlap: bool = False
    verification: dict[str, Any] = field(default_factory=dict)
    checksums_verified: bool = True
    manifest_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lora_name": self.lora_name,
            "lora_int_id": int(self.lora_int_id),
            "lora_path": self.lora_path,
            "base_model_name": self.base_model_name,
            "adapter_name": self.adapter_name,
            "bundle_id": self.bundle_id,
            "layer_indices": [int(v) for v in self.layer_indices],
            "fork": self.fork.to_dict() if self.fork is not None else None,
            "rank": self.rank,
            "alpha": self.alpha,
            "target_modules": list(self.target_modules),
            "merged": bool(self.merged),
            "prefill_disabled": bool(self.prefill_disabled),
            "legacy_v1_overlap": bool(self.legacy_v1_overlap),
            "verification": dict(self.verification),
            "checksums_verified": bool(self.checksums_verified),
            "manifest_path": self.manifest_path,
        }


class ONBLoRAResolver(_VLLM_LoRAResolverBase):
    """Resolve signed Ed25519 ONB cartridges as unmerged vLLM LoRA adapters."""

    resolver_name = "onb_lora_resolver"

    def __init__(
        self,
        *,
        registry_root: Optional[str | Path] = None,
        trusted_public_keys: Optional[Iterable[str]] = None,
        revoked_public_keys: Optional[Iterable[str]] = None,
        allow_unsigned: bool = False,
        legacy_v1_overlap: bool = False,
        verify_all_checksums: bool = True,
        allow_no_lora: bool = False,
    ) -> None:
        self.registry_root = Path(registry_root).expanduser() if registry_root else None
        self.trusted_public_keys = tuple(trusted_public_keys or ()) or None
        self.revoked_public_keys = tuple(revoked_public_keys or ()) or None
        self.allow_unsigned = bool(allow_unsigned)
        self.legacy_v1_overlap = bool(legacy_v1_overlap)
        self.verify_all_checksums = bool(verify_all_checksums)
        self.allow_no_lora = bool(allow_no_lora)
        self.resolved: Dict[str, ResolvedLoRA] = {}
        self.last_resolved: Optional[ResolvedLoRA] = None

    # -- path/location helpers ---------------------------------------------
    def _locate_manifest(self, lora_name: str) -> Optional[Path]:
        raw = str(lora_name).strip()
        explicit = False
        if raw.startswith("onb:"):
            raw = raw[4:]
            explicit = True
        candidates: list[Path] = []
        if raw:
            p = Path(raw).expanduser()
            candidates.append(p if p.suffix in (".yaml", ".yml") else p / "cartridge.yaml")
            if p.is_dir():
                # Allow resolving an adapter subdirectory inside an ONB bundle.
                current = p.resolve()
                for _ in range(4):
                    candidates.append(current / "cartridge.yaml")
                    if current.parent == current:
                        break
                    current = current.parent
            if self.registry_root is not None:
                candidates.append(self.registry_root / raw / "cartridge.yaml")
                candidates.append(self.registry_root / raw)
        seen: set[Path] = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.is_file():
                return candidate
        if explicit:
            raise LoRAResolutionError(
                f"ONB cartridge manifest not found for {lora_name!r}"
            )
        return None

    def _verify_checksums(self, root: Path, spec: CartridgeSpec) -> None:
        if not self.verify_all_checksums:
            return
        for rel, expected in spec.checksums.items():
            path = (root / rel).resolve()
            try:
                path.relative_to(root.resolve())
            except Exception as exc:
                raise LoRAResolutionError(
                    f"cartridge checksum path escapes bundle root: {rel!r}"
                ) from exc
            if not path.is_file():
                raise LoRAResolutionError(
                    f"cartridge required file missing: {rel!r}"
                )
            actual = _sha256_file(path)
            if actual.lower() != str(expected).lower():
                raise LoRAResolutionError(
                    f"cartridge checksum mismatch for {rel!r}: "
                    f"expected {expected}, got {actual}"
                )

    @staticmethod
    def _collect_lora_metadata(root: Path, spec: CartridgeSpec) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        # Writer manifests often carry unmerged_lora metadata.
        for writer in spec.writers:
            wpath = root / writer.path / "manifest.json"
            if not wpath.is_file():
                continue
            try:
                data = json.loads(wpath.read_text(encoding="utf-8"))
            except Exception:
                continue
            for key in ("unmerged_lora", "lora", "adapter"):
                if isinstance(data.get(key), Mapping):
                    meta.update(dict(data[key]))
        bundle_manifest = root / "bundle_manifest.json"
        if bundle_manifest.is_file():
            try:
                bundle = json.loads(bundle_manifest.read_text(encoding="utf-8"))
            except Exception:
                bundle = {}
            for source in (
                bundle.get("unmerged_lora"),
                (bundle.get("execution_backend") or {}).get("unmerged_lora")
                if isinstance(bundle.get("execution_backend"), Mapping)
                else None,
                bundle.get("lora"),
            ):
                if isinstance(source, Mapping):
                    meta.update(dict(source))
        return meta

    @staticmethod
    def _find_adapter_dir(root: Path, meta: Mapping[str, Any]) -> Optional[Path]:
        rel = meta.get("path") or meta.get("adapter_path") or meta.get("adapter_dir")
        candidates: list[Path] = []
        if isinstance(rel, str) and rel:
            candidates.append(root / rel)
        adapters_root = root / "adapters"
        if adapters_root.is_dir():
            for child in sorted(adapters_root.iterdir()):
                if child.is_dir():
                    candidates.append(child)
        if root.is_dir():
            candidates.append(root)
        for candidate in candidates:
            if (candidate / "adapter_config.json").is_file():
                return candidate.resolve()
        return None

    @staticmethod
    def _extract_sensor_taps(root: Path, spec: CartridgeSpec) -> Tuple[int, ...]:
        taps: list[int] = []
        bundle_manifest = root / "bundle_manifest.json"
        if bundle_manifest.is_file():
            try:
                bundle = json.loads(bundle_manifest.read_text(encoding="utf-8"))
            except Exception:
                bundle = {}
            sensors = bundle.get("sensors") if isinstance(bundle, Mapping) else None
            if isinstance(sensors, Mapping):
                for entry in sensors.values():
                    if not isinstance(entry, Mapping):
                        continue
                    feature = entry.get("feature")
                    if isinstance(feature, str) and (
                        feature.startswith("hidden_L") or feature.startswith("bus_L")
                    ):
                        taps.extend(sensor_taps_from_feature(feature))
                    layers = entry.get("read_layers") or entry.get("layers")
                    if isinstance(layers, (list, tuple)):
                        taps.extend(int(v) for v in layers)
                    elif entry.get("read_layer") is not None:
                        taps.append(int(entry["read_layer"]))
        if not taps:
            # Cartridge host read_layer is the single-layer fallback tap.
            taps.append(int(spec.host.get("read_layer", 16)))
        return tuple(sorted(set(int(t) for t in taps)))

    @staticmethod
    def _verify_adapter_files(adapter_dir: Path, meta: Mapping[str, Any]) -> None:
        files = meta.get("files")
        if isinstance(files, Mapping) and files:
            for name, expected in files.items():
                path = adapter_dir / str(name)
                if not path.is_file():
                    raise LoRAResolutionError(
                        f"adapter file missing: {path}"
                    )
                actual = _sha256_file(path)
                if actual.lower() != str(expected).lower():
                    raise LoRAResolutionError(
                        f"adapter checksum mismatch for {name!r}"
                    )
        else:
            weights = adapter_dir / "adapter_model.safetensors"
            bin_weights = adapter_dir / "adapter_model.bin"
            if not weights.is_file() and not bin_weights.is_file():
                raise LoRAResolutionError(
                    f"no adapter weights found in {adapter_dir}"
                )

    def _build_fork_and_validate(
        self,
        *,
        spec: CartridgeSpec,
        root: Path,
        layer_indices: Sequence[int],
        meta: Mapping[str, Any],
    ) -> Tuple[ForkDescriptor, bool, bool]:
        num_layers = int(spec.host["num_layers"])
        taps = self._extract_sensor_taps(root, spec)
        legacy_requested = bool(
            self.legacy_v1_overlap
            or meta.get("legacy_v1_overlap")
            or meta.get("legacy_v1_prefill_safe")
        )
        prefill_disabled = meta.get("prefill_disabled", True)
        if prefill_disabled is None:
            prefill_disabled = True
        if not bool(prefill_disabled):
            raise LoRAResolutionError(
                "ONB LoRA cartridges require prefill_disabled=true so frozen "
                "prefix semantics are preserved"
            )
        if meta.get("merged"):
            raise LoRAResolutionError(
                "ONB LoRA cartridges must be unmerged (merged=true rejected)"
            )
        layers = tuple(sorted({int(v) for v in layer_indices}))
        if not layers:
            raise LoRAResolutionError("adapter declares no layer_indices")
        if any(v < 0 or v >= num_layers for v in layers):
            raise ForkContractError(
                f"adapter layers {layers} outside host layers 0..{num_layers - 1}"
            )
        try:
            fork = build_fork_descriptor(
                num_layers=num_layers,
                sensor_taps=taps,
                adapter_start_layer=min(layers),
                legacy_v1_overlap=legacy_requested,
            )
        except ForkContractError as exc:
            raise ForkContractError(str(exc)) from exc
        if fork.legacy_v1_overlap:
            fork.validate_modulator_layers(
                layers,
                prefill_lora_off_complete=True,  # prefill_disabled verified above
                completed_sensor_taps=fork.sensor_taps,
            )
        else:
            fork.validate_modulator_layers(layers)
        return fork, bool(legacy_requested), bool(prefill_disabled)

    def resolve_lora_sync(
        self,
        base_model_name: str,
        lora_name: str,
    ) -> Optional[Any]:
        manifest_path = self._locate_manifest(lora_name)
        if manifest_path is None:
            return None
        root = manifest_path.parent
        try:
            raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise LoRAResolutionError(
                f"failed to parse cartridge manifest {manifest_path}: {exc}"
            ) from exc
        if not isinstance(raw, Mapping):
            raise LoRAResolutionError("cartridge manifest must be a YAML mapping")
        verification = verify_manifest_signature(
            raw,
            trusted_public_keys=self.trusted_public_keys,
            revoked_public_keys=self.revoked_public_keys,
        )
        if not verification.get("valid"):
            if not verification.get("signed") and self.allow_unsigned:
                pass
            else:
                # Raises ManifestSignatureError with a precise reason.
                require_valid_manifest(
                    raw,
                    allow_unsigned=self.allow_unsigned,
                    trusted_public_keys=self.trusted_public_keys,
                    revoked_public_keys=self.revoked_public_keys,
                )
        try:
            spec = validate_cartridge_yaml(raw)
        except Exception as exc:
            raise LoRAResolutionError(
                f"invalid ONB cartridge manifest: {exc}"
            ) from exc
        self._verify_checksums(root, spec)
        meta = self._collect_lora_metadata(root, spec)
        adapter_dir = self._find_adapter_dir(root, meta)
        if adapter_dir is None:
            if self.allow_no_lora:
                return None
            raise LoRAResolutionError(
                f"ONB cartridge {manifest_path} has no LoRA adapter directory"
            )
        config_path = adapter_dir / "adapter_config.json"
        try:
            adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise LoRAResolutionError(
                f"invalid adapter_config.json: {exc}"
            ) from exc
        if not isinstance(adapter_config, Mapping):
            raise LoRAResolutionError("adapter_config.json must be a JSON object")
        self._verify_adapter_files(adapter_dir, meta)
        config_layers = adapter_config.get("layers_to_transform")
        meta_layers = meta.get("layer_indices")
        layers_source = meta_layers if meta_layers is not None else config_layers
        if not isinstance(layers_source, (list, tuple)) or not layers_source:
            raise LoRAResolutionError(
                "adapter must declare layers_to_transform/layer_indices"
            )
        layer_indices = tuple(int(v) for v in layers_source)
        if isinstance(meta_layers, (list, tuple)) and isinstance(config_layers, (list, tuple)):
            if tuple(int(v) for v in meta_layers) != tuple(int(v) for v in config_layers):
                raise LoRAResolutionError(
                    "manifest layer_indices disagree with adapter_config.json "
                    "layers_to_transform"
                )
        adapter_base = adapter_config.get("base_model_name_or_path")
        declared_base = spec.host.get("model")
        if base_model_name and adapter_base and str(base_model_name) != str(adapter_base):
            raise LoRAResolutionError(
                f"base model mismatch: requested {base_model_name!r}, "
                f"adapter targets {adapter_base!r}"
            )
        if adapter_base and declared_base and str(adapter_base) != str(declared_base):
            raise LoRAResolutionError(
                f"adapter base model {adapter_base!r} != cartridge host "
                f"{declared_base!r}"
            )
        fork, legacy, prefill_disabled = self._build_fork_and_validate(
            spec=spec,
            root=root,
            layer_indices=layer_indices,
            meta=meta,
        )
        adapter_name = str(
            meta.get("adapter_name")
            or adapter_config.get("adapter_name")
            or adapter_dir.name
        )
        bundle_id = str(spec.bundle_id)
        lora_id = _stable_lora_id(f"{bundle_id}:{adapter_name}:{lora_name}")
        resolved = ResolvedLoRA(
            lora_name=str(lora_name),
            lora_int_id=lora_id,
            lora_path=str(adapter_dir),
            base_model_name=str(base_model_name) if base_model_name else declared_base,
            adapter_name=adapter_name,
            bundle_id=bundle_id,
            layer_indices=layer_indices,
            fork=fork,
            rank=int(meta["rank"]) if meta.get("rank") is not None else adapter_config.get("r"),
            alpha=float(meta["alpha"]) if meta.get("alpha") is not None else adapter_config.get("lora_alpha"),
            target_modules=tuple(
                str(v)
                for v in (
                    meta.get("target_modules")
                    or adapter_config.get("target_modules")
                    or ()
                )
            ),
            merged=bool(meta.get("merged", False)),
            prefill_disabled=prefill_disabled,
            legacy_v1_overlap=legacy,
            verification=dict(verification),
            checksums_verified=True,
            manifest_path=str(manifest_path),
        )
        self.resolved[str(lora_name)] = resolved
        self.last_resolved = resolved
        return self._to_lora_request(resolved)

    @staticmethod
    def _to_lora_request(resolved: ResolvedLoRA) -> Any:
        """Return a live vLLM ``LoRARequest`` when available, else shim."""
        try:
            from vllm.lora.request import LoRARequest  # type: ignore

            try:
                return LoRARequest(
                    lora_name=resolved.lora_name,
                    lora_int_id=resolved.lora_int_id,
                    lora_path=resolved.lora_path,
                    base_model_name=resolved.base_model_name,
                )
            except TypeError:
                return LoRARequest(
                    lora_name=resolved.lora_name,
                    lora_int_id=resolved.lora_int_id,
                    lora_path=resolved.lora_path,
                )
        except Exception:
            return resolved

    async def resolve_lora(
        self,
        base_model_name: str,
        lora_name: str,
    ) -> Optional[Any]:
        return await asyncio.to_thread(
            self.resolve_lora_sync, base_model_name, lora_name
        )

    def describe(self) -> dict[str, Any]:
        return {
            "resolver": self.resolver_name,
            "allow_unsigned": bool(self.allow_unsigned),
            "legacy_v1_overlap": bool(self.legacy_v1_overlap),
            "verify_all_checksums": bool(self.verify_all_checksums),
            "trusted_public_keys": list(self.trusted_public_keys or ()),
            "revoked_public_keys": list(self.revoked_public_keys or ()),
            "resolved": {
                key: value.to_dict() for key, value in self.resolved.items()
            },
            "fork_schema": FORK_SCHEMA,
        }


__all__ = [
    "LoRAResolutionError",
    "ResolvedLoRA",
    "ONBLoRAResolver",
]
