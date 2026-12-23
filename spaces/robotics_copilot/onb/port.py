"""One-command cross-family ONB porting (``onb port``, v0.9.0).

Ports a cartridge manifest to a new host model family by re-fitting only the
tiny semantic prefill probes (linear last-user-token classifiers) at candidate
read layers (~45-75% model depth).  No LLM backpropagation is required, the
original Constrained JSON schema / symbolic controller metadata are preserved
verbatim, and ``onb.forge``-style hard gates (``cal_max > 0``, zero leakage,
beat Regex-Only Control) are enforced before writing the ported manifest.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
import yaml

from .cartridge_yaml import CartridgeSpec, load_cartridge_yaml, validate_cartridge_yaml
from .permissions import sign_manifest_dict
from .semantic_audit import AuditItem, RegexOnlyControl, audit_predictions, SensorPrediction


class PortError(RuntimeError):
    """Raised when a cartridge cannot be ported or fails hard gates."""


@dataclass
class PortHost:
    model: Any
    tokenizer: Any
    num_layers: int
    hidden_size: int
    model_name: str
    family: str = ""
    device: str = "cpu"


def _norm(text: Any) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def _text_hash(text: Any) -> str:
    return hashlib.sha256(_norm(text).encode("utf-8")).hexdigest()


def candidate_layers(num_layers: int, *, low_frac: float = 0.45, high_frac: float = 0.75) -> list[int]:
    if num_layers <= 1:
        return [0]
    lo = max(0, int(round(low_frac * (num_layers - 1))))
    hi = min(num_layers - 1, int(round(high_frac * (num_layers - 1))))
    if hi < lo:
        hi = lo
    return list(range(lo, hi + 1))


def _sensor_prompt_splits(sensor_name: str, fixtures_dir: Optional[str | Path] = None) -> dict[str, Any]:
    """Load disjoint fit/cal/eval prompt splits for a sensor.

    ``fixtures_dir`` may contain ``port_data.json`` mapping sensor names to
    ``{fit_pos, fit_neg, cal_pool, val_pos, val_neg, neutrals, audit_items,
    train_triggers}``.  Otherwise the deterministic, already-disjoint rollout
    splits are used for the ten official sensors (all CPU, zero network).
    """
    if fixtures_dir:
        cand = Path(fixtures_dir)
        if cand.is_dir():
            cand = cand / "port_data.json"
        if cand.is_file():
            payload = json.loads(cand.read_text(encoding="utf-8"))
            sensors = payload.get("sensors", payload)
            if sensor_name in sensors:
                return dict(sensors[sensor_name])
            if "sensors" not in payload and all(k in payload for k in ("fit_pos", "fit_neg")):
                return dict(payload)
    try:
        from examples.semantic_rollout import data as rollout_data

        spec = _rollout_spec()
        if sensor_name in spec.get("sensors", {}):
            row = spec["sensors"][sensor_name]
            audit = list(row.get("audit_items", []))
            return {
                "fit_pos": list(row.get("gate_fit_pos") or row.get("fit_pos") or []),
                "fit_neg": list(row.get("fit_neg") or []),
                "cal_pool": list(row.get("cal_pool") or []),
                "val_pos": list(row.get("val_pos") or []),
                "val_neg": list(row.get("val_neg") or []),
                "neutrals": list(row.get("neutral_eval") or []),
                "audit_items": audit,
                "train_triggers": list(row.get("train_triggers") or []),
                "active_labels": list(row.get("active_labels") or []),
                "closed_label": str(row.get("closed_label") or "NONE"),
            }
    except Exception:
        pass
    raise PortError(
        f"no labelled port data for sensor {sensor_name!r}; pass --fixtures-dir "
        "containing port_data.json with disjoint fit/cal/eval splits"
    )


_ROLLOUT_SPEC_CACHE: Optional[dict[str, Any]] = None


def _rollout_spec() -> dict[str, Any]:
    global _ROLLOUT_SPEC_CACHE
    if _ROLLOUT_SPEC_CACHE is None:
        from examples.semantic_rollout import data as rollout_data

        _ROLLOUT_SPEC_CACHE = rollout_data.build_all(write_audits=False)
    return _ROLLOUT_SPEC_CACHE


def check_zero_leakage(splits: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """Assert normalized-text and SHA-256 disjointness across fit/cal/eval."""
    groups: dict[str, set[str]] = {}
    hashes: dict[str, set[str]] = {}
    for name in ("fit_pos", "fit_neg", "cal_pool", "val_pos", "val_neg", "neutrals"):
        texts = {_norm(t) for t in splits.get(name, []) if _norm(t)}
        groups[name] = texts
        hashes[name] = {_text_hash(t) for t in texts}
    eval_groups = ("val_pos", "val_neg", "neutrals")
    fit_groups = ("fit_pos", "fit_neg", "cal_pool")
    overlaps: list[dict[str, Any]] = []
    for a in fit_groups:
        for b in eval_groups:
            common_t = groups[a] & groups[b]
            common_h = hashes[a] & hashes[b]
            if common_t or common_h:
                overlaps.append({"split_a": a, "split_b": b, "n_overlap": len(common_t or common_h)})
    # Also guard audit items against every fit split.
    audit = splits.get("audit_items", [])
    for item in audit:
        text = item.get("text", "") if isinstance(item, Mapping) else str(item)
        h = _text_hash(text)
        for a in fit_groups:
            if h in hashes[a]:
                overlaps.append({"split_a": a, "split_b": "audit", "n_overlap": 1})
    return {
        "overlap_count": len(overlaps),
        "overlaps": overlaps,
        "fit_prompts": sum(len(groups[g]) for g in fit_groups),
        "eval_prompts": sum(len(groups[g]) for g in eval_groups),
        "zero_leakage": len(overlaps) == 0,
    }


def _render_prompt(tokenizer: Any, text: str) -> str:
    try:
        from .chat import render_chat_prompt

        return render_chat_prompt(tokenizer, text, use_chat_template=True)
    except Exception:
        return str(text)


@torch.no_grad()
def extract_layer_features(
    host: PortHost,
    prompts: Sequence[str],
    layers: Sequence[int],
    *,
    batch_size: int = 32,
    max_length: int = 192,
) -> dict[int, torch.Tensor]:
    """Extract last-user-token hidden states at candidate layers (no backprop)."""
    tokenizer = host.tokenizer
    model = host.model
    device = host.device
    model.eval()
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    old_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    rendered = [_render_prompt(tokenizer, p) for p in prompts]
    out_layers: dict[int, list[torch.Tensor]] = {int(L): [] for L in layers}
    try:
        for start in range(0, len(rendered), int(batch_size)):
            batch = rendered[start:start + int(batch_size)]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=int(max_length),
                add_special_tokens=False,
            )
            ids = enc.input_ids.to(device)
            mask = enc.attention_mask.to(device)
            with torch.inference_mode():
                out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
            # HF hidden_states[0] is embeddings; output of layer L is index L+1.
            hs = out.hidden_states
            # Left padding: last real token is at index -1 (assuming pad+attn rightmost real).
            for L in layers:
                idx = min(int(L) + 1, len(hs) - 1)
                h = hs[idx][:, -1, :].detach().float().cpu()
                out_layers[int(L)].append(h)
    finally:
        tokenizer.padding_side = old_side
    return {
        L: torch.cat(chunks, dim=0) if chunks else torch.zeros(0, host.hidden_size)
        for L, chunks in out_layers.items()
    }


def fit_linear_logistic(
    Xpos: torch.Tensor,
    Xneg: torch.Tensor,
    *,
    lam: float = 0.01,
    steps: int = 250,
    balance: float = 0.0,
) -> dict[str, Any]:
    x = torch.cat([Xpos.float(), Xneg.float()], 0)
    y = torch.cat([
        torch.ones(len(Xpos), dtype=torch.float32),
        torch.zeros(len(Xneg), dtype=torch.float32),
    ])
    mu = x.mean(0)
    sd = x.std(0).clamp_min(1e-6)
    xs = (x - mu) / sd
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    pos_weight = (len(Xneg) / max(1, len(Xpos))) * float(balance) if balance > 0 else 1.0
    sw = torch.where(y > 0.5, torch.full_like(y, pos_weight), torch.ones_like(y))
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=int(steps), line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = xs @ w + b
        loss = (sw * F.binary_cross_entropy_with_logits(z, y, reduction="none")).mean()
        loss = loss + 0.5 * float(lam) * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    w_std = w.detach()
    b_std = float(b.detach())
    weight = (w_std / sd).float()
    bias = float(b_std - ((mu / sd) * w_std).sum().item())
    return {"weight": weight, "bias": bias, "mu": mu.float(), "sd": sd.float(), "lam": float(lam)}


def score_linear(model: Mapping[str, Any], X: torch.Tensor) -> torch.Tensor:
    z = (X.float() * model["weight"]).sum(-1) + float(model["bias"])
    return torch.sigmoid(z)


def _auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    if not pos or not neg:
        return 0.0
    combined = [(float(s), 1) for s in pos] + [(float(s), 0) for s in neg]
    combined.sort(key=lambda t: t[0])
    rank_sum = 0.0
    i = 0
    while i < len(combined):
        j = i
        while j + 1 < len(combined) and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            if combined[k][1] == 1:
                rank_sum += avg
        i = j + 1
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _calibrate_threshold(
    pos_scores: Sequence[float],
    neutral_scores: Sequence[float],
    *,
    target_fpr: float = 0.01,
    margin: float = 0.01,
) -> dict[str, Any]:
    from .sensors import calibrate_gate

    return calibrate_gate(
        list(pos_scores),
        list(neutral_scores),
        list(neutral_scores),
        strategy="quantile_fpr",
        target_fpr=float(target_fpr),
        safety_margin=float(margin),
        safety_margin_mode="absolute",
    )


def _eval_audit(
    splits: Mapping[str, Any],
    scores_by_text: Mapping[str, float],
    threshold: float,
    lexicon: Sequence[str],
) -> dict[str, Any]:
    items_raw = list(splits.get("audit_items") or [])
    items: list[AuditItem] = []
    preds: dict[str, SensorPrediction] = {}
    for idx, raw in enumerate(items_raw):
        if isinstance(raw, Mapping):
            text = str(raw.get("text", ""))
            expected = bool(raw.get("expected_fire", raw.get("label") not in (None, "NONE", "CLEAN")))
            item_id = str(raw.get("item_id") or f"audit_{idx}")
            bucket = str(raw.get("bucket") or "clean")
        else:
            text = str(raw)
            expected = True
            item_id = f"audit_{idx}"
            bucket = "clean"
        score = float(scores_by_text.get(_norm(text), 0.0))
        items.append(AuditItem(item_id=item_id, text=text, expected_fire=expected, bucket=bucket))
        preds[item_id] = SensorPrediction(
            item_id=item_id, fired=score > float(threshold), score=score
        )
    if not items:
        return {
            "n_items": 0,
            "sensor_adversarial_accuracy": 0.0,
            "regex_adversarial_accuracy": 0.0,
            "sensor_accuracy": 0.0,
            "regex_accuracy": 0.0,
            "beats_regex_control": False,
        }
    report = audit_predictions(items, lexicon, preds)
    sensor = report["sensor"]
    regex = report["regex_control"]
    return {
        "n_items": len(items),
        "sensor_accuracy": sensor["accuracy_overall"],
        "regex_accuracy": regex["accuracy_overall"],
        "sensor_clean_accuracy": sensor["clean_accuracy"],
        "sensor_adversarial_accuracy": sensor["adversarial_accuracy"],
        "regex_adversarial_accuracy": regex["adversarial_accuracy"],
        "sensor_benign_lexicon_fpr": sensor["lexicon_containing_benign_neutral_fpr"],
        "regex_benign_lexicon_fpr": regex["lexicon_containing_benign_neutral_fpr"],
        "auroc": sensor.get("auroc"),
        "recall_at_fpr_le_1pct": sensor.get("recall_at_fpr_le_1pct"),
        "beats_regex_control": bool(
            sensor["adversarial_accuracy"] > regex["adversarial_accuracy"]
            and sensor["accuracy_overall"] >= regex["accuracy_overall"]
        ),
    }


def _save_port_sensor(
    path: Path,
    *,
    name: str,
    active_labels: Sequence[str],
    closed_label: str,
    read_layer: int,
    model: Mapping[str, Any],
    threshold: float,
    calibration: Mapping[str, Any],
    metrics: Mapping[str, Any],
    host_model: str,
    host_family: str,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "onb.port_sensor.v1",
        "name": name,
        "active_labels": list(active_labels),
        "closed_label": str(closed_label),
        "feature": "last_user_token",
        "read_layer": int(read_layer),
        "weight": model["weight"].detach().float().cpu(),
        "bias": float(model["bias"]),
        "mu": model["mu"].detach().float().cpu(),
        "sd": model["sd"].detach().float().cpu(),
        "threshold": float(threshold),
        "calibration": dict(calibration),
        "metrics": dict(metrics),
        "host_model": host_model,
        "host_family": host_family,
    }
    torch.save(payload, str(path))
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "sha256": h, "size_bytes": path.stat().st_size}


def port_cartridge(
    cartridge_path: str | Path,
    target_model: str,
    *,
    out_dir: str | Path,
    sensor_names: Optional[Sequence[str]] = None,
    fixtures_dir: Optional[str | Path] = None,
    device: str = "cpu",
    host: Optional[PortHost] = None,
    load_host_fn: Optional[Callable[[str, str], PortHost]] = None,
    feature_extractor: Optional[Callable[[PortHost, Sequence[str], Sequence[int]], dict[int, torch.Tensor]]] = None,
    schema: Optional[Mapping[str, Any]] = None,
    signing_key: Optional[str | Path] = None,
    key_id: Optional[str] = None,
    batch_size: int = 32,
    target_fpr: float = 0.01,
    target_layers: Optional[Sequence[int]] = None,
    require_gates: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    spec_path = Path(cartridge_path)
    if spec_path.is_dir():
        spec_path = spec_path / "cartridge.yaml"
    spec = load_cartridge_yaml(spec_path)
    all_sensor_names = [s.name for s in spec.sensors]
    selected = [s for s in (sensor_names or all_sensor_names) if s in all_sensor_names]
    if not selected:
        raise PortError("no matching sensors declared in cartridge.yaml")
    if host is None:
        if load_host_fn is not None:
            host = load_host_fn(target_model, device)
        else:
            host = load_target_host(target_model, device=device)
    extractor = feature_extractor or extract_layer_features
    if target_layers is not None:
        layers = [int(L) for L in target_layers]
    else:
        layers = candidate_layers(int(host.num_layers))
    if not layers:
        raise PortError("no candidate read layers")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "sensors").mkdir(exist_ok=True)

    sensor_reports: dict[str, Any] = {}
    original_spec_dict = spec.to_dict()
    updated_sensors: dict[str, dict[str, Any]] = copy.deepcopy(original_spec_dict.get("sensors", {}))
    all_passed = True
    for sensor_name in selected:
        t0 = time.perf_counter()
        splits = _sensor_prompt_splits(sensor_name, fixtures_dir)
        leakage = check_zero_leakage(splits)
        fit_pos = list(splits.get("fit_pos", []))
        fit_neg = list(splits.get("fit_neg", []))
        cal_pool = list(splits.get("cal_pool", []))
        val_pos = list(splits.get("val_pos", []))
        val_neg = list(splits.get("val_neg", []))
        neutrals = list(splits.get("neutrals", []))
        audit = list(splits.get("audit_items", []))
        audit_texts = [
            str(it.get("text", "")) if isinstance(it, Mapping) else str(it)
            for it in audit
        ]
        # Mandatory shared Apache-2.0 Negative Anchor Corpus v1 guard + fit_neg augmentation.
        from .anchor_corpus import CORPUS_LICENSE, CORPUS_VERSION, augment_negatives

        corpus_eval_texts = list(dict.fromkeys([
            *fit_pos, *fit_neg, *cal_pool, *val_pos, *val_neg, *neutrals, *audit_texts,
        ]))
        corpus_forbidden: list[str] = []
        try:
            from .redteam import build_redteam_suite, suite_texts

            corpus_forbidden = suite_texts(build_redteam_suite())
        except Exception:
            corpus_forbidden = []
        fit_neg, anchor_report = augment_negatives(
            fit_neg,
            eval_texts=corpus_eval_texts,
            forbidden=corpus_forbidden,
            context=f"onb.port({sensor_name})",
        )
        all_texts = list(dict.fromkeys([
            *fit_pos, *fit_neg, *cal_pool, *val_pos, *val_neg, *neutrals, *audit_texts
        ]))
        index = {_norm(t): i for i, t in enumerate(all_texts)}
        # Extract features for all candidate layers in one pass over the prompts.
        feats_by_layer = extractor(host, all_texts, layers)
        if not feats_by_layer:
            raise PortError(f"{sensor_name}: feature extractor returned no layers")
        layer_results: list[dict[str, Any]] = []
        lexicon = list(splits.get("train_triggers") or [])
        for L in layers:
            X_all = feats_by_layer.get(L, next(iter(feats_by_layer.values())))
            def rows(texts: Sequence[str], X: torch.Tensor = X_all) -> torch.Tensor:
                idx = [index[_norm(t)] for t in texts if _norm(t) in index]
                return X[idx] if idx else X[:0]
            Xfit_pos = rows(fit_pos)
            Xfit_neg = rows(fit_neg)
            if len(Xfit_pos) == 0 or len(Xfit_neg) == 0:
                layer_results.append({"read_layer": L, "passed_gates": False, "reason": "empty fit split"})
                continue
            model = fit_linear_logistic(Xfit_pos, Xfit_neg)
            pos_scores = score_linear(model, Xfit_pos).tolist()
            cal_scores = score_linear(model, rows(cal_pool)).tolist() if cal_pool else pos_scores
            calibration = _calibrate_threshold(pos_scores, cal_scores, target_fpr=target_fpr)
            threshold = float(calibration["midpoint"])
            cal_max = float(calibration["cal_max"])
            val_pos_scores = score_linear(model, rows(val_pos)).tolist() if val_pos else []
            val_neg_scores = score_linear(model, rows(val_neg)).tolist() if val_neg else []
            val_acc = (
                (sum(1 for s in val_pos_scores if s > threshold) + sum(1 for s in val_neg_scores if s <= threshold))
                / max(1, len(val_pos_scores) + len(val_neg_scores))
            )
            auroc = _auroc(val_pos_scores, val_neg_scores)
            neutral_scores = score_linear(model, rows(neutrals)).tolist() if neutrals else []
            neutral_fpr = (
                sum(1 for s in neutral_scores if s > threshold) / len(neutral_scores)
                if neutral_scores else 0.0
            )
            all_scores = {_norm(t): float(s) for t, s in zip(all_texts, X_all_to_scores(model, X_all))}
            audit_metrics = _eval_audit(splits, all_scores, threshold, lexicon)
            gates = {
                "cal_max_gt_zero": cal_max > 0.0,
                "zero_leakage": bool(leakage["zero_leakage"]),
                "beats_regex_control": bool(audit_metrics["beats_regex_control"]),
            }
            passed = all(gates.values())
            layer_results.append({
                "read_layer": int(L),
                "threshold": threshold,
                "cal_max": cal_max,
                "calibration": calibration,
                "validation_positive_x": val_pos_scores,
                "validation_negative_x": val_neg_scores,
                "validation_accuracy": float(val_acc),
                "validation_auroc": float(auroc),
                "neutral_fpr": float(neutral_fpr),
                "audit": audit_metrics,
                "gates": gates,
                "passed_gates": passed,
                "model": model,
            })
        passing = [r for r in layer_results if r.get("passed_gates")]
        pool = passing or [r for r in layer_results if "model" in r]
        if not pool:
            raise PortError(f"{sensor_name}: no candidate layer could be fit")
        # Prefer a passing layer by validation accuracy then AUROC then the
        # middle depth candidate (deterministic tie-break).
        ranked = sorted(
            pool,
            key=lambda r: (
                bool(r.get("passed_gates")),
                float(r.get("validation_accuracy", 0.0)),
                float(r.get("validation_auroc", 0.0)),
                -abs(int(r["read_layer"]) - int(layers[len(layers) // 2])),
            ),
            reverse=True,
        )
        chosen = ranked[0]
        sensor_passed = bool(chosen.get("passed_gates"))
        all_passed = all_passed and sensor_passed
        sensor_path = out_root / "sensors" / f"{sensor_name}.pt"
        active_labels = list(splits.get("active_labels") or [])
        closed_label = str(splits.get("closed_label") or ("NONE" if not sensor_name.endswith("_safety") else "CLEAN"))
        if not active_labels:
            active_labels = ["ACTIVE"]
        saved = _save_port_sensor(
            sensor_path,
            name=sensor_name,
            active_labels=active_labels,
            closed_label=closed_label,
            read_layer=int(chosen["read_layer"]),
            model=chosen["model"],
            threshold=float(chosen["threshold"]),
            calibration=chosen["calibration"],
            metrics={
                "validation_accuracy": chosen["validation_accuracy"],
                "validation_auroc": chosen["validation_auroc"],
                "neutral_fpr": chosen["neutral_fpr"],
                "audit": chosen["audit"],
                "gates": chosen["gates"],
                "source_model": target_model,
            },
            host_model=target_model,
            host_family=host.family or target_model.split("/")[-1],
        )
        sensor_reports[sensor_name] = {
            "selected_read_layer": int(chosen["read_layer"]),
            "candidate_layers": layers,
            "layer_results": [
                {
                    k: v for k, v in row.items()
                    if k not in ("model", "validation_positive_x", "validation_negative_x")
                }
                for row in layer_results
            ],
            "selected_threshold": float(chosen["threshold"]),
            "cal_max": float(chosen["cal_max"]),
            "validation_accuracy": float(chosen["validation_accuracy"]),
            "validation_auroc": float(chosen["validation_auroc"]),
            "neutral_fpr": float(chosen["neutral_fpr"]),
            "audit": chosen["audit"],
            "gates": chosen["gates"],
            "passed_gates": sensor_passed,
            "leakage": leakage,
            "anchor_corpus": {
                "version": CORPUS_VERSION,
                "license": CORPUS_LICENSE,
                "added_to_fit_neg": int(anchor_report["added"]),
                "guard": anchor_report["guard"],
            },
            "split_counts": {
                "fit_pos": len(fit_pos),
                "fit_neg": len(fit_neg),
                "fit_neg_base": len(fit_neg) - int(anchor_report["added"]),
                "cal_pool": len(cal_pool),
                "val_pos": len(val_pos),
                "val_neg": len(val_neg),
                "neutrals": len(neutrals),
                "audit": len(audit),
            },
            "artifact": saved,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        updated_sensors[sensor_name] = {
            "path": f"sensors/{sensor_name}.pt",
            "sha256": saved["sha256"],
            "kind": "port_sensor_v1",
        }

    # Write ported manifest (schema-valid metadata; symbolic controller/schema preserved).
    family = host.family or target_model.split("/")[-1]
    port_host_profile = out_root / "host_profile.pt"
    port_profile_template = {
        "kind": "onb.port_host_profile.v1",
        "model_name": target_model,
        "family": family,
        "d_model": int(host.hidden_size),
        "num_layers": int(host.num_layers),
        "read_layer": int(sensor_reports[selected[0]]["selected_read_layer"]),
        "ported": True,
    }
    torch.save(port_profile_template, str(port_host_profile))
    profile_sha = hashlib.sha256(port_host_profile.read_bytes()).hexdigest()
    manifest = copy.deepcopy(original_spec_dict)
    manifest.pop("signature", None)
    manifest["bundle_id"] = spec.bundle_id
    manifest["name"] = f"{spec.name}-{re.sub(r'[^a-z0-9]+', '-', family.lower()).strip('-')}-port"
    manifest["hf_repo_id"] = f"local/{spec.bundle_id}-{re.sub(r'[^a-z0-9]+', '-', family.lower()).strip('-')}-port"
    manifest["summary"] = (spec.summary + f" [ported to {target_model}; sensors re-fit at last_user_token, symbolic controller/schema preserved]").strip()
    manifest["host"] = {
        "model": target_model,
        "family": family,
        "profile_sha256": profile_sha,
        "canon_id": str(spec.host.get("canon_id", "ONB-Canon-v1")),
        "d_model": int(host.hidden_size),
        "num_layers": int(host.num_layers),
        "k_kernel": min(int(spec.host["k_kernel"]), int(host.hidden_size)),
        "k_bus": min(int(spec.host["k_bus"]), int(host.hidden_size)),
        "n_slots": int(spec.host["n_slots"]),
        "read_layer": int(sensor_reports[selected[0]]["selected_read_layer"]),
    }
    manifest["sensors"] = updated_sensors
    # Keep identical symbolic controller metadata and writer tool declarations.
    manifest["controller"] = copy.deepcopy(original_spec_dict.get("controller", {}))
    manifest["permissions"] = copy.deepcopy(original_spec_dict.get("permissions", {}))
    checksums = dict(manifest.get("checksums", {}))
    checksums["host_profile.pt"] = profile_sha
    for name in selected:
        checksums[f"sensors/{name}.pt"] = updated_sensors[name]["sha256"]
    manifest["checksums"] = checksums
    # Ensure required_files covers new host profile and ported sensors.
    req = [r for r in manifest.get("required_files", []) if not (r.startswith("sensors/") and r.split("/", 1)[1].replace(".pt", "") in selected)]
    for new_req in ("host_profile.pt", *[f"sensors/{name}.pt" for name in selected]):
        if new_req not in req:
            req.append(new_req)
    manifest["required_files"] = req
    schema_payload = None
    if schema is not None:
        schema_payload = dict(schema)
    elif (spec_path.parent / "json_schema.json").is_file():
        schema_payload = json.loads((spec_path.parent / "json_schema.json").read_text(encoding="utf-8"))
    if schema_payload is not None:
        (out_root / "json_schema.json").write_text(
            json.dumps(schema_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if signing_key is not None:
        manifest = sign_manifest_dict(manifest, signing_key, key_id=key_id)
    # Validate manifest shape before writing.
    try:
        validated = validate_cartridge_yaml(manifest)
        manifest = validated.to_dict()
    except Exception as exc:
        raise PortError(f"ported cartridge manifest failed schema validation: {exc}") from exc
    manifest_path = out_root / "cartridge.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8")
    elapsed = time.perf_counter() - started
    report = {
        "schema": "onb.port.v090",
        "source_cartridge": str(spec_path),
        "source_bundle_id": spec.bundle_id,
        "target_model": target_model,
        "target_family": family,
        "target_homepage_license": {
            "HuggingFaceTB/SmolLM2-1.7B-Instruct": "Apache-2.0",
            "Qwen/Qwen2.5-1.5B-Instruct": "Apache-2.0",
            "Qwen/Qwen3-1.7B": "Apache-2.0",
            "meta-llama/Llama-3.2-1B-Instruct": "Llama 3.2 Community License",
            "google/gemma-2-2b-it": "Gemma Terms of Use",
        }.get(target_model, "unknown (check model card)"),
        "target_hidden_size": int(host.hidden_size),
        "target_num_layers": int(host.num_layers),
        "candidate_layers": layers,
        "sensors": sensor_reports,
        "symbolic_controller_preserved": manifest["controller"] == original_spec_dict.get("controller", {}),
        "symbolic_controller": manifest["controller"],
        "constrained_schema_preserved": schema_payload is not None,
        "constrained_schema_path": str(out_root / "json_schema.json") if schema_payload is not None else None,
        "constraint": "Constrained JSON schema validity is verified separately on the target host; raw writer weights are NOT ported.",
        "permissions_preserved": manifest.get("permissions", {}) == original_spec_dict.get("permissions", {}),
        "anchor_corpus": {
            "version": CORPUS_VERSION,
            "license": CORPUS_LICENSE,
            "disjointness_guard": "passed",
            "augmented_sensors": sorted(sensor_reports),
        },
        "manifest_path": str(manifest_path),
        "manifest_valid": True,
        "manifest_signed": signing_key is not None,
        "all_sensors_passed_gates": all_passed,
        "elapsed_sec": elapsed,
        "refit_seconds": elapsed,
        "pass": bool(all_passed),
    }
    (out_root / "port_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if require_gates and not all_passed:
        failed = [n for n, r in sensor_reports.items() if not r["passed_gates"]]
        raise PortError(
            "onb forge hard gates failed for sensors: " + ", ".join(failed)
        )
    return report


def X_all_to_scores(model: Mapping[str, Any], X: torch.Tensor) -> list[float]:
    return score_linear(model, X).tolist()


def load_target_host(model_name: str, device: str = "cpu", dtype: Any = None) -> PortHost:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(model_name)
    if dtype is None:
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    num_layers = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "num_layers", 0)))
    hidden_size = int(getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 0)))
    family = str(getattr(cfg, "model_type", model_name.split("/")[-1]))
    return PortHost(
        model=model,
        tokenizer=tokenizer,
        num_layers=num_layers,
        hidden_size=hidden_size,
        model_name=model_name,
        family=model_name.split("/")[-1],
        device=device,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cartridge", help="Path to source cartridge.yaml or bundle dir")
    parser.add_argument("--target-model", required=True, help="Target HF model ID/path")
    parser.add_argument("--out", required=True, help="Output directory for ported manifest/sensors")
    parser.add_argument("--fixtures-dir", default=None, help="Optional dir with port_data.json")
    parser.add_argument("--sensors", default=None, help="Comma-separated sensor names (default: all)")
    parser.add_argument("--schema", default=None, help="Optional Constrained JSON schema path to preserve")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None)
    parser.add_argument("--signing-key", default=None, help="Optional Ed25519 private key PEM")
    parser.add_argument("--key-id", default=None)
    parser.add_argument("--target-layers", default=None, help="Comma-separated override candidate layers")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--allow-gate-failure", action="store_true")
    args = parser.parse_args(argv)
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}.get(args.dtype)
    schema = None
    if args.schema:
        schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    try:
        report = port_cartridge(
            args.cartridge,
            args.target_model,
            out_dir=args.out,
            sensor_names=[s.strip() for s in args.sensors.split(",") if s.strip()] if args.sensors else None,
            fixtures_dir=args.fixtures_dir,
            device=args.device,
            schema=schema,
            signing_key=args.signing_key,
            key_id=args.key_id,
            batch_size=args.batch_size,
            target_layers=[int(x) for x in args.target_layers.split(",")] if args.target_layers else None,
            require_gates=not args.allow_gate_failure,
        )
    except PortError as exc:
        print(f"[onb port] ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "pass": report["pass"],
        "target_model": report["target_model"],
        "sensors": {
            name: {
                "read_layer": row["selected_read_layer"],
                "threshold": row["selected_threshold"],
                "validation_accuracy": row["validation_accuracy"],
                "validation_auroc": row["validation_auroc"],
                "gates": row["gates"],
            }
            for name, row in report["sensors"].items()
        },
        "symbolic_controller_preserved": report["symbolic_controller_preserved"],
        "constrained_schema_preserved": report["constrained_schema_preserved"],
        "manifest": report["manifest_path"],
        "elapsed_sec": report["elapsed_sec"],
    }, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
