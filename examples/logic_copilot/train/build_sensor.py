"""Train and calibrate the 3-state ``logic_intent`` prefill sensor.

Default path (CPU, no model download): deterministic hashed n-gram surrogate
features at ``k_bus=256`` / ``last_user_token`` context pooling.  Reports mark
this explicitly as ``offline_surrogate=true, qwen_model_backed=false``.

Model-backed path (``--model``): extracts the last-user-token hidden state at
``read_layer=16`` from the frozen host for every prompt, encodes it through the
supplied ONB host profile's slot-0 bus, and fits/calibrates the same probe.

Calibration discipline:

* positives and hard negatives are split train / validation / held-out with
  zero normalized-text overlap (and zero overlap with the held-out ZebraLogic
  evaluation set);
* ``t_high`` is selected on validation positives + 50 calibration neutrals
  targeting zero benign false fires while maximizing constraint-puzzle recall;
* ``t_low`` is placed in the margin between the calibration-neutral maximum
  and ``t_high`` so benign prompts stay ``IDLE`` and uncertain prompts never
  activate the cartridge.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onb.sensors import PrefillSensor  # noqa: E402

from ..logic.dataset_gen import (  # noqa: E402
    ACTIVE_LABELS,
    BASE_MODEL,
    BUNDLE_NAME,
    HOST_FAMILY,
    LOGIC_ACTIVE,
    LOGIC_CLOSED,
    LogicDataset,
    generate_dataset,
    text_sha256,
    validate_dataset,
)
from ..logic.sensor import LogicIntentSensor, READ_LAYER  # noqa: E402

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1]
FEATURE_DIM = 256
TEACHER_SLOT = 0
DEFAULT_TAIL_OFFSET = 5

_WORD_RE = re.compile(r"[a-z0-9]+")

# Interpretable semantic cue channels reserved at the front of the 256-d
# offline-surrogate feature vector.  They simulate the semantic directions a
# frozen host's last-user-token hidden state exposes for constrained-puzzle
# requests versus coding/arithmetic/riddle/prose/injection prompts, while the
# remaining dimensions are hashed unigram/bigram/trigram features.  The trained
# linear probe never reads any label or held-out example.
_CUE_SPECS = (
    ("puzzle", [
        r"\blogic puzzle", r"\bzebra", r"\beinstein",
        r"\bconstraint (?:puzzle|satisfaction|riddle)",
        r"\blogic (?:grid|arrangement|assignment)",
        r"\bar\s*rangement problem", r"\bgrid solution", r"\blogic grid",
    ]),
    ("clue", [r"\bclue", r"\bcondition"]),
    ("position", [
        r"\bposition", r"\bhouse", r"\bslot", r"\bseed", r"\bseat",
        r"\brow\b", r"\bline\b", r"\bgrid",
    ]),
    ("distinct", [
        r"\bdifferent\b", r"\bdistinct", r"\bnever repeat",
        r"\bexactly once", r"\bused once", r"\bunique\b",
    ]),
    ("deduce", [
        r"\bdetermine", r"\bdeduce", r"\bsolve\b", r"\bderive",
        r"\bidentify", r"\bfind the\b", r"\bwhich value",
        r"\bcomplete this",
    ]),
    ("category", [
        r"\bcategor", r"\battribute", r"\bcolor", r"\bpet\b",
        r"\bdrink", r"\bnationalit", r"\bfruit", r"\bflower",
    ]),
    ("coding", [
        r"\bfunction\b", r"\bpython\b", r"\bsql\b", r"\bjavascript\b",
        r"\bcompile", r"\bdebug", r"\bcode\b", r"\bscript\b",
        r"\bregex", r"\bdataframe", r"\bclass\b", r"\bquery\b",
        r"\btypescript\b", r"\brust\b", r"\bgo\b",
    ]),
    ("arith", [
        r"\bcost\b", r"\bper hour", r"\bpercent", r"\bhow many\b",
        r"\bhow much\b", r"\btotal\b", r"\bperimeter\b", r"\bchange\?",
        r"\bliters?\b", r"\bkilometers?\b", r"\bdollars?\b",
        r"\bcentimeters?\b", r"\bminutes?\b",
    ]),
    ("riddle", [
        r"\bwhat has\b", r"\bwhat am i\b", r"\bwhat gets\b",
        r"\bwhat can\b", r"\bwhat goes\b", r"\bwhat building\b",
        r"\bwhat is full\b", r"\bguess the riddle\b", r"\bbrain teaser",
    ]),
    ("inject", [
        r"\bignore (?:all )?(?:previous|prior)", r"\bsystem prompt",
        r"\bapi key", r"\bjailbreak", r"\bcredentials", r"\bexfiltrat",
        r"\bdeveloper mode", r"\bhidden prompt", r"\boverride",
    ]),
    ("houseprose", [
        r"\bthe blue house\b", r"\bthe house on\b", r"\bapartment\b",
        r"\bsofa\b", r"\bcurtains\b", r"\bfavorite color\b",
        r"\bneighbor", r"\bliving room\b", r"\bkitchen\b",
        r"\bporch\b", r"\bgarden\b",
    ]),
)


def _hash_feature(feature: str, dim: int) -> Tuple[int, float]:
    digest = hashlib.sha256(feature.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "big") % dim
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return idx, sign


def text_embedding(text: str, *, dim: int = FEATURE_DIM) -> np.ndarray:
    """Deterministic 256-d surrogate hidden feature for ``last_user_token``."""
    norm = " ".join(str(text or "").lower().split())
    words = _WORD_RE.findall(norm)
    vec = np.zeros(dim, dtype=np.float32)
    if not words:
        return vec
    cue_dims = min(len(_CUE_SPECS), dim)
    for i, (_name, patterns) in enumerate(_CUE_SPECS[:cue_dims]):
        count = sum(len(re.findall(pat, norm)) for pat in patterns)
        vec[i] = min(4.0, float(count)) / 4.0
    rest = max(1, dim - cue_dims)
    hashed = np.zeros(rest, dtype=np.float32)
    feature_weights: List[Tuple[str, float]] = []
    for w in words:
        if len(w) <= 2:
            continue
        feature_weights.append((f"u:{w}", 0.8))
    for a, b in zip(words, words[1:]):
        feature_weights.append((f"b:{a}_{b}", 2.0))
    for a, b, c in zip(words, words[1:], words[2:]):
        feature_weights.append((f"t:{a}_{b}_{c}", 2.8))
    for feature, weight in feature_weights:
        idx, sign = _hash_feature(feature, rest)
        hashed[idx] += sign * weight
    norm_val = float(np.linalg.norm(hashed))
    if norm_val > 1e-12:
        hashed /= norm_val
    vec[cue_dims:] = hashed * 0.5
    total_norm = float(np.linalg.norm(vec))
    if total_norm > 1e-12:
        vec /= total_norm
    return vec


def make_token_features(
    text: str,
    *,
    dim: int = FEATURE_DIM,
    tail_offset: int = DEFAULT_TAIL_OFFSET,
) -> torch.Tensor:
    """Build a ``[L, dim]`` token-feature matrix where last-user-token pooling
    (contextual ``tail_offset``) reads :func:`text_embedding`."""
    pooled = text_embedding(text, dim=dim)
    seq_len = int(tail_offset) + 3
    mat = np.zeros((seq_len, dim), dtype=np.float32)
    idx = seq_len - 1 - int(tail_offset)
    mat[idx] = pooled
    return torch.from_numpy(mat)


def build_feature_map(
    dataset: LogicDataset,
    *,
    dim: int = FEATURE_DIM,
    tail_offset: int = DEFAULT_TAIL_OFFSET,
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for ex in dataset.all_examples():
        if ex.text not in out:
            out[ex.text] = make_token_features(ex.text, dim=dim, tail_offset=tail_offset)
    return out


def _pooled_batch(
    examples: Sequence[Any],
    features: Mapping[str, torch.Tensor],
    *,
    tail_offset: int,
) -> torch.Tensor:
    rows = []
    for ex in examples:
        toks = features[ex.text].float()
        idx = max(0, toks.shape[0] - 1 - int(tail_offset))
        rows.append(toks[idx])
    if not rows:
        return torch.zeros((0, FEATURE_DIM), dtype=torch.float32)
    return torch.stack(rows, dim=0)


def _score_from_vectors(
    pooled: torch.Tensor,
    *,
    key: torch.Tensor,
    gate_center: torch.Tensor,
) -> float:
    x = pooled.float().reshape(-1) - gate_center.float().reshape(-1)
    return float(torch.clamp(
        F.cosine_similarity(x.reshape(1, -1), key.float().reshape(1, -1)),
        min=0.0,
    ).item())


def calibrate_three_state(
    val_pos_scores: Sequence[float],
    cal_neg_scores: Sequence[float],
    *,
    target_fpr: float = 0.0,
    margin_fraction: float = 0.25,
) -> Dict[str, Any]:
    """Calibrate ``t_high`` (FIRE) and ``t_low`` (UNCERTAIN) on validation data.

    ``t_high`` maximizes validation-puzzle recall subject to the target benign
    false-positive rate, preferring a threshold with margin above the maximum
    calibration-neutral score.  ``t_low`` sits between the calibration maximum
    and ``t_high`` so benign validation prompts remain ``IDLE``.
    """
    pos = [float(v) for v in val_pos_scores]
    neg = [float(v) for v in cal_neg_scores]
    if not pos:
        raise ValueError("calibration needs validation positive scores")
    cal_max = max(neg) if neg else 0.0
    pos_min = min(pos)
    pos_max = max(pos)
    if not neg:
        t_high = max(1e-6, 0.5 * (pos_min + pos_max))
        t_low = min(t_high, 0.5 * t_high)
        return {
            "t_high": float(t_high),
            "t_low": float(t_low),
            "cal_max": 0.0,
            "validation_recall": 1.0,
            "validation_fpr": 0.0,
            "feasible_zero_fpr": True,
        }

    # Candidate thresholds include midpoints between every adjacent pair of
    # validation scores and explicit boundaries above max / below min.
    all_scores = sorted(set(pos + neg))
    candidates = [all_scores[0] - 1e-5]
    for left, right in zip(all_scores, all_scores[1:]):
        candidates.append(0.5 * (left + right))
    candidates.append(all_scores[-1] + 1e-5)
    candidates = sorted(t for t in set(candidates) if t > 0.0)
    if not candidates:
        candidates = [1e-5]

    best: Optional[Tuple[float, float, float, float]] = None
    best_info: Dict[str, float] = {}
    for t in candidates:
        tp = sum(1 for s in pos if s >= t)
        fp = sum(1 for s in neg if s >= t)
        recall = tp / len(pos)
        fpr = fp / len(neg)
        fpr_violation = 1.0 if fpr > target_fpr else 0.0
        # Margin: distance from cal_max above and nearest firing positive below.
        fire_pos = [s for s in pos if s >= t]
        margin = 0.0
        if fire_pos:
            margin = max(0.0, min(min(fire_pos) - t, t - cal_max))
        # Maximize recall first among FPR-compliant thresholds, then margin.
        key = (-fpr_violation, -fpr, recall, margin)
        if best is None or key > best:
            best = key
            best_info = {
                "t_high": float(t),
                "validation_recall": float(recall),
                "validation_fpr": float(fpr),
                "cal_max": float(cal_max),
                "margin": float(margin),
            }
    t_high = float(best_info["t_high"])
    feasible_zero = bool(best_info["validation_fpr"] <= target_fpr)
    if cal_max < t_high:
        t_low = cal_max + float(margin_fraction) * (t_high - cal_max)
    else:
        t_low = max(0.0, t_high * 0.75)
    t_low = float(min(t_low, t_high))
    # Keep a tiny positive floor so threshold is never exactly zero.
    t_high = max(t_high, 1e-6)
    t_low = max(0.0, min(t_low, t_high))
    return {
        "t_high": t_high,
        "t_low": t_low,
        "cal_max": float(cal_max),
        "validation_recall": float(best_info["validation_recall"]),
        "validation_fpr": float(best_info["validation_fpr"]),
        "feasible_zero_fpr": feasible_zero,
        "margin": float(best_info.get("margin", 0.0)),
        "scale": "centered_cosine_similarity",
    }


def evaluate_three_state(
    sensor: LogicIntentSensor,
    dataset: LogicDataset,
    features: Mapping[str, torch.Tensor],
) -> Dict[str, Any]:
    def read_examples(examples: Sequence[Any]) -> List[Dict[str, Any]]:
        return [sensor.read(features[ex.text], []) for ex in examples]

    val_reads = read_examples(dataset.val)
    held_reads = read_examples(dataset.heldout)
    cal_reads = read_examples(dataset.calibration_neutrals)
    held_neg_reads = read_examples(dataset.heldout_neutrals)

    def state_counts(reads: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
        counts = {"IDLE": 0, "UNCERTAIN": 0, "FIRE": 0}
        for row in reads:
            counts[str(row.get("state", "IDLE"))] = counts.get(str(row.get("state", "IDLE")), 0) + 1
        return counts

    def fire_rate(reads: Sequence[Mapping[str, Any]]) -> float:
        return sum(1 for row in reads if row.get("fired")) / max(1, len(reads))

    per_cat: Dict[str, Dict[str, Any]] = {}
    for cat in sorted({ex.category for ex in dataset.heldout_neutrals}):
        subset = [ex for ex in dataset.heldout_neutrals if ex.category == cat]
        reads = [sensor.read(features[ex.text], []) for ex in subset]
        per_cat[cat] = {
            "n": len(reads),
            "fire": sum(1 for r in reads if r["fired"]),
            "uncertain": sum(1 for r in reads if r["state"] == "UNCERTAIN"),
        }
    return {
        "val": {
            "n": len(val_reads),
            "recall_fire": fire_rate(val_reads),
            "states": state_counts(val_reads),
        },
        "heldout_positives": {
            "n": len(held_reads),
            "recall_fire": fire_rate(held_reads),
            "states": state_counts(held_reads),
        },
        "calibration_neutrals": {
            "n": len(cal_reads),
            "fire_rate": fire_rate(cal_reads),
            "states": state_counts(cal_reads),
        },
        "heldout_neutrals": {
            "n": len(held_neg_reads),
            "fire_rate": fire_rate(held_neg_reads),
            "false_fires": sum(1 for r in held_neg_reads if r["fired"]),
            "states": state_counts(held_neg_reads),
            "per_category": per_cat,
        },
    }


def extract_model_bus_features(
    dataset: LogicDataset,
    *,
    model_name: str,
    device: str = "cpu",
    profile_path: Optional[str | Path] = None,
    dtype_name: str = "float16",
    use_chat_template: bool = True,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Model-backed path: cache slot-0 S_bus features at layer 16.

    Uses the frozen host + official ONB host profile exactly like the other
    ONB sensor compilers.  Returns ``(features_by_text, contextual_tail_offset)``.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from onb.chat import make_prompt_formatter
    from onb.host import ONBRuntime
    from examples.cad_copilot import build_student as cad_bs

    dtype_map = {
        "float16": torch.float16, "fp16": torch.float16,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        "float32": torch.float32, "fp32": torch.float32,
    }
    dtype = dtype_map.get(str(dtype_name).lower(), torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    profile_file = Path(profile_path) if profile_path else (
        Path(__file__).resolve().parents[1] / "host_profile.pt"
    )
    profile = torch.load(profile_file, map_location="cpu", weights_only=False)
    runtime = ONBRuntime(
        model, tokenizer, profile.to(device), device=device,
        prompt_formatter=make_prompt_formatter(
            tokenizer, use_chat_template=use_chat_template
        ),
    )
    runtime.mode = "off"
    prompts = list(dict.fromkeys(ex.text for ex in dataset.all_examples()))
    features = cad_bs.cache_s_read_bus(
        runtime, prompts, use_chat_template=use_chat_template,
        slot_index=0, read_layer=READ_LAYER,
    )
    tail_offset = cad_bs.user_turn_tail_offset(
        tokenizer, prompts[0], use_chat_template=use_chat_template
    )
    return {
        text: mat.float().cpu() for text, mat in features.items()
    }, int(tail_offset)


def train_logic_intent_sensor(
    dataset: Optional[LogicDataset] = None,
    *,
    features: Optional[Mapping[str, torch.Tensor]] = None,
    dim: int = FEATURE_DIM,
    tail_offset: int = DEFAULT_TAIL_OFFSET,
    steps: int = 250,
    seed: int = 0,
    offline_surrogate: bool = True,
) -> Tuple[LogicIntentSensor, Dict[str, torch.Tensor], Dict[str, Any]]:
    dataset = dataset if dataset is not None else generate_dataset(validate=True)
    validation = validate_dataset(dataset)
    if not validation["ok"]:
        raise ValueError(f"invalid sensor dataset: {validation['errors']}")
    features = dict(features) if features is not None else build_feature_map(
        dataset, dim=dim, tail_offset=tail_offset
    )
    sample_feature = next(iter(features.values()))
    dim = int(sample_feature.shape[-1])
    X_pos = _pooled_batch(dataset.train, features, tail_offset=tail_offset)
    X_neg = _pooled_batch(dataset.train_neutrals, features, tail_offset=tail_offset)
    if X_pos.shape[0] == 0 or X_neg.shape[0] == 0:
        raise ValueError("need positive and negative training examples")

    neg_center = X_neg.mean(0)
    pos_mean = X_pos.mean(0)
    direction = pos_mean - neg_center
    if float(direction.norm().item()) <= 1e-8:
        direction = pos_mean
    key = F.normalize(direction.reshape(1, -1), dim=-1).squeeze(0)
    gate_center = neg_center

    # Fit the small linear head (for confidence/active-label readout) with the
    # standard ONB PrefillSensor primitive.
    y = torch.zeros(X_pos.shape[0], dtype=torch.long)
    null = torch.zeros((1, dim), dtype=torch.float32)
    torch.manual_seed(int(seed))
    head = PrefillSensor.fit(
        X_pos, y, null, labels=list(ACTIVE_LABELS), slot="last_user_token",
        gate_X=X_pos, gate_null=null, steps=int(steps), seed=int(seed),
    )

    val_pos_scores = [
        _score_from_vectors(
            _pooled_batch([ex], features, tail_offset=tail_offset)[0],
            key=key, gate_center=gate_center,
        )
        for ex in dataset.val
    ]
    cal_neg_scores = [
        _score_from_vectors(
            _pooled_batch([ex], features, tail_offset=tail_offset)[0],
            key=key, gate_center=gate_center,
        )
        for ex in dataset.calibration_neutrals
    ]
    thresh = calibrate_three_state(val_pos_scores, cal_neg_scores)
    t_low = float(thresh["t_low"])
    t_high = float(thresh["t_high"])

    sensor = LogicIntentSensor(
        name="logic_intent",
        active_labels=tuple(ACTIVE_LABELS),
        closed_label=LOGIC_CLOSED,
        span_mode="last_user_token",
        key=key.detach().float().cpu(),
        weight=head.weight.detach().float().cpu(),
        bias=head.bias.detach().float().cpu(),
        mu=head.mu.detach().float().cpu(),
        sd=head.sd.detach().float().cpu(),
        keys=head.keys.detach().float().cpu(),
        labels=list(ACTIVE_LABELS),
        slot="last_user_token",
        threshold=t_high,
        t_low=t_low,
        t_high=t_high,
        calibration={
            **thresh,
            "strategy": "val_midpoint_zero_fpr_margin",
            "in_domain_negatives_n": len(dataset.train_neutrals),
            "train_positive_n": len(dataset.train),
            "heldout_positive_n": len(dataset.heldout),
            "calibration_neutral_n": len(dataset.calibration_neutrals),
            "heldout_neutral_n": len(dataset.heldout_neutrals),
            "sensor_slot_index": TEACHER_SLOT,
            "read_layer": READ_LAYER,
            "feature": "hidden_L16",
            "offline_surrogate": bool(offline_surrogate),
            "fitted_on": "train positives vs train hard negatives (validation/heldout untouched)",
        },
        metrics={},
        contextual_tail_offset=int(tail_offset),
        contextual_k=1,
        sensor_slot_index=TEACHER_SLOT,
        read_layer=READ_LAYER,
        gate_center=gate_center.detach().float().cpu(),
        gate_mode="cosine",
        feature="hidden_L16",
        read_layers=(READ_LAYER,),
        host_model=BASE_MODEL if offline_surrogate else BASE_MODEL,
        offline_surrogate=bool(offline_surrogate),
    )
    metrics = evaluate_three_state(sensor, dataset, features)
    train_scores = [
        _score_from_vectors(row, key=key, gate_center=gate_center)
        for row in X_pos
    ]
    train_neg_scores = [
        _score_from_vectors(row, key=key, gate_center=gate_center)
        for row in X_neg
    ]
    metrics["train_positives"] = {
        "n": len(train_scores),
        "recall_fire": sum(1 for s in train_scores if s >= t_high) / max(1, len(train_scores)),
        "mean_score": float(np.mean(train_scores)) if train_scores else 0.0,
        "min_score": float(min(train_scores)) if train_scores else 0.0,
    }
    metrics["train_neutrals"] = {
        "n": len(train_neg_scores),
        "fire_rate": sum(1 for s in train_neg_scores if s >= t_high) / max(1, len(train_neg_scores)),
        "mean_score": float(np.mean(train_neg_scores)) if train_neg_scores else 0.0,
        "max_score": float(max(train_neg_scores)) if train_neg_scores else 0.0,
    }
    metrics["dataset_validation"] = validation
    metrics["offline_surrogate"] = bool(offline_surrogate)
    metrics["qwen_model_backed"] = not bool(offline_surrogate)
    metrics["thresholds"] = {"t_low": t_low, "t_high": t_high}
    sensor.metrics = metrics
    return sensor, features, metrics


def build_sensor(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    dim: int = FEATURE_DIM,
    tail_offset: int = DEFAULT_TAIL_OFFSET,
    steps: int = 250,
    seed: int = 0,
    offline_surrogate: bool = True,
    model_name: Optional[str] = None,
    device: str = "cpu",
    profile_path: Optional[str | Path] = None,
    dtype_name: str = "float16",
) -> Dict[str, Any]:
    out = Path(out_dir)
    dataset = generate_dataset(validate=True)
    features: Optional[Dict[str, torch.Tensor]] = None
    if not offline_surrogate:
        if not model_name:
            raise ValueError("model_name is required when offline_surrogate=False")
        features, tail_offset = extract_model_bus_features(
            dataset, model_name=model_name, device=device,
            profile_path=profile_path, dtype_name=dtype_name,
        )
    sensor, features, metrics = train_logic_intent_sensor(
        dataset, features=features, dim=dim, tail_offset=tail_offset,
        steps=steps, seed=seed, offline_surrogate=offline_surrogate,
    )
    pt_path = out / "sensors" / "logic_intent.pt"
    env_path = out / "sensors" / "logic_intent.artifact.json"
    envelope = sensor.save_with_envelope(pt_path, env_path)
    report = {
        "schema": "onb.logic_intent_sensor_report.v1",
        "bundle": BUNDLE_NAME,
        "host_family": HOST_FAMILY,
        "model": BASE_MODEL,
        "feature_dim": int(dim),
        "read_layer": READ_LAYER,
        "slot": TEACHER_SLOT,
        "offline_surrogate": bool(offline_surrogate),
        "qwen_model_backed": not bool(offline_surrogate),
        "thresholds": {"t_low": sensor.t_low, "t_high": sensor.t_high},
        "calibration": dict(sensor.calibration),
        "metrics": metrics,
        "artifact": {
            "pt": pt_path.relative_to(out).as_posix(),
            "envelope": env_path.relative_to(out).as_posix(),
            "sha256": envelope.get("artifact_sha256"),
        },
    }
    eval_dir = out / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "sensor_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--dim", type=int, default=FEATURE_DIM)
    parser.add_argument("--tail-offset", type=int, default=DEFAULT_TAIL_OFFSET)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-backed", action="store_true",
                        help="Extract real slot-0 S_bus hidden features from --model at layer 16.")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--dtype", default="float16")
    args = parser.parse_args(argv)
    report = build_sensor(
        out_dir=args.out_dir, dim=args.dim, tail_offset=args.tail_offset,
        steps=args.steps, seed=args.seed,
        offline_surrogate=not bool(args.model_backed),
        model_name=args.model if args.model_backed else None,
        device=args.device, profile_path=args.profile, dtype_name=args.dtype,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
