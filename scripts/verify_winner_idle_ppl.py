#!/usr/bin/env python3
"""End-to-end compile + idle-PPL verification for the sweep winner (CPU only).

Reads the winning configuration from
``examples/semantic_audit/cad_intent_recalibration_sweep.json``, extracts
layer-specific features on the frozen local model, rebuilds the real
``SpanSensorBuild`` artifact (key, head, gate threshold) for that layer and
pooling mode, verifies its scores match the cached sweep scores, saves/reloads
it, and checks idle PPL drift with the sensor loaded.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cad_intent_recalibration_sweep import _forward_batches  # noqa: E402
from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.cad_copilot import dataset_gen as dg  # noqa: E402
from onb.anchors import PPL_EVAL_TEXTS  # noqa: E402
from onb.sensors import PrefillSensor  # noqa: E402

SWEEP_JSON = ROOT / "examples" / "semantic_audit" / "cad_intent_recalibration_sweep.json"
SCORE_CACHE = Path("/tmp/opencode/cad_intent_sweep_scores.pt")
EVAL_JSON = ROOT / "examples" / "semantic_audit" / "cad_intent_eval.json"


@torch.no_grad()
def idle_ppl(model: Any, tokenizer: Any, device: str) -> tuple[float, list[float]]:
    model.eval()
    losses: list[float] = []
    for txt in PPL_EVAL_TEXTS:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        loss = model(**enc, labels=enc.input_ids).loss.item()
        losses.append(float(loss))
    return math.exp(sum(losses) / len(losses)), losses


def main() -> int:
    sweep = json.loads(SWEEP_JSON.read_text(encoding="utf-8"))
    winner = sweep["winner"]
    representation = str(winner["representation"])
    pool_mode = str(winner["pool_mode"])
    layer = int(representation.replace("L", ""))
    strategy = "quantile_fpr"
    result = sweep["sweep"][winner["key"]][strategy]
    threshold = float(result["threshold"])
    calibration = dict(result["calibration"])

    bundle = dg.generate_dataset()
    active_train = [ex for ex in bundle.intent_train if ex.label != "NONE"]
    labels = tuple(sorted({ex.label for ex in active_train}))
    eval_items = json.loads(EVAL_JSON.read_text(encoding="utf-8"))["items"]
    eval_texts = [item["text"] for item in eval_items]

    tokenizer, model = bs.load_host("Qwen/Qwen2.5-1.5B-Instruct", "cpu", torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    tail_offset = bs.user_turn_tail_offset(
        tokenizer, active_train[0].text, use_chat_template=True
    )
    print(f"[verify] winner={winner['key']} mode={pool_mode} layer={layer} "
          f"strategy={strategy} threshold={threshold:.6f} tail_offset={tail_offset}",
          flush=True)

    # Extract only the winning layer's last-user-token vectors for active train
    # and frozen eval prompts; this is enough to rebuild the real gate key and
    # verify the persisted sensor scores.
    pooled: dict[str, torch.Tensor] = {}

    def callback(prompt: str, hidden: dict[int, torch.Tensor]) -> None:
        h = hidden[layer].float()
        idx = max(0, h.shape[0] - 1 - tail_offset)
        pooled[prompt] = h[idx].clone()

    prompts = [ex.text for ex in active_train] + eval_texts
    _forward_batches(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        device="cpu",
        batch_size=8,
        callback=callback,
    )

    Xtr = torch.stack([pooled[ex.text] for ex in active_train])
    key = F.normalize(Xtr.mean(0), dim=-1)
    ytr = torch.tensor([labels.index(ex.label) for ex in active_train], dtype=torch.long)
    null = torch.zeros((1, Xtr.shape[-1]), dtype=torch.float32)
    head = PrefillSensor.fit(
        Xtr, ytr, null, labels=list(labels), slot=pool_mode,
        gate_X=Xtr, gate_null=null, steps=300, seed=0,
    )
    sensor = bs.SpanSensorBuild(
        name="cad_intent_winner",
        active_labels=labels,
        closed_label="NONE",
        span_mode="last_user_token",
        key=key.cpu(),
        head=head,
        threshold=threshold,
        calibration=calibration,
        metrics={"verify_prompts": len(prompts)},
        contextual_tail_offset=int(tail_offset),
        contextual_k=1,
    )
    artifact = Path("/tmp/opencode/cad_intent_winner_L22_sensor.pt")
    sensor.save(artifact)
    loaded = bs.SpanSensorBuild.load(artifact)

    cache = torch.load(str(SCORE_CACHE), map_location="cpu", weights_only=False)
    cached_scores = cache["scores"][representation][pool_mode]
    diffs = []
    pred_matches = 0
    for item in eval_items:
        score = loaded.score(pooled[item["text"]], ())
        diffs.append(abs(score - cached_scores[item["text"]]))
        fired = score > loaded.threshold
        pred_matches += int(fired == bool(item["expected_fire"]))
    max_diff = max(diffs)
    print(f"[verify] reloaded_sensor_score_max_abs_diff={max_diff:.3e} "
          f"threshold={loaded.threshold:.6f} eval_correct={pred_matches}/{len(eval_items)}",
          flush=True)
    if max_diff > 1e-4:
        raise RuntimeError(f"sensor score mismatch vs cached sweep: {max_diff}")

    print("[verify] measuring bare idle PPL ...", flush=True)
    ppl_bare, losses_bare = idle_ppl(model, tokenizer, "cpu")
    print("[verify] measuring mounted idle PPL with loaded sensor ...", flush=True)
    mounted_sensor = loaded
    ppl_mounted, losses_mounted = idle_ppl(model, tokenizer, "cpu")
    max_loss_diff = max(abs(a - b) for a, b in zip(losses_bare, losses_mounted))
    drift_pct = abs(ppl_mounted - ppl_bare) / ppl_bare * 100.0
    print(
        f"[verify] bare={ppl_bare:.6f} mounted={ppl_mounted:.6f} "
        f"drift={drift_pct:.6f}% max_loss_diff={max_loss_diff:.3e} "
        f"sensor_loaded={mounted_sensor.name}",
        flush=True,
    )
    if drift_pct != 0.0 or max_loss_diff != 0.0 or ppl_bare != ppl_mounted:
        raise RuntimeError(
            f"idle PPL drift not zero: bare={ppl_bare} mounted={ppl_mounted} "
            f"max_loss_diff={max_loss_diff}"
        )
    out = {
        "winner": winner,
        "layer": layer,
        "span_mode": "last_user_token",
        "calibration_strategy": strategy,
        "threshold": loaded.threshold,
        "score_max_abs_diff_vs_sweep": max_diff,
        "eval_correct": pred_matches,
        "eval_n": len(eval_items),
        "idle_ppl": {
            "bare_ppl": ppl_bare,
            "mounted_ppl": ppl_mounted,
            "drift_pct": drift_pct,
            "max_loss_diff": max_loss_diff,
            "bare_losses": losses_bare,
            "mounted_losses": losses_mounted,
        },
    }
    out_path = ROOT / "examples" / "semantic_audit" / "cad_intent_winner_ppl_verify.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[verify] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
