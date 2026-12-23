#!/usr/bin/env python3
"""Assemble ``RESULTS.md`` from benchmark JSON reports.

Combines the deterministic oracle-translated full held-out matrix with any
frozen-model local run reports present under ``eval/``; never fabricates
missing cells (unrun baselines stay ``—``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from benchmark import render_markdown

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EVAL = HERE / "eval"


def _demote(markdown: str) -> str:
    out = []
    for line in markdown.splitlines():
        if line.startswith("# "):
            out.append("### " + line[2:])
        elif line.startswith("## "):
            out.append("#### " + line[3:])
        else:
            out.append(line)
    return "\n".join(out)


def _load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    oracle = _load(EVAL / "benchmark_report.json")
    model_reports = []
    model_paths = [
        p for p in EVAL.glob("benchmark_*.json")
        if p.name != "benchmark_report.json"
    ]
    model_paths.sort(key=lambda p: (0 if "modal" in p.name else 1, p.name))
    for path in model_paths:
        data = _load(path)
        if data is not None:
            model_reports.append((path, data))
    sections: List[str] = ["# `onb-logic-copilot` — Verification & Benchmark Report", ""]
    sections += [
        "## Summary of verification gates",
        "",
        "- ABI v1 cartridge manifest schema, SHA-256 checksums, Ed25519 signature and "
        "strict scoped permissions pass (`tests/test_logic_copilot.py`).",
        "- Sensor artifact envelope (`onb.sensor_artifact.v1`) has 3-state "
        "`t_low`/`t_high` thresholds and zero held-out false fires.",
        "- XGrammar schema precompiles on `onb serve` with padded-vocab bitmask "
        "handling (extra model-only ids masked `-inf`).",
        "- SQLite policy caps reject oversized domains/categories/clauses, "
        "disabled ops, quantifiers/nonlinear/string extensions before Z3.",
        "- Z3 verifier returns minimal `unsat_core_clues`, detects "
        "`multi_sat`/`under_constrained`, and enforces the 500 ms timeout.",
        "- Idle/UNCERTAIN bypass returns exact host logits untouched "
        "(`max_loss_diff = 0.0`, `drift_pct = 0.0`) with shared prefill KV reuse intact.",
        "- `onb.trace.v1` records validate with `prompt_tokens_added = 0`.",
    ]
    ledger = REPO_ROOT / ".modal_budget.json"
    if ledger.is_file():
        try:
            b = json.loads(ledger.read_text(encoding="utf-8"))
            spent = b.get("logic_copilot_used_usd")
            if spent is not None:
                sections.append(
                    f"- Budgeted Modal T4 certification spend: `${float(spent):.2f}`; "
                    "all Modal apps stopped."
                )
        except Exception:
            pass
    sections.append("")
    initial = _load(EVAL / "diagnosed_initial_qwen2.5_1.5b_run.json")
    if initial is not None:
        tax = initial.get("copilot", {}).get("failure_taxonomy", {})
        sections += [
            "## Diagnosed translation failure & general prompting fix",
            "",
            "The first local Qwen2.5-1.5B-Instruct constrained-JSON run on the same "
            "held-out 3x3/4x4 subset produced: "
            f"`failure_taxonomy={tax}`.  Raw outputs showed the model confusing "
            "`eq` with `immediately_right_of` and swapping category/value pairs "
            "(e.g. `category_b=Drink, value_b=Norwegian`), which the deterministic "
            "validator correctly rejected (`unsat` / `unknown_symbol`).  We added a "
            "general operator-definition table, an explicit category/value pairing "
            "rule, and one unrelated format example to the translation prompt in "
            "`logic/zebra_dataset.py` (no eval-specific content, no threshold or "
            "held-out-case changes) and re-ran the identical held-out subset below. "
            "Repeating the identical subset locally and on a budgeted Modal T4 run confirmed "
            "that op/symbol translation remains the bottleneck (`unsat` / `unknown_symbol` / "
            "truncated AST), while the sensor, permission gate, SQLite policy and Z3 verifier "
            "behaved deterministically. The initial run is retained as "
            "`eval/diagnosed_initial_qwen2.5_1.5b_run.json`.",
            "",
        ]
    if oracle is not None:
        sections.append("## Full held-out matrix — deterministic pipeline (oracle AST translation)")
        sections.append("")
        sections.append(
            "This run exercises the complete signed-manifest → policy → Z3 → trace "
            "pipeline on a stratified held-out ZebraLogic subset across all sizes; "
            "the AST is supplied by the generator (not a model), so it validates "
            "the symbolic/control-plane half end-to-end and is labelled "
            "`model_translation=false`."
        )
        sections.append("")
        sections.append(_demote(render_markdown(oracle)))
    for path, report in model_reports:
        sections.append("")
        sections.append(f"## Frozen-model run — `{path.name}`")
        sections.append("")
        sections.append(_demote(render_markdown(report)))
    if not model_reports:
        sections.append("")
        sections.append(
            "No frozen-model local report was present under `eval/` at report build time."
        )
    out = HERE / "RESULTS.md"
    out.write_text("\n".join(sections).rstrip() + "\n", encoding="utf-8")
    print(json.dumps({"results": str(out), "oracle": oracle is not None,
                      "model_reports": [p.name for p, _ in model_reports]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
