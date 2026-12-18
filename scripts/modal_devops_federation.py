"""Run the five-turn DevOps federation evaluation on a Modal T4.

The job mounts both published Hugging Face bundles—CAD Copilot (Bundle 1) and
DevOps Tools (Bundle 2)—on one frozen ``Qwen/Qwen2.5-1.5B-Instruct`` host,
executes the deterministic five-turn workstation federation eval, and reports
acceptance checks, sensor metrics, idle drift, and bundle sizes.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_ROOT = Path("/out/devops_federation")
LOCAL_REPORT = Path("examples/devops_tools/federation_report.json")
LOCAL_RESULTS = Path("examples/devops_tools/RESULTS_FEDERATION.md")


def _ignore_build_path(path: Path) -> bool:
    skip = {
        ".git", ".venv", "__pycache__", "kaggle_out", "kaggle_runner",
        "open_neural_bus.egg-info", "docs", ".pytest_cache", "demo_assets",
    }
    return bool(set(path.parts) & skip)


_HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)
_OUT_VOLUME = modal.Volume.from_name("onb-moe-out", create_if_missing=True)
_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "git", "libgl1", "libglib2.0-0", "libxrender1", "libxext6",
        "libsm6", "libxkbcommon0", "graphviz", "curl",
    )
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "huggingface_hub==0.26.2",
        "safetensors>=0.4.5",
        "build123d==0.14.0",
        "numpy<2.3",
        "pyyaml>=6.0",
        "pint>=0.23",
        "sympy>=1.12",
        "graphviz>=0.20",
        "fastapi>=0.110.0",
        "uvicorn>=0.27.0",
        "httpx>=0.27.0",
    )
    .env({
        "PYTHONPATH": (
            "/root/open-neural-bus:"
            "/root/open-neural-bus/examples/cad_copilot"
        ),
    })
    .add_local_dir(
        str(Path(__file__).resolve().parents[1]),
        remote_path="/root/open-neural-bus",
        copy=True,
        ignore=_ignore_build_path,
    )
    .run_commands("pip install --no-deps -e /root/open-neural-bus")
)
app = modal.App("onb-devops-federation")


def _setup() -> tuple[Any, Any]:
    sys.path.insert(0, "/root/open-neural-bus")
    os.chdir("/root/open-neural-bus")
    from examples.devops_tools import demo_federation as df

    return df, Path("/root/open-neural-bus")


@app.function(
    image=_IMAGE,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def diagnose() -> dict[str, Any]:
    import torch

    df, root = _setup()
    fed = df.load_federation_runtime(
        model=MODEL, device="cuda", bundle2_root=None,
    )
    try:
        prompts = [t.prompt for t in df.TURNS]
        runtime = fed.runtime
        saved_mode, saved_latch = runtime.mode, runtime.write_latch
        runtime.mode = "off"
        runtime.write_latch = set()
        try:
            from examples.cad_copilot import build_student as bs

            bus = bs.cache_s_read_bus(
                runtime, prompts, use_chat_template=fed.use_chat_template
            )
        finally:
            runtime.mode, runtime.write_latch = saved_mode, saved_latch

        rows = []
        for turn in df.TURNS:
            feature = bus[turn.prompt]
            with_fallback = df.signals_from_features(
                turn.prompt, feature, fed.sensors, fed.tokenizer,
                use_chat_template=fed.use_chat_template,
                allow_full_prompt_fallback=True,
            )
            strict = df.signals_from_features(
                turn.prompt, feature, fed.sensors, fed.tokenizer,
                use_chat_template=fed.use_chat_template,
                allow_full_prompt_fallback=False,
            )
            rows.append({
                "slug": turn.slug,
                "prompt": turn.prompt,
                "known_spans": {
                    task: df._find_known_trigger_span(turn.prompt, task)
                    for task in ("cad_intent", "cad_safety", "tools_intent", "tools_safety")
                },
                "with_fallback": with_fallback.to_dict(),
                "strict": strict.to_dict(),
            })
        idle_gates = df._natural_idle_gate_count(runtime, df.TURNS[4].prompt)
        ppl = __import__(
            "examples.cad_copilot.run_cad_eval", fromlist=["_ppl_drift"]
        )._ppl_drift(runtime)
        return {
            "model": MODEL,
            "bundle1": str(fed.bundle1_root),
            "bundle2": str(fed.bundle2_root),
            "rows": rows,
            "idle_gates": idle_gates,
            "ppl": ppl,
        }
    finally:
        fed.close()


@app.function(
    image=_IMAGE,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_eval() -> dict[str, Any]:
    df, root = _setup()
    started = time.time()
    report_path = OUT_ROOT / "federation_report.json"
    results_path = OUT_ROOT / "RESULTS_FEDERATION.md"
    report = df.run_federation_eval(
        model=MODEL,
        device="cuda",
        bundle1_root=None,
        bundle2_root=None,
        out_dir=OUT_ROOT / "eval",
        report_path=report_path,
        results_path=results_path,
    )
    elapsed = round(time.time() - started, 2)
    report["modal_elapsed_sec"] = elapsed
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    try:
        _HF_VOLUME.commit()
    except Exception:
        pass
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    return {
        "report": report,
        "results_md": results_path.read_text(encoding="utf-8"),
        "elapsed_sec": elapsed,
        "report_path": str(report_path),
    }


@app.local_entrypoint()
def main() -> None:
    mode = os.environ.get("ONB_FED_MODE", "eval")
    if mode == "diagnose":
        result = diagnose.remote()
        p = Path("/tmp/onb_fed_diagnose.json")
        p.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return
    result = run_eval.remote()
    LOCAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_REPORT.write_text(json.dumps(result["report"], indent=2), encoding="utf-8")
    LOCAL_RESULTS.write_text(result["results_md"], encoding="utf-8")
    print(json.dumps({
        "status": result["report"].get("status"),
        "acceptance": result["report"].get("acceptance"),
        "idle": result["report"].get("idle"),
        "elapsed_sec": result.get("elapsed_sec"),
        "report_path": result.get("report_path"),
    }, indent=2))


if __name__ == "__main__":
    main()
