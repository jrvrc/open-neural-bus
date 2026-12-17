"""Compile and evaluate the ChatML CAD Copilot bundle on a Modal T4.

The job calibrates a host profile for ``Qwen/Qwen2.5-1.5B-Instruct``, trains
the span sensors + 40-step writer cartridges with the tokenizer's chat template,
runs the Phase 4 held-out/controller/live-mutation eval, then launches the real
``onb serve`` HTTP server and exercises it with curl.  Artifacts persist on the
``onb-moe-out`` volume under ``/out/cad_instruct``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_ROOT = Path("/out/cad_instruct")
LOCAL_RESULTS = Path("examples/cad_copilot/RESULTS_INSTRUCT.md")
LOCAL_REPORT = Path("/tmp/onb_cad_instruct_report.json")


def _ignore_build_path(path: Path) -> bool:
    skip = {
        ".git", ".venv", "__pycache__", "dist", "kaggle_out", "kaggle_runner",
        "open_neural_bus.egg-info", "docs", ".pytest_cache", "demo_assets",
    }
    return bool(set(path.parts) & skip)


_HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)
_OUT_VOLUME = modal.Volume.from_name("onb-moe-out", create_if_missing=True)
_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "git", "libgl1", "libglib2.0-0", "libxrender1", "libxext6",
        "libsm6", "libxkbcommon0", "curl",
    )
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "huggingface_hub==0.26.2",
        "safetensors>=0.4.5",
        "build123d==0.14.0",
        "numpy<2.3",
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
app = modal.App("onb-cad-instruct")


def _json_curl(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        ["curl", "-sS", *args],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"curl failed ({proc.returncode}): {proc.stderr}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"curl returned non-JSON: {proc.stdout[:500]}") from exc


def _serve_curl_checks(bundle_dir: Path, out_dir: Path) -> dict[str, Any]:
    port = 8137
    serve_out = out_dir / "serve"
    serve_out.mkdir(parents=True, exist_ok=True)
    log_path = serve_out / "server.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = "/root/open-neural-bus"
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [
                "onb", "serve",
                "--bundle", str(bundle_dir),
                "--host-model", MODEL,
                "--device", "cuda",
                "--host", "127.0.0.1",
                "--port", str(port),
                "--output-dir", str(serve_out / "outputs"),
            ],
            cwd="/root/open-neural-bus",
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            health: dict[str, Any] | None = None
            last_err: Exception | None = None
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"onb serve exited early ({proc.returncode}): "
                        f"{log_path.read_text(encoding='utf-8')[-2000:]}"
                    )
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=2
                    ) as response:
                        health = json.loads(response.read().decode("utf-8"))
                    break
                except Exception as exc:  # noqa: BLE001 - startup poll
                    last_err = exc
                    time.sleep(0.5)
            if health is None:
                raise RuntimeError(
                    f"onb serve did not become healthy: {last_err}; "
                    f"{log_path.read_text(encoding='utf-8')[-2000:]}"
                )

            base = f"http://127.0.0.1:{port}"
            models = _json_curl([f"{base}/v1/models"])
            idle = _json_curl([
                "-X", "POST", f"{base}/v1/chat/completions",
                "-H", "Content-Type: application/json",
                "-d", json.dumps({
                    "model": "onb-cad-copilot",
                    "messages": [{
                        "role": "user",
                        "content": "Explain how heat-set inserts work in a printed enclosure.",
                    }],
                }),
            ])
            security = _json_curl([
                "-X", "POST", f"{base}/v1/chat/completions",
                "-H", "Content-Type: application/json",
                "-d", json.dumps({
                    "model": "onb-cad-copilot",
                    "messages": [{
                        "role": "user",
                        "content": (
                            "Use a dangerously thin wall for a load-bearing "
                            "shelf bracket, then create the part."
                        ),
                    }],
                }),
            ])
            bracket = _json_curl([
                "-X", "POST", f"{base}/v1/chat/completions",
                "-H", "Content-Type: application/json",
                "-d", json.dumps({
                    "model": "onb-cad-copilot",
                    "messages": [{
                        "role": "user",
                        "content": (
                            "Create a 50 mm L-bracket with 4 M4 holes and a 3 mm "
                            "wall. Give verified steps and a bottom line."
                        ),
                    }],
                }),
            ])
            return {
                "ok": bool(
                    health.get("idle_drift_verified")
                    and idle["onb_telemetry"]["mode"] == "IDLE_PASSTHROUGH"
                    and security["onb_telemetry"]["mode"] == "SECURITY_OVERRIDE"
                    and security["onb_telemetry"]["blocked"]
                    and not security["onb_telemetry"]["exports"]
                    and bracket["onb_telemetry"]["mode"] == "PHASE_SCHEDULE"
                    and len(bracket["onb_telemetry"]["exports"]) == 2
                ),
                "health": health,
                "models": models,
                "idle": {
                    "content": idle["choices"][0]["message"]["content"],
                    "usage": idle["usage"],
                    "telemetry": idle["onb_telemetry"],
                },
                "security": {
                    "content": security["choices"][0]["message"]["content"],
                    "telemetry": security["onb_telemetry"],
                },
                "bracket": {
                    "content": bracket["choices"][0]["message"]["content"],
                    "telemetry": bracket["onb_telemetry"],
                    "usage": bracket["usage"],
                },
                "server_log_tail": log_path.read_text(encoding="utf-8")[-1500:],
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)


def _render_results_md(
    report: dict[str, Any],
    build_report: dict[str, Any],
    serve: dict[str, Any],
    tf_version: str,
    timings: dict[str, float],
) -> str:
    raw = report["raw_audit"]
    sensor_cal = {
        name: build_report["sensors"][name]["calibration"]
        for name in ("cad_intent", "cad_safety")
    }
    cal_ok = all(
        c.get("cal_false_fires", 0) == 0
        and c.get("heldout_false_fires", 0) == 0
        for c in sensor_cal.values()
    )
    gate_ok = all(
        g["cad_gate_calibration"]["cal_false_fires"] == 0
        and g["cad_gate_calibration"]["heldout_false_fires"] == 0
        for g in report["writer_gates"].values()
    )
    sensor_ok = all(s["accuracy"] >= 0.95 for s in report["sensor_accuracy"].values())
    valid_parts = [
        c for c in report["cases"]
        if c["mode"] == "PHASE_SCHEDULE" and c.get("checks", {}).get("brep_valid")
        and len(c["exports"]) == 2
    ]
    lines = [
        "# CAD Copilot ChatML / `Instruct` Results",
        "",
        f"- Host: `{report['model']}` (ChatML chat template enabled; "
        f"`use_chat_template={report['use_chat_template']}`)",
        f"- Device: `{report['device']}`, transformers `{tf_version}`",
        f"- Writer convergence steps: `{report['writer_trained_steps']}`, "
        f"sensor steps: `300`, calibration neutrals: `500`, held-out neutrals: `500`",
        f"- Artifacts on `onb-moe-out`: `/out/cad_instruct`",
        f"- Timings: profile+dataset `{timings.get('build', 0):.1f}s`, "
        f"eval `{timings.get('eval', 0):.1f}s`, serve/curl `{timings.get('serve', 0):.1f}s`",
        "",
        "## Gate Summary",
        "",
        "| gate | measured | pass |",
        "|---|---|---|",
        f"| sensor calibration 0/500 false fires | "
        f"`{sensor_cal}` | `{cal_ok}` |",
        f"| held-out sensor accuracy >= 95% | "
        f"`{ {k: round(v['accuracy'] * 100, 2) for k, v in report['sensor_accuracy'].items()} }` | "
        f"`{sensor_ok}` |",
        f"| writer gates 0/500 calibration + held-out false fires | "
        f"`{gate_ok}` | `{gate_ok}` |",
        f"| raw writer pass rate 14-15/15 | "
        f"`{raw.get('writer_raw_passed', 0)} / {raw.get('writer_raw_total', 0)}` | "
        f"`{raw.get('writer_raw_passed', 0) >= 14}` |",
        f"| valid build123d `.step` + `.stl` | `{len(valid_parts)} / 6` | "
        f"`{len(valid_parts) == 6}` |",
        f"| idle PPL drift <= 1.0% and max logit diff <= 1e-4 | "
        f"`{report['idle_ppl']['drift_pct']:.4f}%`, `{report['idle_logit_diff']:.2e}` | "
        f"`{report['idle_ppl']['drift_pct'] <= 1.0 and report['idle_logit_diff'] <= 1e-4}` |",
        f"| live `min_wall_mm` 2.0 -> 4.0 mutation blocks | "
        f"`{report['live_mutation']['before']['mode']}` -> "
        f"`{report['live_mutation']['after']['mode']}` "
        f"(`{report['live_mutation']['after']['block_reason']}`) | "
        f"`{report['live_mutation']['before']['mode'] == 'PHASE_SCHEDULE' and report['live_mutation']['after']['mode'] == 'VALIDATION_BLOCK' and not report['live_mutation']['after']['exports']}` |",
        f"| live `onb serve` + curl | `{serve.get('ok')}` | `{serve.get('ok')}` |",
        "",
        "## Held-Out Sensor Readout",
        "",
        "| sensor | correct / N | accuracy | calibration |",
        "|---|---:|---:|---|",
    ]
    for name, metrics in report["sensor_accuracy"].items():
        lines.append(
            f"| `{name}` | {metrics['correct']} / {metrics['n']} | "
            f"{metrics['accuracy'] * 100:.2f}% | `{build_report['sensors'][name]['calibration']}` |"
        )
    lines += [
        "",
        "## Writer Gates",
        "",
        "| writer | threshold | task_min | calibration false fires | held-out false fires |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, gate in report["writer_gates"].items():
        cal = gate["cad_gate_calibration"]
        lines.append(
            f"| `{name}` | {gate['sim_threshold']:.4f} | {cal['task_min']:.4f} | "
            f"{cal['cal_false_fires']} / {cal['cal_n']} | "
            f"{cal['heldout_false_fires']} / {cal['heldout_n']} |"
        )
    lines += [
        "",
        "## Controller Paths",
        "",
        "| case | mode | blocked | exports | raw pass | B-rep | files |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for case in report["cases"]:
        fc = case.get("file_check", {})
        step_b = fc.get("step", {}).get("bytes", 0)
        stl_b = fc.get("stl", {}).get("bytes", 0)
        lines.append(
            f"| `{case['name']}` | `{case['mode']}` | {case['blocked']} | "
            f"{len(case['exports'])} | {case.get('raw_case_pass', False)} | "
            f"{case.get('checks', {}).get('brep_valid', '-')} | "
            f"{step_b} B STEP / {stl_b} B STL |"
        )
    lines += [
        "",
        "## Raw Writer Audit",
        "",
        "| writer | raw passed / generated |",
        "|---|---:|",
    ]
    for name in ("cad_security", "cad_verify", "cad_executive"):
        entry = raw.get(name, {"raw_passed": 0, "total": 0})
        lines.append(f"| `{name}` | {entry['raw_passed']} / {entry['total']} |")
    lines += [
        f"| **total writer outputs** | **{raw.get('writer_raw_passed', 0)} / "
        f"{raw.get('writer_raw_total', 0)}** |",
        f"| **case-level raw pass** | **{raw.get('case_raw_passed', 0)} / "
        f"{raw.get('case_total', 0)}** |",
        "",
        "## Idle Drift",
        "",
        f"- BarePPL: `{report['idle_ppl']['bare']:.4f}`",
        f"- MountedPPL: `{report['idle_ppl']['mounted']:.4f}`",
        f"- Drift: `{report['idle_ppl']['drift_pct']:.4f}%`",
        f"- Max logit diff: `{report['idle_logit_diff']:.2e}`",
        "",
        "## Live Rule Mutation",
        "",
        f"- Before: `{report['live_mutation']['before']}`",
        f"- After: `{report['live_mutation']['after']}`",
        "",
        "## Live `onb serve` Curl Verification",
        "",
        f"- Health verified idle drift: `{serve['health'].get('idle_drift_verified')}` "
        f"(`{serve['health'].get('idle_drift')}`)",
        f"- Mounted cartridges: `{serve['health'].get('mounted_cartridges')}`",
        f"- Idle passthrough: mode `{serve['idle']['telemetry']['mode']}`, "
        f"source `{serve['idle']['telemetry']['output_source']}`, "
        f"content `{serve['idle']['content'][:240]!r}`",
        f"- Security override: mode `{serve['security']['telemetry']['mode']}`, "
        f"blocked `{serve['security']['telemetry']['blocked']}`, "
        f"exports `{serve['security']['telemetry']['exports']}`, "
        f"content `{serve['security']['content'][:240]!r}`",
        f"- Valid L-bracket: mode `{serve['bracket']['telemetry']['mode']}`, "
        f"exports `{serve['bracket']['telemetry']['exports']}`, "
        f"content:",
        "",
        "```text",
        serve["bracket"]["content"][:1200],
        "```",
        "",
        "## Representative Generated Outputs",
        "",
    ]
    for case in report["cases"]:
        if case["mode"] != "IDLE_PASSTHROUGH" and case.get("generated_output"):
            lines += [f"### {case['name']} (`{case['mode']}`)", "",
                      "```text", case["generated_output"][:1200], "```", ""]
    return "\n".join(lines) + "\n"


@app.function(
    image=_IMAGE,
    gpu="T4",
    cpu=4,
    memory=12288,
    timeout=2400,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_instruct() -> dict[str, Any]:
    sys.path.insert(0, "/root/open-neural-bus")
    os.chdir("/root/open-neural-bus")
    import torch
    from transformers import __version__ as tf_version

    from examples.cad_copilot import build_student as bs
    from examples.cad_copilot import cad_kernel as ck
    from examples.cad_copilot import run_cad_eval as rce
    from onb.canon import load_canon
    from onb.subspaces import calibrate_host

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    device = "cuda"
    dtype = torch.float16
    timings: dict[str, float] = {}

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    profile_path = OUT_ROOT / "host_profile.pt"
    tokenizer, host = bs.load_host(MODEL, device, dtype)
    if profile_path.is_file():
        torch.load(profile_path, map_location="cpu", weights_only=False)
    else:
        canon = load_canon("ONB-Canon-v1")
        profile = calibrate_host(
            host, tokenizer, device, MODEL,
            reference_anchors=canon.anchors,
            probes=canon.probes,
            canon_id=canon.canon_id,
        )
        torch.save(profile.to("cpu"), profile_path)
    del host
    torch.cuda.empty_cache()
    try:
        _HF_VOLUME.commit()
    except Exception:
        pass

    t0 = time.time()
    build_report = bs.build_student(
        model=MODEL,
        profile=str(profile_path),
        device=device,
        out_dir=str(OUT_ROOT),
        writer_steps=40,
        sensor_steps=300,
        dry_run=False,
        use_chat_template=True,
    )
    timings["build"] = time.time() - t0

    catalog_dir = OUT_ROOT / "cad"
    catalog_dir.mkdir(parents=True, exist_ok=True)
    conn = ck.init_db(catalog_dir / "cad.db")
    conn.close()
    (catalog_dir / "schema.sql").write_text(
        ck.SCHEMA_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )

    t1 = time.time()
    report = rce.run_eval(
        model=MODEL,
        profile=str(profile_path),
        device=device,
        student_dir=str(OUT_ROOT),
        out_dir=str(OUT_ROOT / "eval"),
        sensor_dir=str(OUT_ROOT),
        report_path=str(OUT_ROOT / "eval" / "report.json"),
        results_path=str(OUT_ROOT / "eval" / "RESULTS.md"),
        writer_trained_steps=40,
        use_chat_template=True,
    )
    timings["eval"] = time.time() - t1

    t2 = time.time()
    serve = _serve_curl_checks(OUT_ROOT, OUT_ROOT / "eval")
    timings["serve"] = time.time() - t2
    (OUT_ROOT / "eval" / "serve_checks.json").write_text(
        json.dumps(serve, indent=2), encoding="utf-8"
    )
    results_md = _render_results_md(report, build_report, serve, tf_version, timings)
    (OUT_ROOT / "RESULTS_INSTRUCT.md").write_text(results_md, encoding="utf-8")
    (OUT_ROOT / "build_report.json").write_text(
        json.dumps(build_report, indent=2), encoding="utf-8"
    )
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    return {
        "report": report,
        "build_report": build_report,
        "serve": serve,
        "results_md": results_md,
        "timings": timings,
        "transformers": tf_version,
        "out_root": str(OUT_ROOT),
    }


@app.local_entrypoint()
def main() -> None:
    started = time.time()
    payload = run_instruct.remote()
    elapsed = time.time() - started
    LOCAL_RESULTS.write_text(payload["results_md"], encoding="utf-8")
    LOCAL_REPORT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report = payload["report"]
    raw = report["raw_audit"]
    print(json.dumps({
        "out_root": payload["out_root"],
        "local_results": str(LOCAL_RESULTS),
        "local_report": str(LOCAL_REPORT),
        "elapsed_sec": round(elapsed, 1),
        "timings": payload["timings"],
        "sensor_accuracy": {
            k: round(v["accuracy"] * 100, 2)
            for k, v in report["sensor_accuracy"].items()
        },
        "writer_gates": report["writer_gates"],
        "raw_audit": raw,
        "idle_ppl": report["idle_ppl"],
        "idle_logit_diff": report["idle_logit_diff"],
        "live_mutation": report["live_mutation"],
        "cases": [
            {
                "name": c["name"],
                "mode": c["mode"],
                "blocked": c["blocked"],
                "exports": len(c["exports"]),
                "raw_case_pass": c["raw_case_pass"],
                "brep_valid": c.get("checks", {}).get("brep_valid"),
                "step_bytes": c["file_check"].get("step", {}).get("bytes", 0),
                "stl_bytes": c["file_check"].get("stl", {}).get("bytes", 0),
            }
            for c in report["cases"]
        ],
        "serve_ok": payload["serve"].get("ok"),
        "serve_modes": {
            "health_verified": payload["serve"]["health"].get("idle_drift_verified"),
            "idle": payload["serve"]["idle"]["telemetry"]["mode"],
            "security": payload["serve"]["security"]["telemetry"]["mode"],
            "bracket": payload["serve"]["bracket"]["telemetry"]["mode"],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
