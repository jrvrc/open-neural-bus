"""Deterministic subprocess bridge to the installed ``graph2ros`` CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


class RunnerError(RuntimeError):
    """Raised when a graph2ros CLI invocation cannot be executed."""


def _run_cli(args: Sequence[str], *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "graph2ros.cli", *[str(a) for a in args]]
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except FileNotFoundError as exc:  # pragma: no cover - environment guard
        raise RunnerError(
            "graph2ros is not installed in this Python environment; "
            "run `pip install graph2ros`"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RunnerError(f"graph2ros CLI timed out after {timeout}s: {' '.join(cmd)}") from exc


def _parse_json_stdout(proc: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    text = (proc.stdout or "").strip()
    if not text:
        return {}
    try:
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else {"value": payload}
    except json.JSONDecodeError:
        # Sometimes typer writes other lines; find the first JSON object.
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                payload = json.loads(text[start : end + 1])
                return payload if isinstance(payload, dict) else {"value": payload}
            except json.JSONDecodeError:
                pass
        return {}


def validate_dot(
    dot_path: str | Path,
    catalog_path: str | Path,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    args = [
        "validate",
        str(dot_path),
        "--catalog",
        str(catalog_path),
        "--json",
    ]
    if strict:
        args.append("--strict")
    proc = _run_cli(args)
    payload = _parse_json_stdout(proc)
    valid = bool(payload.get("valid", proc.returncode == 0)) and proc.returncode == 0
    errors = list(payload.get("errors") or [])
    warnings = list(payload.get("warnings") or [])
    if not valid and not errors and proc.stderr.strip():
        errors.append({"code": "cli_error", "message": proc.stderr.strip()})
    return {
        "valid": valid,
        "ok": valid,
        "errors": errors,
        "warnings": warnings,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "strict": bool(strict),
    }


def build_artifacts(
    dot_path: str | Path,
    out_dir: str | Path,
    catalog_path: str | Path,
    *,
    strict: bool = True,
    ros_pkg: Optional[str] = None,
    gz_bridge: bool = False,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    args = [
        "build",
        str(dot_path),
        "--out",
        str(out_path),
        "--catalog",
        str(catalog_path),
    ]
    if strict:
        args.append("--strict")
    if ros_pkg:
        args.extend(["--ros-pkg", str(ros_pkg)])
    if gz_bridge:
        args.append("--gz-bridge")
    proc = _run_cli(args)
    manifest_rel = "config/robot_manifest.json" if ros_pkg else "robot_manifest.json"
    manifest_path = out_path / manifest_rel
    files = sorted(
        p.relative_to(out_path).as_posix()
        for p in out_path.rglob("*")
        if p.is_file()
    )
    ok = proc.returncode == 0 and manifest_path.is_file()
    return {
        "ok": ok,
        "valid": ok,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "out_dir": str(out_path),
        "manifest_path": str(manifest_path),
        "manifest_relative": manifest_rel,
        "files": files,
        "errors": []
        if ok
        else [{"code": "build_failed", "message": (proc.stderr or proc.stdout or "").strip()}],
    }


def diff_graphs(
    current_path: str | Path,
    desired_path: str | Path,
    catalog_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = _run_cli(
        [
            "diff",
            str(current_path),
            str(desired_path),
            "--catalog",
            str(catalog_path),
            "--output",
            str(out),
        ]
    )
    plan: dict[str, Any] = {}
    if out.is_file():
        try:
            plan = json.loads(out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            plan = {}
    actions = list(plan.get("actions") or []) if isinstance(plan, Mapping) else []
    return {
        "ok": bool(proc.returncode == 0 and out.is_file()),
        "valid": bool(proc.returncode == 0 and out.is_file()),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "plan_path": str(out),
        "plan": plan,
        "actions": actions,
        "action_types": [str(a.get("type")) for a in actions if isinstance(a, Mapping)],
        "phase_count": len(actions),
    }


def import_urdf(
    urdf_path: str | Path,
    out_dot: str | Path,
    *,
    name: Optional[str] = None,
    rankdir: str = "TB",
) -> dict[str, Any]:
    out = Path(out_dot)
    out.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "import-urdf",
        str(urdf_path),
        "--out",
        str(out),
        "--rankdir",
        rankdir,
    ]
    if name:
        args.extend(["--name", name])
    proc = _run_cli(args)
    return {
        "ok": bool(proc.returncode == 0 and out.is_file()),
        "valid": bool(proc.returncode == 0 and out.is_file()),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "dot_path": str(out),
    }


def render_svg(dot_path: str | Path, out_svg: str | Path) -> dict[str, Any]:
    out = Path(out_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = _run_cli(["render", str(dot_path), "--out", str(out)])
    return {
        "ok": bool(proc.returncode == 0 and out.is_file()),
        "valid": bool(proc.returncode == 0 and out.is_file()),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "svg_path": str(out),
    }
