"""Command-line interface for graph2ros."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError as PydanticValidationError

from . import __version__
from .catalog import DeviceCatalog, load_catalog, resolve_graph
from .diff import diff_graphs
from .dot_loader import load_dot, render_svg
from .errors import Graph2RosError
from .generator import generate_artifacts
from .ir import RobotGraphIR
from .urdf_importer import import_urdf
from .validator import ValidationReport, validate_graph

app = typer.Typer(
    name="graph2ros",
    help="Compile Graphviz DOT robot descriptions into validated ROS 2 artifacts.",
    no_args_is_help=True,
    add_completion=False,
)


def _fail(message: str) -> None:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"graph2ros {__version__}")
        raise typer.Exit()


@app.callback()
def _main_callback(
    version_option: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the graph2ros version and exit.",
        ),
    ] = False,
) -> None:
    """Compile Graphviz DOT robot descriptions into validated ROS 2 artifacts."""


def _report_to_dict(report: ValidationReport) -> dict[str, object]:
    return {
        "valid": report.valid,
        "errors": [
            {
                "code": issue.code,
                "message": issue.message,
                "node": issue.node,
                "edge": issue.edge,
            }
            for issue in report.errors
        ],
        "warnings": [
            {
                "code": issue.code,
                "message": issue.message,
                "node": issue.node,
                "edge": issue.edge,
            }
            for issue in report.warnings
        ],
    }


@app.command("validate")
def validate_command(
    dot_file: Annotated[Path, typer.Argument(help="Input .dot/.gv robot graph file")],
    catalog: Annotated[
        Path | None,
        typer.Option("--catalog", "-c", help="Optional user catalog YAML merged over built-in"),
    ] = None,
    allow_unknown_kinds: Annotated[
        bool,
        typer.Option(
            "--allow-unknown-kinds",
            help="Permit node kinds not present in the Device Catalog",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit validation report as JSON"),
    ] = False,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Treat validation warnings as errors"),
    ] = False,
) -> None:
    """Validate a DOT robot graph against the Device Catalog."""
    try:
        device_catalog = load_catalog(catalog)
        raw = load_dot(dot_file)
        graph = resolve_graph(raw, device_catalog)
        report = validate_graph(
            graph,
            catalog=device_catalog,
            allow_unknown_kinds=allow_unknown_kinds,
        )
    except Graph2RosError as exc:
        _fail(str(exc))
        return

    failed = not report.valid or (strict and bool(report.warnings))
    if json_output:
        payload = _report_to_dict(report)
        payload["valid"] = not failed
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
    elif not failed:
        typer.echo(
            f"Valid: {graph.name} ({len(graph.nodes)} nodes, {len(graph.edges)} edges)"
        )
        for warning in report.warnings:
            typer.echo(str(warning), err=True)
    else:
        for issue in report.errors:
            typer.echo(str(issue), err=True)
        for warning in report.warnings:
            typer.echo(str(warning), err=True)
        if report.valid and strict:
            typer.echo("Error: validation warnings treated as errors (--strict)", err=True)
    if failed:
        raise typer.Exit(code=1)


@app.command("build")
def build_command(
    dot_file: Annotated[Path, typer.Argument(help="Input .dot/.gv robot graph file")],
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output directory for generated ROS 2 artifacts"),
    ],
    catalog: Annotated[
        Path | None,
        typer.Option("--catalog", "-c", help="Optional user catalog YAML merged over built-in"),
    ] = None,
    allow_unknown_kinds: Annotated[
        bool,
        typer.Option(
            "--allow-unknown-kinds",
            help="Permit node kinds not present in the Device Catalog",
        ),
    ] = False,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Treat validation warnings as errors"),
    ] = False,
    ros_pkg: Annotated[
        str | None,
        typer.Option(
            "--ros-pkg",
            metavar="PKG_NAME",
            help="Emit a ready-to-colcon-build ament_cmake ROS 2 package scaffold",
        ),
    ] = None,
    gz_bridge: Annotated[
        bool,
        typer.Option(
            "--gz-bridge",
            help="Generate a ros_gz_bridge YAML config for Gazebo Sim",
        ),
    ] = False,
) -> None:
    """Validate a DOT graph and generate static ROS 2 artifacts."""
    try:
        device_catalog = load_catalog(catalog)
        raw = load_dot(dot_file)
        graph = resolve_graph(raw, device_catalog)
        report = validate_graph(
            graph,
            catalog=device_catalog,
            allow_unknown_kinds=allow_unknown_kinds,
        )
        if not report.valid or (strict and report.warnings):
            for issue in report.errors:
                typer.echo(str(issue), err=True)
            for warning in report.warnings:
                typer.echo(str(warning), err=True)
            if report.valid and strict:
                typer.echo(
                    "Error: validation warnings treated as errors (--strict)", err=True
                )
            raise typer.Exit(code=1)
        result = generate_artifacts(
            graph, out, ros_pkg=ros_pkg, gz_bridge=gz_bridge
        )
    except Graph2RosError as exc:
        _fail(str(exc))
        return
    for generation_warning in result.warnings:
        typer.echo(f"Warning: {generation_warning}", err=True)
    typer.echo(
        f"Built {graph.name}: {len(result.files)} files written to {result.output_dir}"
    )


def _load_graph_input(
    path: Path,
    *,
    catalog: DeviceCatalog,
    allow_unknown_kinds: bool,
    role: str,
) -> RobotGraphIR:
    """Load a DOT file or a manifest JSON file into a validated RobotGraphIR."""
    suffix = path.suffix.lower()
    if suffix in {".dot", ".gv"}:
        raw = load_dot(path)
        graph = resolve_graph(raw, catalog)
    elif suffix == ".json":
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise Graph2RosError(f"Unable to read {role} manifest {path}: {exc}") from exc
        try:
            graph = RobotGraphIR.model_validate_json(text)
        except PydanticValidationError as exc:
            raise Graph2RosError(f"Invalid {role} manifest {path}: {exc}") from exc
    else:
        raise Graph2RosError(
            f"Unsupported {role} input {path}: expected .dot/.gv or .json manifest"
        )
    report = validate_graph(
        graph,
        catalog=catalog,
        allow_unknown_kinds=allow_unknown_kinds,
    )
    if not report.valid:
        details = "\n".join(str(issue) for issue in report.errors)
        raise Graph2RosError(f"Invalid {role} graph {path}:\n{details}")
    return graph


@app.command("diff")
def diff_command(
    current_file: Annotated[
        Path,
        typer.Argument(help="Current snapshot: robot_manifest.json (or .dot/.gv)"),
    ],
    desired_file: Annotated[
        Path,
        typer.Argument(help="Desired snapshot: .dot/.gv or robot_manifest.json"),
    ],
    catalog: Annotated[
        Path | None,
        typer.Option("--catalog", "-c", help="Optional user catalog YAML merged over built-in"),
    ] = None,
    allow_unknown_kinds: Annotated[
        bool,
        typer.Option(
            "--allow-unknown-kinds",
            help="Permit node kinds not present in the Device Catalog",
        ),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write the reconcile plan JSON to this file"),
    ] = None,
) -> None:
    """Compute a typed ReconcilePlan between two robot snapshots."""
    try:
        device_catalog = load_catalog(catalog)
        current = _load_graph_input(
            current_file,
            catalog=device_catalog,
            allow_unknown_kinds=allow_unknown_kinds,
            role="current",
        )
        desired = _load_graph_input(
            desired_file,
            catalog=device_catalog,
            allow_unknown_kinds=allow_unknown_kinds,
            role="desired",
        )
        plan = diff_graphs(current, desired)
    except Graph2RosError as exc:
        _fail(str(exc))
        return
    payload = json.dumps(plan.model_dump(mode="json"), indent=2, sort_keys=True)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
        typer.echo(f"Wrote reconcile plan ({len(plan.actions)} actions) to {output}")
    else:
        typer.echo(payload)


@app.command("import-urdf")
def import_urdf_command(
    input_file: Annotated[
        Path, typer.Argument(help="Input .urdf or .urdf.xacro robot description")
    ],
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output .dot file path"),
    ],
    name: Annotated[
        str | None,
        typer.Option("--name", help="Override robot/DOT graph name"),
    ] = None,
    rankdir: Annotated[
        str | None,
        typer.Option("--rankdir", help="Graphviz rank direction: LR or TB"),
    ] = None,
) -> None:
    """Import a URDF or Xacro description into a readable graph2ros DOT file."""
    try:
        result = import_urdf(input_file, out, name=name, rankdir=rankdir)
    except Graph2RosError as exc:
        _fail(str(exc))
        return
    typer.echo(
        f"Imported {result.robot_name}: {result.link_count} links, "
        f"{result.joint_count} joints -> {result.output_path} "
        f"(rankdir={result.rankdir})"
    )


@app.command("render")
def render_command(
    dot_file: Annotated[Path, typer.Argument(help="Input .dot/.gv robot graph file")],
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output SVG file path"),
    ],
) -> None:
    """Render a DOT graph to SVG using the external Graphviz CLI."""
    try:
        svg_path = render_svg(dot_file, out)
    except Graph2RosError as exc:
        _fail(str(exc))
        return
    typer.echo(f"Rendered {dot_file} -> {svg_path}")


@app.command("schema")
def schema_command(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write JSON Schema to this file instead of stdout"),
    ] = None,
) -> None:
    """Print the RobotGraphIR JSON Schema."""
    schema = RobotGraphIR.model_json_schema()
    text = json.dumps(schema, indent=2, sort_keys=True)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
        typer.echo(f"Wrote schema to {output}")
    else:
        typer.echo(text)


if __name__ == "__main__":  # pragma: no cover
    app()
