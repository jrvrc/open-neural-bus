"""Headless Graphviz diagram kernel for the ONB DevOps bundle.

Structured node/edge descriptions are validated before compilation and rendered
with ``graphviz.Digraph.pipe()`` to SVG or PNG.  No shell or browser is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

try:
    import graphviz
except ImportError as exc:  # pragma: no cover - optional dependency guard
    raise ImportError("graphviz is required for the DevOps diagram kernel; install `.[devops]`") from exc


class DiagramError(ValueError):
    """Raised on invalid diagram structure or Graphviz compilation failure."""


SUPPORTED_FORMATS = ("svg", "png")


@dataclass(frozen=True)
class DiagramNode:
    id: str
    label: str
    shape: str = "box"
    group: str = ""


@dataclass(frozen=True)
class DiagramEdge:
    source: str
    target: str
    label: str = ""


@dataclass(frozen=True)
class DiagramResult:
    path: Path
    fmt: str
    svg: str = ""
    bytes_written: int = 0
    nodes: tuple[str, ...] = ()
    edges: tuple[tuple[str, str], ...] = ()

    @property
    def format(self) -> str:
        return self.fmt

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "format": self.fmt,
            "bytes": self.bytes_written,
            "nodes": list(self.nodes),
            "edges": [list(e) for e in self.edges],
        }


def _slug(text: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_]+", "_", str(text).strip()).strip("_").lower()
    if not base:
        base = "node"
    candidate = base
    i = 2
    while candidate in used:
        candidate = f"{base}_{i}"
        i += 1
    used.add(candidate)
    return candidate


def _normalize_nodes(
    nodes: Sequence[Any] | Mapping[str, Any],
) -> list[DiagramNode]:
    out: list[DiagramNode] = []
    used: set[str] = set()
    if isinstance(nodes, Mapping):
        entries: Sequence[Any] = [
            {"id": str(k), **(v if isinstance(v, Mapping) else {"label": str(v)})}
            for k, v in nodes.items()
        ]
    else:
        entries = list(nodes)
    if not entries:
        raise DiagramError("diagram requires at least one node")
    for i, item in enumerate(entries):
        if isinstance(item, DiagramNode):
            node = item
            if not node.id or not node.label:
                raise DiagramError(f"node #{i}: id and label are required")
            if node.id in used:
                raise DiagramError(f"duplicate node id: {node.id!r}")
            used.add(node.id)
            out.append(node)
            continue
        if isinstance(item, str):
            label = item.strip()
            if not label:
                raise DiagramError(f"node #{i}: label is empty")
            node_id = _slug(label, used)
            out.append(DiagramNode(id=node_id, label=label))
            continue
        if not isinstance(item, Mapping):
            raise DiagramError(f"node #{i}: expected mapping or string, got {type(item).__name__}")
        raw_id = item.get("id")
        raw_label = item.get("label", item.get("name", raw_id))
        if raw_label is None or not str(raw_label).strip():
            raise DiagramError(f"node #{i}: label is required")
        label = str(raw_label).strip()
        if raw_id is None:
            node_id = _slug(label, used)
        else:
            node_id = str(raw_id).strip()
            if not node_id or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", node_id):
                raise DiagramError(
                    f"node #{i}: id {raw_id!r} must match [A-Za-z_][A-Za-z0-9_]*"
                )
            if node_id in used:
                raise DiagramError(f"duplicate node id: {node_id!r}")
            used.add(node_id)
        shape = str(item.get("shape", "box")).strip() or "box"
        if shape not in {
            "box", "box3d", "cylinder", "component", "note", "ellipse",
            "diamond", "parallelogram", "folder", "rectangle", "circle",
            "square", "underline", "tab", "hexagon", "house",
        }:
            raise DiagramError(f"node {node_id!r}: unsupported shape {shape!r}")
        group = str(item.get("group", item.get("cluster", ""))).strip()
        out.append(DiagramNode(id=node_id, label=label, shape=shape, group=group))
    return out


def _normalize_edges(
    edges: Sequence[Any] | None,
    node_ids: set[str],
) -> list[DiagramEdge]:
    out: list[DiagramEdge] = []
    if edges is None:
        return out
    for i, item in enumerate(edges):
        if isinstance(item, DiagramEdge):
            src, dst, label = item.source, item.target, item.label
        elif isinstance(item, Mapping):
            src = item.get("source", item.get("from", item.get("src", item.get("u"))))
            dst = item.get("target", item.get("to", item.get("dst", item.get("v"))))
            label = str(item.get("label", item.get("name", "")) or "")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            src, dst = item[0], item[1]
            label = str(item[2]) if len(item) >= 3 else ""
        else:
            raise DiagramError(f"edge #{i}: expected mapping or (source, target[, label])")
        if src is None or dst is None:
            raise DiagramError(f"edge #{i}: source and target are required")
        src_s, dst_s = str(src).strip(), str(dst).strip()
        if src_s not in node_ids:
            raise DiagramError(f"edge #{i}: unknown source node {src_s!r}")
        if dst_s not in node_ids:
            raise DiagramError(f"edge #{i}: unknown target node {dst_s!r}")
        if src_s == dst_s:
            raise DiagramError(f"edge #{i}: self-loop {src_s!r} is not allowed")
        out.append(DiagramEdge(source=src_s, target=dst_s, label=str(label)))
    if not out and len(node_ids) > 1:
        # A bare list of nodes renders as a left-to-right pipeline.
        ids = list(dict.fromkeys(node_ids))
        out = [DiagramEdge(ids[j], ids[j + 1]) for j in range(len(ids) - 1)]
    return out


def render_diagram(
    nodes: Sequence[Any] | Mapping[str, Any],
    edges: Sequence[Any] | None = None,
    *,
    output_path: str | Path,
    fmt: str = "svg",
    name: str = "onb_diagram",
    title: str = "",
    rankdir: str = "LR",
    groups: Optional[Mapping[str, Sequence[str]]] = None,
    engine: str = "dot",
) -> DiagramResult:
    """Compile structured nodes/edges with Graphviz and write SVG or PNG."""
    fmt = str(fmt).strip().lower()
    if fmt not in SUPPORTED_FORMATS:
        raise DiagramError(f"unsupported format {fmt!r}; choose one of {SUPPORTED_FORMATS}")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(name)):
        raise DiagramError(f"invalid graph name: {name!r}")
    if rankdir not in {"LR", "RL", "TB", "BT"}:
        raise DiagramError(f"invalid rankdir: {rankdir!r}")

    node_list = _normalize_nodes(nodes)
    node_ids = {n.id for n in node_list}
    edge_list = _normalize_edges(edges, node_ids)

    graph = graphviz.Digraph(name=str(name), format=fmt, engine=engine)
    graph.attr(
        rankdir=rankdir,
        bgcolor="white",
        fontname="Helvetica",
        fontsize="12",
        nodesep="0.45",
        ranksep="0.6",
        pad="0.25",
        splines="spline",
    )
    graph.attr(
        "node",
        shape="box",
        style="rounded,filled",
        fillcolor="#eef4fb",
        color="#315a8a",
        fontname="Helvetica",
        fontsize="11",
        margin="0.14,0.08",
    )
    graph.attr(
        "edge",
        color="#315a8a",
        fontcolor="#243b53",
        fontname="Helvetica",
        fontsize="10",
        arrowsize="0.7",
    )
    if title:
        graph.attr(label=str(title), labelloc="t", fontsize="14", fontcolor="#102a43")

    assigned: set[str] = set()
    if groups:
        for group_name, members in groups.items():
            member_ids = [str(m) for m in members if str(m) in node_ids]
            if not member_ids:
                raise DiagramError(f"group {group_name!r} references no known nodes")
            with graph.subgraph(name=f"cluster_{_slug(str(group_name), set())}") as sub:
                sub.attr(
                    label=str(group_name), color="#9fb3c8", style="rounded,dashed",
                    fontname="Helvetica", fontsize="10",
                )
                for mid in member_ids:
                    node = next(n for n in node_list if n.id == mid)
                    sub.node(mid, label=node.label, shape=node.shape)
                    assigned.add(mid)

    for node in node_list:
        if node.id not in assigned:
            graph.node(node.id, label=node.label, shape=node.shape)
    for edge in edge_list:
        if edge.label:
            graph.edge(edge.source, edge.target, label=edge.label)
        else:
            graph.edge(edge.source, edge.target)

    try:
        data = graph.pipe(format=fmt, engine=engine)
    except Exception as exc:
        raise DiagramError(f"Graphviz failed to compile diagram: {exc}") from exc
    if not data:
        raise DiagramError("Graphviz produced empty output")
    if fmt == "svg":
        try:
            svg_text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DiagramError("Graphviz returned non-UTF8 SVG") from exc
        if "<svg" not in svg_text or "</svg>" not in svg_text:
            raise DiagramError("compiled output is not a valid SVG document")
    else:
        svg_text = ""
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise DiagramError("compiled output is not a valid PNG image")
    path = Path(output_path)
    if not path.suffix:
        path = path.with_suffix("." + fmt)
    elif path.suffix.lower().lstrip(".") != fmt:
        path = path.with_suffix("." + fmt)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return DiagramResult(
        path=path,
        fmt=fmt,
        svg=svg_text,
        bytes_written=len(data),
        nodes=tuple(n.id for n in node_list),
        edges=tuple((e.source, e.target) for e in edge_list),
    )


# Common short aliases.
render_graph = render_diagram
compile_diagram = render_diagram


def architecture_diagram(
    components: Sequence[Any] | Mapping[str, Any],
    *,
    output_path: str | Path,
    edges: Sequence[Any] | None = None,
    fmt: str = "svg",
    title: str = "Architecture",
    groups: Optional[Mapping[str, Sequence[str]]] = None,
) -> DiagramResult:
    """Render a clean block diagram of clients, gateways, buses and databases."""
    nodes = _as_architecture_nodes(components)
    if edges is None:
        edges = [
            {"source": nodes[i]["id"], "target": nodes[i + 1]["id"]}
            for i in range(len(nodes) - 1)
        ]
    return render_diagram(
        nodes, edges, output_path=output_path, fmt=fmt,
        name="architecture", title=title, rankdir="LR", groups=groups,
    )


def _as_architecture_nodes(components: Sequence[Any] | Mapping[str, Any]) -> list[dict[str, Any]]:
    if isinstance(components, Mapping):
        out = []
        for key, value in components.items():
            if isinstance(value, Mapping):
                entry = {"id": str(key), **dict(value)}
            else:
                entry = {"id": str(key), "label": str(value)}
            out.append(entry)
        return out
    out = []
    for item in components:
        if isinstance(item, str):
            out.append({"id": _slug(item, set()), "label": item, "shape": _infer_shape(item)})
        elif isinstance(item, Mapping):
            out.append(dict(item))
        else:
            raise DiagramError(f"invalid architecture component: {item!r}")
    # Ensure unique ids.
    used: set[str] = set()
    for entry in out:
        raw_id = entry.get("id")
        if raw_id is None:
            entry["id"] = _slug(str(entry.get("label", "node")), used)
        else:
            raw_id = str(raw_id).strip()
            if not raw_id or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", raw_id):
                raise DiagramError(f"invalid architecture component id: {raw_id!r}")
            if raw_id in used:
                raise DiagramError(f"duplicate architecture component id: {raw_id!r}")
            used.add(raw_id)
            entry["id"] = raw_id
        entry.setdefault("label", entry["id"])
        entry.setdefault("shape", _infer_shape(str(entry["label"])))
    return out


def _infer_shape(label: str) -> str:
    low = label.casefold()
    if any(k in low for k in ("database", "sqlite", "postgres", "mysql", "db", "store", "vault")):
        return "cylinder"
    if any(k in low for k in ("user", "client", "browser", "customer")):
        return "ellipse"
    if any(k in low for k in ("queue", "bus", "kafka", "stream")):
        return "parallelogram"
    if any(k in low for k in ("decision", "router", "gateway", "controller")):
        return "box3d"
    if any(k in low for k in ("service", "worker", "api", "processor")):
        return "component"
    return "box"


def pipeline_flowchart(
    steps: Sequence[Any],
    *,
    output_path: str | Path,
    fmt: str = "svg",
    title: str = "Pipeline Flowchart",
) -> DiagramResult:
    """Render a sequential pipeline flowchart from an ordered list of steps."""
    if not steps:
        raise DiagramError("pipeline flowchart requires at least one step")
    nodes: list[dict[str, Any]] = []
    for i, step in enumerate(steps):
        if isinstance(step, Mapping):
            entry = dict(step)
            entry.setdefault("id", f"step_{i + 1}")
            entry.setdefault("label", f"Step {i + 1}")
            entry.setdefault(
                "shape",
                "ellipse" if i in (0, len(steps) - 1) else "box",
            )
        else:
            label = str(step).strip()
            if not label:
                raise DiagramError(f"pipeline step #{i}: label is empty")
            nodes.append({
                "id": f"step_{i + 1}",
                "label": label,
                "shape": "ellipse" if i in (0, len(steps) - 1) else "box",
            })
            continue
        nodes.append(entry)
    edges = [
        {"source": nodes[i]["id"], "target": nodes[i + 1]["id"]}
        for i in range(len(nodes) - 1)
    ]
    return render_diagram(
        nodes, edges, output_path=output_path, fmt=fmt,
        name="pipeline", title=title, rankdir="TB",
    )


def _architecture_from_prompt(prompt: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Extract a small audited architecture chain from a block-diagram prompt."""
    text = str(prompt or "")
    low = text.casefold()
    ordered: list[tuple[int, str, str, str]] = []

    patterns: list[tuple[str, str, str, str, Sequence[str]]] = [
        ("user_input", "User Input", "ellipse", "user", ("user input", "clients", "client")),
        ("browser", "Browser", "ellipse", "browser", ("browser", "web ui")),
        ("api_gateway", "API Gateway", "box3d", "gateway", ("api gateway", "gateway")),
        ("onb_router", "ONB Router", "box3d", "router", ("onb router", "router", "bus")),
        ("service", "Service", "component", "service", ("backend service", "service", "worker")),
        ("cache", "Cache", "parallelogram", "cache", ("redis cache", "cache")),
        ("sqlite", "SQLite", "cylinder", "db", ("sqlite", "sqlite database")),
        ("postgres", "PostgreSQL", "cylinder", "db", ("postgres", "postgresql")),
        ("database", "Database", "cylinder", "db", ("database", "db")),
        ("queue", "Message Queue", "parallelogram", "queue", ("message queue", "queue")),
    ]
    used_spans: list[tuple[int, int]] = []
    for node_id, label, shape, _group, needles in patterns:
        positions = []
        for needle in needles:
            start = low.find(needle.casefold())
            if start >= 0 and not any(a <= start < b for a, b in used_spans):
                positions.append((start, needle))
        if positions:
            start, needle = min(positions)
            used_spans.append((start, start + len(needle)))
            ordered.append((start, node_id, label, shape))

    ordered.sort(key=lambda row: row[0])
    # "user input hitting the ONB router and SQLite" has all three.
    nodes = [
        {"id": node_id, "label": label, "shape": shape}
        for _, node_id, label, shape in ordered
    ]
    if not nodes:
        nodes = [
            {"id": "input", "label": "User Input", "shape": "ellipse"},
            {"id": "router", "label": "ONB Router", "shape": "box3d"},
            {"id": "output", "label": "Result", "shape": "box"},
        ]
    if len(nodes) == 1:
        nodes.append({"id": "output", "label": "Result", "shape": "box"})
    edges = []
    for i in range(len(nodes) - 1):
        label = ""
        a, b = nodes[i]["id"], nodes[i + 1]["id"]
        if a == "user_input" and b == "onb_router":
            label = "request"
        elif a == "onb_router" and b in ("sqlite", "database", "postgres"):
            label = "query"
        elif a == "onb_router" and b == "service":
            label = "dispatch"
        edges.append({"source": a, "target": b, "label": label})
    return nodes, edges


def generate_diagram(
    prompt: str,
    out_dir: str | Path,
    *,
    fmt: str = "svg",
    filename: Optional[str] = None,
) -> DiagramResult:
    """Parse a diagram prompt and render it to ``out_dir``."""
    text = str(prompt or "").strip()
    if not text:
        raise DiagramError("empty diagram prompt")
    low = text.casefold()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = filename or ("pipeline" if "flowchart" in low or "pipeline" in low and "block diagram" not in low else "architecture")
    path = out / f"{name}.{fmt}"
    if "flowchart" in low or "pipeline" in low and "block diagram" not in low:
        steps = _pipeline_steps_from_prompt(text)
        return pipeline_flowchart(steps, output_path=path, fmt=fmt)
    nodes, edges = _architecture_from_prompt(text)
    return architecture_diagram(nodes, edges=edges, output_path=path, fmt=fmt)


def _pipeline_steps_from_prompt(prompt: str) -> list[str]:
    match = re.search(r"(?:showing|with|for|steps?:?)\s+(.+)", prompt, re.I)
    body = match.group(1) if match else prompt
    body = body.strip(" .?!")
    parts = [p.strip() for p in re.split(r"\s*(?:->|→|,|;|\bthen\b)\s*", body, flags=re.I) if p.strip()]
    parts = [re.sub(r"^(?:and|then)\s+", "", p, flags=re.I) for p in parts]
    parts = [p for p in parts if p]
    if not parts:
        parts = ["Start", "Process", "Finish"]
    if len(parts) == 1:
        parts = ["Start", parts[0], "Finish"]
    return parts


# Aliases matching common prompt phrasing.
diagram_from_prompt = generate_diagram
render_prompt = generate_diagram
