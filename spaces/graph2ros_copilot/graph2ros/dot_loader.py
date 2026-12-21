"""Graphviz DOT loader built on the external ``dot`` CLI.

Graphviz is licensed under EPL-2.0 and is invoked strictly as an external
subprocess (``dot -Tjson0 <file>`` / ``dot -Tsvg <file>``). No Graphviz source
or C library is vendored or linked, and this module contains no custom DOT
parser.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import DotLoaderError, DotSyntaxError

# Keys generated or interpreted by Graphviz layout/JSON output. They are not
# semantic graph attributes and are removed from the normalized raw graph.
LAYOUT_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "_gvid",
        "_subgraph_cnt",
        "bb",
        "head",
        "headport",
        "height",
        "lheight",
        "lp",
        "lwidth",
        "pos",
        "rank",
        "rankdir",
        "tail",
        "tailport",
        "width",
        "xlp",
    }
)

# Presentation defaults that Graphviz injects from global ``node``/``edge``
# statements. They are ignored when resolving semantic attributes, but the raw
# loader keeps them if explicitly present.
PRESENTATION_KEYS: frozenset[str] = frozenset(
    {
        "color",
        "fontcolor",
        "fontname",
        "fontsize",
        "fillcolor",
        "penwidth",
        "shape",
        "style",
    }
)


@dataclass(frozen=True)
class RawNode:
    """A node parsed from Graphviz JSON output."""

    name: str
    gvid: int
    attrs: dict[str, Any] = field(default_factory=dict)
    group: str | None = None
    explicit_width: str | None = None
    explicit_height: str | None = None

    @property
    def attributes(self) -> dict[str, Any]:
        """Alias for :attr:`attrs`."""
        return self.attrs


@dataclass(frozen=True)
class RawEdge:
    """An edge parsed from Graphviz JSON output with resolved endpoints."""

    tail: str
    head: str
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        """Alias for :attr:`tail`."""
        return self.tail

    @property
    def target(self) -> str:
        """Alias for :attr:`head`."""
        return self.head

    @property
    def attributes(self) -> dict[str, Any]:
        return self.attrs


@dataclass(frozen=True)
class ClusterInfo:
    """A ``cluster_*`` subgraph and its member node names."""

    name: str
    label: str | None
    attrs: dict[str, Any] = field(default_factory=dict)
    nodes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RawDotGraph:
    """Normalized raw graph returned by :func:`load_dot`."""

    name: str
    directed: bool
    strict: bool = False
    attrs: dict[str, Any] = field(default_factory=dict)
    clusters: dict[str, ClusterInfo] = field(default_factory=dict)
    nodes: list[RawNode] = field(default_factory=list)
    edges: list[RawEdge] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def attributes(self) -> dict[str, Any]:
        return self.attrs

    @property
    def node_names(self) -> list[str]:
        return [node.name for node in self.nodes]

    @property
    def nodes_by_name(self) -> dict[str, RawNode]:
        return {node.name: node for node in self.nodes}

    def get_node(self, name: str) -> RawNode | None:
        """Return a node by name or ``None``."""
        for node in self.nodes:
            if node.name == name:
                return node
        return None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable normalized representation."""
        return {
            "name": self.name,
            "directed": self.directed,
            "strict": self.strict,
            "attrs": dict(self.attrs),
            "clusters": {
                name: {
                    "name": cluster.name,
                    "label": cluster.label,
                    "attrs": dict(cluster.attrs),
                    "nodes": list(cluster.nodes),
                }
                for name, cluster in self.clusters.items()
            },
            "nodes": [
                {
                    "name": node.name,
                    "gvid": node.gvid,
                    "group": node.group,
                    "attrs": dict(node.attrs),
                }
                for node in self.nodes
            ],
            "edges": [
                {"tail": edge.tail, "head": edge.head, "attrs": dict(edge.attrs)}
                for edge in self.edges
            ],
        }


def _strip_layout(attrs: dict[str, Any]) -> dict[str, Any]:
    """Copy Graphviz attributes while dropping layout-only keys."""
    return {key: value for key, value in attrs.items() if key not in LAYOUT_ONLY_KEYS}


# Graphviz JSON output overwrites user-set ``width``/``height`` attributes with
# computed layout sizes, and the loader strips those layout values from the
# normalized graph. To detect geometry typos such as a cylinder node using
# ``width="0.03"`` we run a second ``dot -Tjson0`` pass with fixed-size dummy
# defaults: nodes that did not set width/height inherit the sentinel, while
# explicit user values survive verbatim.
#
# The sentinel must stay below older Graphviz coordinate limits (2.42 caps
# edge lengths at 65535 points; 100in = 7200pt) while remaining well above any
# physical robot geometry value. ``penwidth`` must not trigger this pass, so
# detect actual ``width=``/``height=`` attributes rather than substrings.
_LAYOUT_SENTINEL = "100"
_SIZE_ATTR_RE = re.compile(r"(?<![A-Za-z0-9_])(?:width|height)\s*=")
_EXPLICIT_WIDTH_KEY = "_explicit_width"
_EXPLICIT_HEIGHT_KEY = "_explicit_height"


def _run_dot_command(
    source: Path,
    executable: str,
    extra_args: list[str],
) -> subprocess.CompletedProcess[str]:
    try:
        completed = subprocess.run(
            [executable, *extra_args, str(source)],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:  # pragma: no cover - defensive for unusual environments
        raise DotLoaderError(f"Failed to execute Graphviz {executable!r}: {exc}") from exc

    if completed.returncode != 0:
        stderr = completed.stderr.strip() or "<no stderr>"
        raise DotSyntaxError(
            f"Graphviz failed to parse {source} (exit {completed.returncode}): {stderr}",
            stderr=completed.stderr,
            returncode=completed.returncode,
        )

    if not completed.stdout.strip():
        raise DotLoaderError(f"Graphviz produced no JSON output for {source}")

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise DotLoaderError(f"Graphviz emitted invalid JSON for {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DotLoaderError(f"Graphviz JSON output for {source} is not an object")
    return completed


def _json_payload(completed: subprocess.CompletedProcess[str], source: Path) -> dict[str, Any]:
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise DotLoaderError(f"Graphviz emitted invalid JSON for {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DotLoaderError(f"Graphviz JSON output for {source} is not an object")
    return payload


def _is_sentinel(value: Any) -> bool:
    try:
        return abs(float(value) - float(_LAYOUT_SENTINEL)) < 1e-6
    except (TypeError, ValueError):
        return False


def _annotate_explicit_sizes(
    payload: dict[str, Any],
    size_payload: dict[str, Any],
) -> None:
    """Copy explicit user width/height values into the normal JSON payload."""
    explicit: dict[str, dict[str, Any]] = {}
    for obj in size_payload.get("objects", []):
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        if not isinstance(name, str):
            continue
        for key, marker in (
            ("width", _EXPLICIT_WIDTH_KEY),
            ("height", _EXPLICIT_HEIGHT_KEY),
        ):
            value = obj.get(key)
            if value is not None and not _is_sentinel(value):
                explicit.setdefault(name, {})[marker] = str(value)

    for obj in payload.get("objects", []):
        if not isinstance(obj, dict):
            continue
        markers = explicit.get(str(obj.get("name")))
        if markers:
            obj.update(markers)


def run_dot_json(path: str | Path, *, dot_command: str = "dot") -> dict[str, Any]:
    """Invoke ``dot -Tjson0 <path>`` and return the parsed raw JSON dict.

    Raises:
        DotSyntaxError: if ``dot`` exits non-zero (includes stderr).
        DotLoaderError: if ``dot`` cannot be executed or emits invalid JSON.
    """
    source = Path(path)
    if not source.is_file():
        raise DotLoaderError(f"DOT file not found: {source}")

    executable = shutil.which(dot_command) or (
        str(Path(dot_command)) if Path(dot_command).is_file() else None
    )
    if executable is None:
        raise DotLoaderError(
            f"Graphviz CLI {dot_command!r} was not found. Install Graphviz "
            "(e.g. `apt-get install graphviz`); it is an external system requirement."
        )

    completed = _run_dot_command(source, executable, ["-Tjson0"])
    payload = _json_payload(completed, source)

    try:
        source_text = source.read_text(encoding="utf-8")
    except OSError:  # pragma: no cover - source was readable for Graphviz
        source_text = ""
    if _SIZE_ATTR_RE.search(source_text):
        size_completed = _run_dot_command(
            source,
            executable,
            [
                "-Tjson0",
                "-Nfixedsize=true",
                f"-Nwidth={_LAYOUT_SENTINEL}",
                f"-Nheight={_LAYOUT_SENTINEL}",
            ],
        )
        size_payload = _json_payload(size_completed, source)
        _annotate_explicit_sizes(payload, size_payload)
    return payload


def raw_json_to_graph(payload: dict[str, Any]) -> RawDotGraph:
    """Normalize Graphviz ``-Tjson0`` output into a :class:`RawDotGraph`.

    Graphviz places both clusters and nodes in ``objects``. Clusters are
    distinguished by their ``nodes``/``subgraphs`` fields (and their leading
    ``_gvid`` range). Edge ``tail``/``head`` integer ``_gvid`` references are
    resolved back to node names.
    """
    objects = payload.get("objects")
    if not isinstance(objects, list):
        raise DotLoaderError("Graphviz JSON is missing an 'objects' list")

    cluster_gvids = int(payload.get("_subgraph_cnt", 0) or 0)
    gvid_to_name: dict[int, str] = {}
    cluster_objects: dict[int, dict[str, Any]] = {}
    node_objects: dict[int, dict[str, Any]] = {}

    for obj in objects:
        if not isinstance(obj, dict):
            raise DotLoaderError("Graphviz JSON object entry is not an object")
        name = obj.get("name")
        gvid = obj.get("_gvid")
        if not isinstance(name, str) or not isinstance(gvid, int):
            raise DotLoaderError(f"Graphviz JSON object is missing name/_gvid: {obj!r}")
        is_cluster = (
            isinstance(obj.get("nodes"), list)
            or isinstance(obj.get("subgraphs"), list)
            or (gvid < cluster_gvids and "nodes" in obj)
        )
        if is_cluster:
            cluster_objects[gvid] = obj
        else:
            node_objects[gvid] = obj
            gvid_to_name[gvid] = name

    # Determine direct cluster membership from each cluster's ``nodes`` list.
    cluster_node_gvids: dict[int, list[int]] = {}
    for gvid, obj in cluster_objects.items():
        direct = [item for item in obj.get("nodes", []) if isinstance(item, int)]
        nested = [item for item in obj.get("subgraphs", []) if isinstance(item, int)]
        cluster_node_gvids[gvid] = direct + [g for g in nested if g not in direct]

    membership: dict[int, str] = {}
    for obj in cluster_objects.values():
        for member_gvid in obj.get("nodes", []):
            if isinstance(member_gvid, int) and member_gvid in node_objects:
                membership[member_gvid] = str(obj["name"])
        for child_gvid in obj.get("subgraphs", []):
            if not isinstance(child_gvid, int) or child_gvid not in cluster_objects:
                continue
            child = cluster_objects[child_gvid]
            child_name = str(child.get("name", f"cluster_{child_gvid}"))
            for member_gvid in child.get("nodes", []):
                if isinstance(member_gvid, int) and member_gvid in node_objects:
                    membership.setdefault(member_gvid, child_name)

    clusters: dict[str, ClusterInfo] = {}
    for obj in cluster_objects.values():
        cluster_name = str(obj["name"])
        attrs = _strip_layout(
            {key: value for key, value in obj.items() if key not in ("name", "nodes", "subgraphs")}
        )
        label = obj.get("label")
        cluster_nodes = [
            gvid_to_name[member_gvid]
            for member_gvid in obj.get("nodes", [])
            if isinstance(member_gvid, int) and member_gvid in gvid_to_name
        ]
        clusters[cluster_name] = ClusterInfo(
            name=cluster_name,
            label=str(label) if label is not None else None,
            attrs=attrs,
            nodes=cluster_nodes,
        )

    nodes: list[RawNode] = []
    for gvid, obj in node_objects.items():
        attrs = _strip_layout(
            {
                key: value
                for key, value in obj.items()
                if key
                not in (
                    "name",
                    "_gvid",
                    _EXPLICIT_WIDTH_KEY,
                    _EXPLICIT_HEIGHT_KEY,
                )
            }
        )
        explicit_width = obj.get(_EXPLICIT_WIDTH_KEY)
        explicit_height = obj.get(_EXPLICIT_HEIGHT_KEY)
        nodes.append(
            RawNode(
                name=str(obj["name"]),
                gvid=gvid,
                attrs=attrs,
                group=membership.get(gvid),
                explicit_width=str(explicit_width) if explicit_width is not None else None,
                explicit_height=str(explicit_height) if explicit_height is not None else None,
            )
        )

    def resolve_endpoint(value: Any, role: str, edge_index: int) -> str:
        if isinstance(value, int):
            if value not in gvid_to_name:
                raise DotLoaderError(
                    f"Edge {edge_index} {role} _gvid {value} does not reference a node"
                )
            return gvid_to_name[value]
        if isinstance(value, str):
            return value
        raise DotLoaderError(f"Edge {edge_index} {role} has invalid endpoint: {value!r}")

    edges: list[RawEdge] = []
    raw_edges = payload.get("edges", [])
    if not isinstance(raw_edges, list):
        raise DotLoaderError("Graphviz JSON 'edges' is not a list")
    for index, raw_edge in enumerate(raw_edges):
        if not isinstance(raw_edge, dict):
            raise DotLoaderError(f"Edge {index} is not an object")
        tail = resolve_endpoint(raw_edge.get("tail"), "tail", index)
        head = resolve_endpoint(raw_edge.get("head"), "head", index)
        if tail not in gvid_to_name.values():
            raise DotLoaderError(f"Edge {index} tail references unknown node {tail!r}")
        if head not in gvid_to_name.values():
            raise DotLoaderError(f"Edge {index} head references unknown node {head!r}")
        attrs = _strip_layout(
            {
                key: value
                for key, value in raw_edge.items()
                if key not in ("tail", "head", "_gvid")
            }
        )
        edges.append(RawEdge(tail=tail, head=head, attrs=attrs))

    graph_attrs = _strip_layout(
        {
            key: value
            for key, value in payload.items()
            if key not in ("name", "directed", "strict", "objects", "edges")
        }
    )

    return RawDotGraph(
        name=str(payload.get("name", "")),
        directed=bool(payload.get("directed", True)),
        strict=bool(payload.get("strict", False)),
        attrs=graph_attrs,
        clusters=clusters,
        nodes=nodes,
        edges=edges,
        raw=payload,
    )


def load_dot(path: str | Path, *, dot_command: str = "dot") -> RawDotGraph:
    """Parse a ``.dot``/``.gv`` file through Graphviz and return its raw graph."""
    payload = run_dot_json(path, dot_command=dot_command)
    graph = raw_json_to_graph(payload)
    if not graph.nodes:
        raise DotLoaderError(f"DOT file {path} contains no nodes")
    return graph


def render_svg(
    source: str | Path,
    output: str | Path | None = None,
    *,
    dot_command: str = "dot",
) -> Path:
    """Render a DOT file to SVG via external ``dot -Tsvg``.

    Returns the path to the written SVG file.
    """
    source_path = Path(source)
    if not source_path.is_file():
        raise DotLoaderError(f"DOT file not found: {source_path}")
    output_path = Path(output) if output is not None else source_path.with_suffix(".svg")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    executable = shutil.which(dot_command) or (
        str(Path(dot_command)) if Path(dot_command).is_file() else None
    )
    if executable is None:
        raise DotLoaderError(
            f"Graphviz CLI {dot_command!r} was not found. Install Graphviz "
            "(e.g. `apt-get install graphviz`)."
        )

    try:
        completed = subprocess.run(
            [executable, "-Tsvg", str(source_path), "-o", str(output_path)],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:  # pragma: no cover
        raise DotLoaderError(f"Failed to execute Graphviz {executable!r}: {exc}") from exc

    if completed.returncode != 0:
        stderr = completed.stderr.strip() or "<no stderr>"
        raise DotSyntaxError(
            f"Graphviz failed to render {source_path} (exit {completed.returncode}): {stderr}",
            stderr=completed.stderr,
            returncode=completed.returncode,
        )
    if not output_path.is_file():
        raise DotLoaderError(f"Graphviz did not create expected SVG output {output_path}")
    return output_path


# Convenience aliases used by some integrations/tests.
parse_dot_file = load_dot
load_dot_file = load_dot
