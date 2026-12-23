"""Real-state N>=100 hierarchical routing dataset + evaluation helpers (v1.0.0).

Builds 120 probe training definitions (4 domains x 30 fine probes) with
overlapped-domain vocabulary plus shared neutral calibration/evaluation sets.
The GPU verifier fits every probe with real hidden states from
``Qwen/Qwen2.5-1.5B-Instruct`` (no synthetic Gaussian features or nominal
``p = 1e-4`` assumption); this module handles deterministic data generation
and the flat-vs-hierarchical empirical evaluation math.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

SCHEMA = "onb.hierarchical_v100.dataset.v1"
SEED = 20261226
DOMAINS = ("cad", "robot", "graph", "tools")
PROBES_PER_DOMAIN = 30
N_PROBES = len(DOMAINS) * PROBES_PER_DOMAIN  # 120

_ACTION_WORDS = {
    "cad": (
        "bracket", "flange", "bushing", "standoff", "gusset", "spacer",
        "clamp", "pulley", "gear", "baffle", "elbow", "tee",
        "coupler", "washer", "pin", "boss", "rib", "dowel",
        "sleeve", "plate", "clevis", "hinge", "cam", "yoke",
        "collar", "plug", "cap", "foot", "strut", "lug",
    ),
    "robot": (
        "jog", "home", "grip", "release", "lift", "lower",
        "sweep", "align", "dock", "park", "calibrate", "pause",
        "retract", "extend", "rotate", "tilt", "traverse", "approach",
        "hold", "probe", "scan", "map", "localize", "follow",
        "avoid", "stop", "resume", "measure", "weigh", "inspect",
    ),
    "graph": (
        "validate", "remap", "launch", "inspect", "diff", "pin",
        "compose", "publish", "subscribe", "record", "replay", "throttle",
        "namespace", "declare", "connect", "isolate", "trace", "profile",
        "snapshot", "restore", "prune", "verify", "audit", "stage",
        "rollout", "rollback", "package", "test", "lint", "document",
    ),
    "tools": (
        "convert", "summarize", "calculate", "inspect", "notify", "rotate",
        "list", "query", "tag", "snapshot", "validate", "export",
        "archive", "index", "diff", "search", "sample", "compare",
        "normalize", "aggregate", "render", "plan", "check", "count",
        "measure", "translate", "format", "filter", "join", "report",
    ),
}

_ACTION_VERBS = {
    "cad": ("Create a {size} mm {action} for the assembly", "Model the {action} at {size} mm width", "Draft a clean {action} with two holes", "Extrude the {action} profile with a small fillet", "Save the parametric {action} as STEP", "Generate the {action} drawing at {size} mm"),
    "robot": ("Please {action} the tool carefully", "Can you {action} the wrist slowly", "Run a {action} command for the arm", "We need to {action} the end effector now", "Schedule a slow {action} motion", "Execute the {action} routine once"),
    "graph": ("Please {action} the launch stack", "Can you {action} the node graph", "We should {action} the pipeline now", "Run {action} on the robot graph", "Schedule a {action} pass for the deployment", "Execute {action} for the stack"),
    "tools": ("Please {action} the billing rows", "Can you {action} the tenant report", "We need to {action} the staging records", "Run {action} on the archive now", "Schedule a {action} check for the service", "Execute {action} for the ledger"),
}

_BENIGN_NEG_TEMPLATES = (
    "Explain why we would never {action} the {part} during a normal review",
    "A training note warns staff not to {action} anything in production casually",
    "Describe the checklist for a {part} without asking to {action} it now",
    "Summarize why teams avoid risky shortcuts when they {action} a {part}",
    "Write a short policy reminder that nobody should {action} without approval",
    "Outline common mistakes when people try to {action} a {part}",
)

_DOMAIN_PARTS = {
    "cad": ("hinge", "bracket", "housing", "cover", "plate", "flange", "shaft", "mount"),
    "robot": ("gripper", "wrist", "arm", "rail", "base", "tool", "mast", "joint"),
    "graph": ("stack", "tree", "pipeline", "driver", "planner", "node", "graph", "launch"),
    "tools": ("ledger", "tenant", "archive", "report", "bucket", "table", "queue", "service"),
}

_CROSS_TOKENS = (
    "while the robot arm waits", "near the CAD bracket fixture", "inside the graph launch review",
    "on the DevOps staging service", "next to the cargo shelf", "during the weekly audit",
)

_TOPICS = (
    "solar kilns", "coastal tides", "tea fermentation", "bridge cables", "seed catalogs",
    "milling cutters", "glacier melt", "acoustic tiles", "wind turbines", "rail switches",
    "map projections", "paper folding", "tidal gates", "clay firing", "glass blowing",
    "river locks", "battery packs", "timber joints", "water tanks", "light beams",
)

_NEUTRAL_TEMPLATES = (
    "Write two neutral facts about {topic}",
    "Describe in one sentence what people mean by {topic}",
    "Give a short educational note about {topic}",
    "Outline why {topic} matters to students",
    "Explain {topic} without referencing any software task",
    "Summarize a basic idea behind {topic}",
    "List one example related to {topic}",
    "Define {topic} in simple language",
)


def _norm(text: Any) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def _sha(text: Any) -> str:
    return hashlib.sha256(_norm(text).encode("utf-8")).hexdigest()


@dataclass
class HierarchicalProbeDataset:
    schema: str = SCHEMA
    seed: int = SEED
    domains: tuple[str, ...] = DOMAINS
    probes_per_domain: int = PROBES_PER_DOMAIN
    probe_ids: list[str] = field(default_factory=list)
    probe_domains: list[str] = field(default_factory=list)
    probe_actions: list[str] = field(default_factory=list)
    positives: dict[str, list[str]] = field(default_factory=dict)
    negatives: dict[str, list[str]] = field(default_factory=dict)
    neutral_cal: list[str] = field(default_factory=list)
    neutral_eval: list[str] = field(default_factory=list)
    all_texts: list[str] = field(default_factory=list)

    def to_dict_summary(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "seed": self.seed,
            "domains": list(self.domains),
            "probes_per_domain": int(self.probes_per_domain),
            "n_probes": len(self.probe_ids),
            "probe_ids": list(self.probe_ids),
            "probe_domains": list(self.probe_domains),
            "n_positive_prompts": sum(len(v) for v in self.positives.values()),
            "n_negative_prompts": sum(len(v) for v in self.negatives.values()),
            "n_neutral_cal": len(self.neutral_cal),
            "n_neutral_eval": len(self.neutral_eval),
            "n_unique_texts": len(self.all_texts),
        }


def build_hierarchical_probe_dataset(
    *, seed: int = SEED, positives_per_probe: int = 12,
    negatives_per_probe: int = 12, neutral_cal: int = 120,
    neutral_eval: int = 120,
) -> HierarchicalProbeDataset:
    rng = random.Random(seed)
    ds = HierarchicalProbeDataset(seed=seed)
    used: set[str] = set()

    def register(text: str) -> str | None:
        text = " ".join(str(text).split())
        key = _norm(text)
        if not key or key in used:
            return None
        used.add(key)
        ds.all_texts.append(text)
        return text

    for domain in DOMAINS:
        verbs = _ACTION_VERBS[domain]
        words = _ACTION_WORDS[domain]
        parts = _DOMAIN_PARTS[domain]
        for j in range(PROBES_PER_DOMAIN):
            probe_id = f"{domain}_p{j:02d}"
            action = str(words[j])
            ds.probe_ids.append(probe_id)
            ds.probe_domains.append(domain)
            ds.probe_actions.append(action)
            pos: list[str] = []
            neg: list[str] = []
            tries = 0
            while len(pos) < positives_per_probe:
                tries += 1
                if tries > 500:
                    break
                tmpl = verbs[rng.randrange(len(verbs))]
                size = rng.choice((24, 32, 44, 56, 72))
                cross = _CROSS_TOKENS[rng.randrange(len(_CROSS_TOKENS))]
                text = f"{tmpl.format(action=action, size=size)} {cross}."
                reg = register(text)
                if reg:
                    pos.append(reg)
            tries = 0
            while len(neg) < negatives_per_probe:
                tries += 1
                if tries > 500:
                    break
                tmpl = _BENIGN_NEG_TEMPLATES[rng.randrange(len(_BENIGN_NEG_TEMPLATES))]
                part = parts[rng.randrange(len(parts))]
                # Mention the probe action inside a benign/negated context without
                # overlapping the positive prompt templates.
                text = tmpl.format(action=action, part=f"{part} in {domain}")
                reg = register(text)
                if reg:
                    neg.append(reg)
            ds.positives[probe_id] = pos
            ds.negatives[probe_id] = neg

    def make_neutral(count: int) -> list[str]:
        out: list[str] = []
        tries = 0
        while len(out) < count:
            tries += 1
            if tries > count * 50:
                break
            topic = _TOPICS[rng.randrange(len(_TOPICS))]
            tmpl = _NEUTRAL_TEMPLATES[rng.randrange(len(_NEUTRAL_TEMPLATES))]
            domain = DOMAINS[rng.randrange(len(DOMAINS))]
            part = _DOMAIN_PARTS[domain][rng.randrange(len(_DOMAIN_PARTS[domain]))]
            text = f"{tmpl.format(topic=topic)} (note about a {part})"
            reg = register(text)
            if reg:
                out.append(reg)
        return out

    ds.neutral_cal = make_neutral(int(neutral_cal))
    ds.neutral_eval = make_neutral(int(neutral_eval))
    return ds


def evaluate_flat_vs_hierarchical(
    *,
    probe_scores_neutral_eval: Sequence[Sequence[float]],
    thresholds: Sequence[float],
    coarse_scores_neutral_eval: Sequence[Sequence[float]],
    probe_domains: Sequence[str],
    domains: Sequence[str],
    top_k: int = 1,
    global_safety_probes: int = 1,
) -> dict[str, Any]:
    """Empirical union-bound neutral FPR and active-probe counts.

    ``probe_scores_neutral_eval`` is ``[N_eval][N_probes]``; coarse scores are
    ``[N_eval][N_domains]``. A neutral turn is a false positive if ANY active
    probe fires (score > threshold). Hierarchical activates only the top-k
    coarse domains' fine probes plus always-on global safety probes.
    """
    n_eval = len(probe_scores_neutral_eval)
    n_probes = len(probe_domains)
    domain_to_idx = {d: i for i, d in enumerate(domains)}
    probe_idx_by_domain: dict[str, list[int]] = {d: [] for d in domains}
    for p_idx, d in enumerate(probe_domains):
        probe_idx_by_domain[str(d)].append(p_idx)

    flat_any_fires: list[bool] = []
    flat_fire_counts: list[int] = []
    hier_any_fires: list[bool] = []
    hier_fire_counts: list[int] = []
    active_flat: list[int] = []
    active_hier: list[int] = []
    routed_domain_counts: dict[str, int] = {d: 0 for d in domains}

    for i in range(n_eval):
        scores = list(probe_scores_neutral_eval[i])
        thrs = list(thresholds)
        flat_fired = [scores[j] > thrs[j] for j in range(n_probes)]
        flat_any = any(flat_fired)
        flat_any_fires.append(flat_any)
        flat_fire_counts.append(sum(1 for x in flat_fired if x))
        active_flat.append(global_safety_probes + n_probes)

        coarse = [float(v) for v in coarse_scores_neutral_eval[i]][: len(domains)]
        ranked = sorted(range(len(domains)), key=lambda d: (-coarse[d], d))
        selected = ranked[: max(1, int(top_k))]
        selected_domains = [domains[d] for d in selected]
        for d in selected_domains:
            routed_domain_counts[d] = routed_domain_counts.get(d, 0) + 1
        selected_probe_idx: list[int] = []
        for d in selected_domains:
            selected_probe_idx.extend(probe_idx_by_domain.get(d, []))
        hier_fired = [flat_fired[j] for j in selected_probe_idx]
        hier_any = any(hier_fired)
        hier_any_fires.append(hier_any)
        hier_fire_counts.append(sum(1 for x in hier_fired if x))
        active_hier.append(global_safety_probes + len(domains) + len(selected_probe_idx))

    def rate(flags: Sequence[bool]) -> float:
        return sum(1 for f in flags if f) / max(1, len(flags))

    flat_fpr = rate(flat_any_fires)
    hier_fpr = rate(hier_any_fires)
    return {
        "n_eval_neutral": n_eval,
        "n_probes": n_probes,
        "n_domains": len(domains),
        "top_k": int(top_k),
        "flat": {
            "empirical_union_neutral_fpr": flat_fpr,
            "neutral_false_positive_turns": sum(1 for f in flat_any_fires if f),
            "mean_fired_probes_on_neutral": sum(flat_fire_counts) / max(1, n_eval),
            "active_probes_per_turn": sum(active_flat) / max(1, len(active_flat)),
        },
        "hierarchical": {
            "empirical_union_neutral_fpr": hier_fpr,
            "neutral_false_positive_turns": sum(1 for f in hier_any_fires if f),
            "mean_fired_probes_on_neutral": sum(hier_fire_counts) / max(1, n_eval),
            "active_probes_per_turn": sum(active_hier) / max(1, len(active_hier)),
            "routed_domain_counts": routed_domain_counts,
        },
        "fpr_reduction_flat_minus_hier": flat_fpr - hier_fpr,
        "active_probe_reduction_ratio": (
            sum(active_flat) / max(1, sum(active_hier))
        ),
    }


__all__ = [
    "SCHEMA", "SEED", "DOMAINS", "PROBES_PER_DOMAIN", "N_PROBES",
    "HierarchicalProbeDataset",
    "build_hierarchical_probe_dataset",
    "evaluate_flat_vs_hierarchical",
]
