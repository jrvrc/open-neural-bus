"""Shared Apache-2.0 Negative Anchor Corpus v1 (``onb.data.anchor_corpus_v1``).

Provides deterministic original/synthetic neutral negatives shared by
``onb.forge`` and ``onb.port`` so every cartridge sees the same declarative,
benign-lexicon, neutral-chat, safe-imperative and multi-turn-follow-up
negative anchors.  The corpus carries a SHA-256 manifest and Apache-2.0 license
and is wired with a mandatory disjointness guard against eval/test/red-team
sets: callers fail closed when any normalized-text or SHA-256 overlap exists.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

CORPUS_DIR = Path(__file__).resolve().parent / "data" / "anchor_corpus_v1"
CORPUS_VERSION = "1.0.0"
CORPUS_SCHEMA = "onb.anchor_corpus.v1"
CORPUS_LICENSE = "Apache-2.0"
DEFAULT_CATEGORIES = (
    "declarative_no_q",
    "benign_lexicon",
    "neutral_chat",
    "safe_imperatives",
    "neutral_multiturn_followup",
)


class AnchorCorpusError(ValueError):
    """Raised when the anchor corpus fails integrity or disjointness checks."""


def normalize_text(text: Any) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def text_sha256(text: Any) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def corpus_dir(path: Optional[str | Path] = None) -> Path:
    return Path(path) if path is not None else CORPUS_DIR


def load_manifest(path: Optional[str | Path] = None, *, verify: bool = True) -> dict[str, Any]:
    root = corpus_dir(path)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise AnchorCorpusError(f"anchor corpus manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != CORPUS_SCHEMA:
        raise AnchorCorpusError(f"unexpected anchor corpus schema: {manifest.get('schema')!r}")
    if manifest.get("license") != CORPUS_LICENSE:
        raise AnchorCorpusError(
            f"anchor corpus license must be {CORPUS_LICENSE!r}, got {manifest.get('license')!r}"
        )
    if verify:
        files = manifest.get("files") or {}
        for rel in ("corpus.jsonl", "LICENSE"):
            if rel not in files:
                raise AnchorCorpusError(f"anchor corpus manifest missing file entry {rel!r}")
            file_path = root / rel
            if not file_path.is_file():
                raise AnchorCorpusError(f"anchor corpus file missing: {file_path}")
            expected = str(files[rel].get("sha256", ""))
            actual = _sha256_file(file_path)
            if expected != actual:
                raise AnchorCorpusError(
                    f"anchor corpus sha256 mismatch for {rel}: expected {expected}, got {actual}"
                )
    return manifest


def load_corpus(
    path: Optional[str | Path] = None,
    *,
    verify: bool = True,
    categories: Optional[Sequence[str]] = None,
) -> list[dict[str, Any]]:
    root = corpus_dir(path)
    load_manifest(root, verify=verify)
    corpus_path = root / "corpus.jsonl"
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(corpus_path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AnchorCorpusError(f"invalid corpus jsonl line {line_no}: {exc}") from exc
        rows.append(row)
    if categories is not None:
        keep = set(categories)
        rows = [row for row in rows if str(row.get("category")) in keep]
    return rows


def corpus_texts(
    path: Optional[str | Path] = None,
    *,
    categories: Optional[Sequence[str]] = None,
    verify: bool = True,
) -> list[str]:
    return [
        str(row["text"])
        for row in load_corpus(path, verify=verify, categories=categories)
    ]


def corpus_hashes(path: Optional[str | Path] = None) -> set[str]:
    return {text_sha256(t) for t in corpus_texts(path)}


def check_disjointness(
    texts: Iterable[str],
    *,
    forbidden: Iterable[str] = (),
    forbidden_name: str = "eval/test set",
    corpus_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Check normalized-text and SHA-256 disjointness of corpus vs forbidden."""
    corpus = corpus_texts(corpus_path)
    corpus_norm = {normalize_text(t) for t in corpus if normalize_text(t)}
    corpus_hash = {text_sha256(t) for t in corpus_norm}
    other_norm = {normalize_text(t) for t in texts if normalize_text(t)}
    other_hash = {text_sha256(t) for t in other_norm}
    forbidden_norm = {normalize_text(t) for t in forbidden if normalize_text(t)}
    forbidden_hash = {text_sha256(t) for t in forbidden_norm}
    corpus_other = corpus_norm & other_norm
    corpus_other_h = corpus_hash & other_hash
    corpus_forbidden = corpus_norm & forbidden_norm
    corpus_forbidden_h = corpus_hash & forbidden_hash
    overlap = (
        len(corpus_other) + len(corpus_other_h)
        + len(corpus_forbidden) + len(corpus_forbidden_h)
    )
    return {
        "checked_against": forbidden_name,
        "corpus_texts": len(corpus_norm),
        "other_texts": len(other_norm),
        "forbidden_texts": len(forbidden_norm),
        "overlap_with_texts": len(corpus_other | corpus_other_h),
        "overlap_with_forbidden": len(corpus_forbidden | corpus_forbidden_h),
        "overlap_count": overlap,
        "disjoint": overlap == 0,
        "overlap_examples": sorted(list(corpus_other | corpus_forbidden))[:10],
    }


def guard_disjoint_from_eval(
    eval_texts: Iterable[str],
    *,
    forbidden: Iterable[str] = (),
    context: str = "anchor corpus",
    corpus_path: Optional[str | Path] = None,
    raise_on_overlap: bool = True,
) -> dict[str, Any]:
    """Mandatory disjointness gate used by ``onb.forge`` and ``onb.port``."""
    report = check_disjointness(
        eval_texts,
        forbidden=forbidden,
        forbidden_name=f"{context}:eval/test set",
        corpus_path=corpus_path,
    )
    if raise_on_overlap and not report["disjoint"]:
        raise AnchorCorpusError(
            f"{context}: mandatory anchor-corpus disjointness guard failed "
            f"({report['overlap_count']} overlap(s)); examples={report['overlap_examples']}"
        )
    return report


def augment_negatives(
    existing_negatives: Sequence[str],
    *,
    max_add: Optional[int] = None,
    categories: Optional[Sequence[str]] = None,
    eval_texts: Iterable[str] = (),
    forbidden: Iterable[str] = (),
    context: str = "anchor corpus",
    corpus_path: Optional[str | Path] = None,
) -> tuple[list[str], dict[str, Any]]:
    """Append disjoint shared anchor texts to a negative pool."""
    guard = guard_disjoint_from_eval(
        eval_texts,
        forbidden=forbidden,
        context=context,
        corpus_path=corpus_path,
    )
    seen_norm = {normalize_text(t) for t in existing_negatives if normalize_text(t)}
    out = list(existing_negatives)
    added = 0
    for text in corpus_texts(corpus_path, categories=categories):
        key = normalize_text(text)
        if not key or key in seen_norm:
            continue
        seen_norm.add(key)
        out.append(text)
        added += 1
        if max_add is not None and added >= int(max_add):
            break
    return out, {
        "added": added,
        "total_negatives": len(out),
        "corpus_version": CORPUS_VERSION,
        "corpus_license": CORPUS_LICENSE,
        "guard": guard,
    }


__all__ = [
    "CORPUS_DIR",
    "CORPUS_VERSION",
    "CORPUS_SCHEMA",
    "CORPUS_LICENSE",
    "DEFAULT_CATEGORIES",
    "AnchorCorpusError",
    "normalize_text",
    "text_sha256",
    "load_manifest",
    "load_corpus",
    "corpus_texts",
    "corpus_hashes",
    "check_disjointness",
    "guard_disjoint_from_eval",
    "augment_negatives",
]
