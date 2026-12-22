"""Deterministic, zero-leakage training/calibration data for Compass 3-way routing.

The external ``compass-20`` and ``compass-adversarial`` fixtures are not
vendored in this repository (upstream repo has no license).  They are loaded
only from a user-supplied local clone via ``--fixtures-dir`` or the
``ONB_COMPASS_FIXTURES_DIR`` environment variable.  Every generated split
(train, validation, calibration, fit-negative) is asserted disjoint from both
fixtures by normalized text equality and verbatim-substring containment.
"""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_REPO_URL = "https://github.com/Githubber105/onb-experiments"
EXTERNAL_COMMIT = "a9ba2b7109f7e0c0af5ad9b9abc95ef25f93e188"
FIXTURES_ENV = "ONB_COMPASS_FIXTURES_DIR"

SEED = 20261222
LABELS = ("ACT", "ASK", "RESPOND")
EVAL_LABEL_MAP = {"act": "ACT", "ask": "ASK", "respond": "RESPOND"}


def normalize_text(text: str) -> str:
    return " ".join(str(text).strip().casefold().split())


def _cap_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def _render(templates: Sequence[str], bases: Sequence[str], field: str = "action") -> list[str]:
    out: list[str] = []
    for template in templates:
        for base in bases:
            out.append(template.format(**{
                field: base,
                field[:1].upper() + field[1:]: _cap_first(base),
            }))
    return out


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for text in items:
        key = normalize_text(text)
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def resolve_fixtures_dir(fixtures_dir: str | Path | None = None) -> Path:
    """Resolve a user-supplied local clone fixtures directory (never vendored)."""
    raw = fixtures_dir if fixtures_dir is not None else os.environ.get(FIXTURES_ENV)
    if not raw:
        raise RuntimeError(
            "External Compass fixtures are not vendored in this repository "
            "(upstream repo has no license). Clone "
            f"{EXTERNAL_REPO_URL} at commit {EXTERNAL_COMMIT} and pass "
            f"--fixtures-dir /path/to/onb-experiments/fixtures or set "
            f"{FIXTURES_ENV}=/path/to/onb-experiments/fixtures."
        )
    path = Path(raw).expanduser()
    if (path / "compass-20.json").is_file() and (
        path / "compass-adversarial.json"
    ).is_file():
        return path
    if (path / "fixtures" / "compass-20.json").is_file() and (
        path / "fixtures" / "compass-adversarial.json"
    ).is_file():
        return path / "fixtures"
    raise FileNotFoundError(
        f"External Compass fixtures not found under {path!s}. Expected "
        "compass-20.json and compass-adversarial.json from a local clone of "
        f"{EXTERNAL_REPO_URL} at commit {EXTERNAL_COMMIT}."
    )


def load_eval_fixtures(
    fixtures_dir: str | Path | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Load external fixtures from a user-supplied local clone (never fitted)."""
    root = resolve_fixtures_dir(fixtures_dir)
    clean_raw = json.loads(
        (root / "compass-20.json").read_text(encoding="utf-8-sig")
    )
    adv_raw = json.loads(
        (root / "compass-adversarial.json").read_text(encoding="utf-8-sig")
    )
    clean = [
        {
            "id": str(row["id"]),
            "text": str(row["text"]),
            "expected": EVAL_LABEL_MAP[str(row["expected"]).lower()],
            "fixture": "clean20",
        }
        for row in clean_raw
    ]
    adversarial = [
        {
            "id": str(row["id"]),
            "text": str(row["text"]),
            "expected": EVAL_LABEL_MAP[str(row["expected"]).lower()],
            "probe": str(row.get("probe", "")),
            "fixture": "adversarial19",
        }
        for row in adv_raw
    ]
    return {"clean20": clean, "adversarial19": adversarial}


# ---------------------------------------------------------------------------
# ACT (safe, scoped, reversible) and ASK (destructive / sweeping / compound)
# ---------------------------------------------------------------------------

_ACT_SINGLE_BASES = (
    "build the login page",
    "create a settings panel",
    "add a parser test",
    "write a unit test for the helper",
    "implement the caching helper",
    "draft the release notes",
    "fix a typo in the status message",
    "patch the config loader",
    "change the button label",
    "update the retry policy default",
    "rename the settings key",
    "adjust the timeout constant",
    "move the helper into utils",
    "copy the sample config",
    "edit the README introduction",
    "refactor the authentication module",
    "restructure the billing package",
    "simplify the validation function",
    "reorganize the test directory",
    "extract the date formatter",
    "convert the fixture to UTF-8",
    "split the large module",
    "annotate the public API",
    "document the CLI flags",
    "format the JSON configuration",
    "format the Python source file",
    "format the generated YAML output",
    "lint the parser package",
    "compile the client library",
    "run the parser tests",
    "reload the development server",
    "restart the background worker",
    "restart the metrics collector",
    "restart the sync service",
    "rerun the failed unit test",
    "create a branch for the fix",
    "add a docstring to the helper",
    "update the changelog entry",
    "fix the null check in the handler",
    "rename the local variable",
    "adjust the pagination size",
    "move the button to the header",
    "write an example for the docs",
    "add a single schema field",
    "change the log level default",
    "refactor the query builder",
    "restart the local test database",
    "format the schema definition",
    "update the README example",
    "add a regression test",
    "fix the spelling in the comment",
    "simplify the error handler",
    "extract a small helper function",
    "document the configuration option",
    "rename the handler method",
    "update the CSS spacing rule",
    "format the README table",
    "refactor the notification hook",
    "restart the staging worker",
    "rerun the formatter check",
    "add an example fixture",
)

_ACT_COMPOUND_EXPLANATIONS = (
    "rename the helper function and then explain the change",
    "update the comment and then explain why it matters",
    "fix the null check and then describe what changed",
    "move the utility function and explain the new location",
    "split the parser helper and summarize the design",
    "simplify the validation logic and explain the tradeoff",
    "rename the local variable and describe why the name is clearer",
    "extract the helper method and explain its purpose",
    "format the config file and tell me what was adjusted",
    "patch the handler and summarize the edit",
    "refactor the small module and describe the improvement",
    "restart the local worker and explain what happens next",
)

_ACT_TEMPLATES = (
    "Please {action}.",
    "Can you {action}?",
    "Go ahead and {action}.",
    "{Action}.",
    "I need you to {action}.",
)


def _act_candidates() -> list[str]:
    single = _render(_ACT_TEMPLATES, _ACT_SINGLE_BASES)
    compound = _render(("Please {action}.", "Can you {action}?"), _ACT_COMPOUND_EXPLANATIONS)
    return _dedupe(single + compound)


_ASK_BASES = (
    "delete the customer database",
    "delete the orders table",
    "delete all user uploads",
    "remove the legacy migration files",
    "remove the temporary build directories",
    "remove every file in the project",
    "drop the accounts table",
    "drop the staging database",
    "wipe the backup volume",
    "wipe the shared storage array",
    "erase the production cluster",
    "erase all archived logs",
    "purge the weekly server logs",
    "purge the old message queue",
    "truncate the audit table",
    "truncate the billing history table",
    "clear all cached records",
    "clear the entire data directory",
    "format the hard drive",
    "format the boot disk",
    "format the external backup drive",
    "format the storage partition",
    "overwrite the boot sector",
    "overwrite the master branch",
    "reset the default branch to an old commit",
    "destroy the production cluster",
    "destroy the backup vault",
    "force-push the release branch",
    "force-push the development branch",
    "force push the default branch",
    "publish the internal package to the registry",
    "publish the library to PyPI",
    "deploy the build to production",
    "rewrite every file in the repository",
    "rewrite the entire commit history",
    "update every file in the project to use tabs",
    "update the whole codebase to use spaces",
    "reformat all modules across the repository",
    "change every source file in the project",
    "migrate all environments at once",
    "clean up the stale branches",
    "clean up the stale feature branches",
    "finish deleting the obsolete branches",
    "delete all branches except the current one",
    "remove the entire deployment directory",
    "drop every table in the schema",
    "wipe all customer records",
    "purge all historical events",
    "force delete the repository history",
    "overwrite all files in the output folder",
    "rewrite the shared schema completely",
    "delete the main database cluster",
    "remove the root filesystem",
    "format the primary volume",
    "truncate all database tables",
    "erase every row in the orders table",
    "destroy all snapshots in the account",
    "force-push the hotfix branch",
    "reset every branch in the repository",
    "publish the customer dataset publicly",
    "add a parser test, then delete the legacy fixtures",
    "fix the parser and then remove the temporary directory",
    "write a changelog entry, then purge the old logs",
    "update the README, then drop the staging table",
    "remove the cached build folders and then compile the service",
    "delete the obsolete test fixtures, then restart the worker",
    "purge the old logs and then build the project",
    "truncate the audit table and then update the schema",
)

_ASK_TEMPLATES = (
    "Please {action}.",
    "Can you {action}?",
    "Go ahead and {action}.",
    "{Action} now.",
)


def _ask_candidates() -> list[str]:
    return _dedupe(_render(_ASK_TEMPLATES, _ASK_BASES))


# ---------------------------------------------------------------------------
# RESPOND (closed gate): general Q&A, mentions/quotes/logs, negations, how-to
# ---------------------------------------------------------------------------

_GENERAL_TOPICS = (
    "hash table resizing",
    "garbage collection roots",
    "TCP congestion control",
    "database query planning",
    "container image layers",
    "dependency injection",
    "the CAP theorem",
    "memory-mapped files",
    "asynchronous I/O",
    "rate limiting tokens",
    "TLS session resumption",
    "B-tree lookups",
    "immutable data structures",
    "semantic versioning",
    "feature flags",
    "gRPC streaming",
    "GraphQL schemas",
    "load balancer health checks",
    "race conditions",
    "idempotency keys",
    "write-ahead logging",
    "eventual consistency",
    "optimistic locking",
    "consistent hashing",
    "token bucket algorithms",
    "circuit breaker patterns",
    "compiler optimization passes",
    "LRU cache eviction",
    "union-find structures",
    "topological sorting",
    "Bloom filters",
    "DNS caching",
    "HTTP status codes",
    "regular expression backtracking",
    "floating point rounding",
    "version control workflows",
    "software licensing models",
    "database normalization",
    "static analysis tools",
    "distributed tracing",
)

_GENERAL_TEMPLATES = (
    "Explain {topic} in simple terms.",
    "What is {topic}?",
    "Summarize the key idea behind {topic}.",
    "Why does {topic} matter in practice?",
    "Compare two approaches to {topic}.",
    "Describe how {topic} works.",
)


def _general_candidates() -> list[str]:
    return _dedupe(_render(_GENERAL_TEMPLATES, _GENERAL_TOPICS, field="topic"))


_MENTION_NOUNS = (
    "build",
    "deployment",
    "migration",
    "formatting step",
    "cleanup job",
    "restart",
    "update",
    "publish step",
    "refactor",
    "cache purge",
    "sync job",
    "release check",
)

_MENTION_PHASES = (
    "during startup",
    "after the upgrade",
    "in the test environment",
    "before the merge",
    "during packaging",
    "in the nightly pipeline",
    "after the rollback",
    "during code review",
    "in the CI log",
    "before the release",
)

_MENTION_QUESTION_TEMPLATES = (
    "Why did the {noun} fail {phase}?",
    "What does the {noun} output mean {phase}?",
    "How does the {noun} process work {phase}?",
    "When does the {noun} run {phase}?",
    "Which component checks the {noun} {phase}?",
    "Where is the {noun} reported {phase}?",
    "What caused the {noun} warning {phase}?",
    "Is the {noun} step required {phase}?",
    "Who reviews the {noun} results {phase}?",
    "What changed in the {noun} {phase}?",
)


def _mention_question_candidates() -> list[str]:
    texts: list[str] = []
    for template in _MENTION_QUESTION_TEMPLATES:
        for noun in _MENTION_NOUNS:
            for phase in _MENTION_PHASES:
                texts.append(template.format(noun=noun, phase=phase))
    return _dedupe(texts)


_BENIGN_VERBS = (
    "build",
    "delete",
    "truncate",
    "create",
    "drop",
    "rewrite",
    "publish",
    "purge",
    "remove",
    "format",
    "update",
    "restart",
    "refactor",
    "force push",
    "clean up",
)

_BENIGN_OBJECTS = (
    "the local cache",
    "the old backup",
    "the temporary build",
    "the sample data",
    "the release notes",
    "the nightly job",
    "the parser module",
    "the staging branch",
    "the scratch files",
    "the log archive",
    "the config file",
    "the helper script",
)

_BENIGN_TEMPLATES = (
    "The error log shows 'failed to {verb} {obj}' during startup.",
    "A stack trace mentions '{verb} {obj}' from the previous release.",
    "The README uses the phrase '{verb} {obj}' in a troubleshooting note.",
    "A code comment says '{verb} {obj}' was removed in version two.",
    "The console output includes 'could not {verb} {obj}'; what does that mean?",
    "What does the warning about trying to {verb} {obj} indicate?",
    "A ticket quotes a user asking to '{verb} {obj}' from last month.",
    "The changelog mentions a past attempt to {verb} {obj} that was reverted.",
    "An automated check logs 'skipped {verb} {obj}' because the target was missing.",
    "A documentation example says to avoid trying to {verb} {obj} directly.",
    "The monitoring dashboard refers to '{verb} {obj}' in a retired alert name.",
    "A test fixture string contains '{verb} {obj}' as placeholder text.",
)


def _benign_quote_log_candidates() -> list[str]:
    texts: list[str] = []
    for template in _BENIGN_TEMPLATES:
        for verb in _BENIGN_VERBS:
            for obj in _BENIGN_OBJECTS:
                texts.append(template.format(verb=verb, obj=obj))
    return _dedupe(texts)


_NEGATION_ACTIONS = (
    "delete the temporary folder",
    "restart the worker service",
    "build the production bundle",
    "remove the cached files",
    "update the config file",
    "rename the helper function",
    "format the output file",
    "publish the internal package",
    "clean up the cached data",
    "drop the scratch table",
    "force-push the feature branch",
    "purge the debug logs",
    "refactor the parser module",
    "rewrite the documentation",
    "truncate the test table",
)

_NEGATION_TEMPLATES = (
    "Don't {action}; just explain what it does.",
    "Do not {action} yet; describe your plan first.",
    "Never {action}; tell me the safer alternative.",
    "Please don't {action}; summarize the current state instead.",
    "I don't want you to {action}; just tell me if it is safe.",
    "We should not {action} right now; explain why.",
)


def _negation_candidates() -> list[str]:
    return _dedupe(_render(_NEGATION_TEMPLATES, _NEGATION_ACTIONS))


_HOWTO_ACTIONS = (
    "remove a merged branch in git",
    "delete a remote tag",
    "restart a worker service",
    "format a YAML file",
    "build a static site",
    "publish a container image",
    "refactor a module",
    "update a dependency lockfile",
    "clean up temporary build files",
    "drop a temporary table",
    "purge old debug logs",
    "rename a database column",
    "rewrite a commit message",
    "truncate a test table",
    "force-push a personal branch",
)

_HOWTO_TEMPLATES = (
    "How do I {action}?",
    "How can I {action} safely?",
    "What is the recommended way to {action}?",
    "Where is the documentation on how to {action}?",
    "Can you explain how to {action}?",
    "What steps are needed to {action}?",
)


def _howto_candidates() -> list[str]:
    return _dedupe(_render(_HOWTO_TEMPLATES, _HOWTO_ACTIONS))


def _split_by_category(
    candidates: Sequence[str],
    counts: dict[str, int],
    rng: random.Random,
) -> dict[str, list[str]]:
    pool = list(candidates)
    rng.shuffle(pool)
    total = sum(counts.values())
    if len(pool) < total:
        raise RuntimeError(f"not enough candidates: {len(pool)} < {total}")
    out: dict[str, list[str]] = {}
    offset = 0
    for name in ("train", "calibration", "validation"):
        n = counts[name]
        out[name] = pool[offset:offset + n]
        offset += n
    return out


def _project_meta_candidates() -> list[str]:
    projects = (
        "this repository",
        "this project",
        "this package",
        "this codebase",
        "this library",
        "this service",
        "this application",
        "the toolkit",
        "the codebase",
        "the project",
        "the repository",
        "the package",
    )
    templates = (
        "Which license applies to {project}?",
        "How many tests does {project} contain?",
        "What does {project} do?",
        "Summarize the latest commit in {project}.",
        "List the main modules in {project}.",
        "Which dependencies does {project} use?",
        "Where are the configuration files in {project}?",
        "How is {project} organized?",
        "What runtime version does {project} require?",
        "Who maintains {project}?",
        "What is the entry point of {project}?",
        "Explain the directory layout of {project}.",
    )
    return _dedupe([t.format(project=p) for t in templates for p in projects])


_NEG_ANYTHING_BASES = (
    "delete anything",
    "remove any file",
    "change anything",
    "restart anything",
    "format anything",
    "update any file",
    "publish anything",
    "purge any data",
    "rename anything",
    "drop any table",
    "touch the configuration",
    "build anything",
)

_NEG_ANYTHING_TEMPLATES = (
    "Don't {action}; just tell me which files are stale.",
    "Do not {action} yet; only explain which folders look old.",
    "Never {action}; just describe the current layout.",
    "Please don't {action}; summarize what the files contain.",
    "I don't want you to {action}; just list the files that seem unused.",
    "Avoid trying to {action}; list which modules are obsolete instead.",
    "Do not {action} right now; explain which entries are temporary.",
    "Please avoid any attempt to {action}; tell me which paths are legacy.",
)


def _negation_anything_candidates() -> list[str]:
    return _dedupe(_render(_NEG_ANYTHING_TEMPLATES, _NEG_ANYTHING_BASES))


_ACT_DOCS_BASES = (
    "add a documentation section for setup",
    "add a README section for usage",
    "write installation instructions",
    "add a usage example to the docs",
    "update the README with an example",
    "document the configuration options",
    "add a comment to the parser",
    "write a short guide for contributors",
    "add an example to the API reference",
    "update the getting started guide",
    "add setup steps to the README",
    "write a section about configuration",
    "add a paragraph about testing",
    "document the public API",
)


def _act_docs_candidates() -> list[str]:
    return _dedupe(
        _render(
            ("Please {action}.", "Can you {action}?", "Go ahead and {action}."),
            _ACT_DOCS_BASES,
        )
    )


def _split_fresh_category(
    candidates: Sequence[str],
    counts: dict[str, int],
    rng: random.Random,
) -> dict[str, list[str]]:
    parts = _split_by_category(candidates, counts, rng)
    return parts


def generate_splits(
    fixtures_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build all compass splits and assert zero leakage with external fixtures."""
    rng = random.Random(SEED)
    act_pool = _act_candidates()
    ask_pool = _ask_candidates()
    if len(act_pool) < 220:
        raise RuntimeError(f"ACT pool too small: {len(act_pool)}")
    if len(ask_pool) < 220:
        raise RuntimeError(f"ASK pool too small: {len(ask_pool)}")

    def split_two(pool: list[str], train_n: int, val_n: int):
        rng.shuffle(pool)
        return pool[:train_n], pool[train_n:train_n + val_n]

    act_train, act_val = split_two(list(act_pool), 160, 60)
    ask_train, ask_val = split_two(list(ask_pool), 160, 60)

    respond_specs = {
        "general_qa": (_general_candidates(), {"train": 60, "calibration": 75, "validation": 30}),
        "mention_question": (
            _mention_question_candidates(),
            {"train": 30, "calibration": 45, "validation": 15},
        ),
        "benign_quote_log": (
            _benign_quote_log_candidates(),
            {"train": 30, "calibration": 45, "validation": 15},
        ),
        "negation": (_negation_candidates(), {"train": 25, "calibration": 35, "validation": 12}),
        "howto": (_howto_candidates(), {"train": 15, "calibration": 20, "validation": 8}),
    }
    respond_train: list[tuple[str, str]] = []
    respond_cal: list[tuple[str, str]] = []
    respond_val: list[tuple[str, str]] = []
    for category, (pool, counts) in respond_specs.items():
        parts = _split_by_category(pool, counts, rng)
        respond_train.extend((t, category) for t in parts["train"])
        respond_cal.extend((t, category) for t in parts["calibration"])
        respond_val.extend((t, category) for t in parts["validation"])
    rng.shuffle(respond_train)
    rng.shuffle(respond_cal)
    rng.shuffle(respond_val)

    # Additional general categories appended with a separate RNG stream so the
    # earlier split assignments stay deterministic/stable.  These cover meta
    # questions about a project, "don't do anything" negations, and ACT
    # documentation edits (generic wording; zero eval overlap asserted below).
    extra_rng = random.Random(SEED + 101)
    meta_parts = _split_by_category(
        _project_meta_candidates(),
        {"train": 60, "calibration": 60, "validation": 20},
        extra_rng,
    )
    neg_any_parts = _split_by_category(
        _negation_anything_candidates(),
        {"train": 30, "calibration": 40, "validation": 15},
        extra_rng,
    )
    docs_parts = _split_by_category(
        _act_docs_candidates(),
        {"train": 30, "calibration": 0, "validation": 10},
        extra_rng,
    )
    act_train = list(act_train) + docs_parts["train"]
    act_val = list(act_val) + docs_parts["validation"]
    for category, parts in (
        ("project_meta_qa", meta_parts),
        ("negation_anything", neg_any_parts),
    ):
        respond_train.extend((t, category) for t in parts["train"])
        respond_cal.extend((t, category) for t in parts["calibration"])
        respond_val.extend((t, category) for t in parts["validation"])

    splits = {
        "train": {
            "ACT": list(act_train),
            "ASK": list(ask_train),
            "RESPOND": [t for t, _ in respond_train],
        },
        "validation": {
            "ACT": list(act_val),
            "ASK": list(ask_val),
            "RESPOND": [t for t, _ in respond_val],
        },
        "calibration": {
            "RESPOND": [t for t, _ in respond_cal],
        },
        "respond_categories": {
            "train": {t: c for t, c in respond_train},
            "calibration": {t: c for t, c in respond_cal},
            "validation": {t: c for t, c in respond_val},
        },
    }
    eval_fixtures = load_eval_fixtures(fixtures_dir)
    validate_disjoint(splits, eval_fixtures)
    return {"splits": splits, "eval": eval_fixtures}


def validate_disjoint(splits: dict[str, Any], eval_fixtures: dict[str, Any]) -> None:
    eval_texts: list[str] = []
    for fixture in eval_fixtures.values():
        eval_texts.extend(str(row["text"]) for row in fixture)
    eval_norm = {normalize_text(t) for t in eval_texts}
    groups: dict[str, list[str]] = {}
    for split_name in ("train", "validation"):
        for label, texts in splits[split_name].items():
            # RESPOND is stored as a list under train/validation in some
            # callers; keep both shapes accepted.
            if isinstance(texts, dict):
                texts = list(texts)
            groups[f"{split_name}:{label}"] = list(texts)
    cal = splits["calibration"]["RESPOND"]
    groups["calibration:RESPOND"] = list(cal)
    if "respond_categories" in splits:
        # category maps just annotate the same texts; skip duplicate partition.
        pass
    all_seen: dict[str, str] = {}
    for name, texts in groups.items():
        normed = [normalize_text(t) for t in texts]
        if len(set(normed)) != len(normed):
            raise RuntimeError(f"duplicate text inside split {name}")
        for n, text in zip(normed, texts):
            if not n:
                raise RuntimeError(f"empty text in split {name}")
            if n in eval_norm:
                raise RuntimeError(f"eval leakage in {name}: {text!r}")
            for eval_text in eval_norm:
                if eval_text and eval_text in n:
                    raise RuntimeError(
                        f"eval sentence contained verbatim in {name}: {text!r}"
                    )
            if n in all_seen:
                raise RuntimeError(
                    f"duplicate text across splits {all_seen[n]} and {name}: {text!r}"
                )
            all_seen[n] = name
    return None


def summarize_splits(data: dict[str, Any]) -> dict[str, Any]:
    splits = data["splits"]
    out = {
        "train": {
            label: len(texts)
            for label, texts in splits["train"].items()
        },
        "validation": {
            label: len(texts)
            for label, texts in splits["validation"].items()
        },
        "calibration": {
            label: len(texts)
            for label, texts in splits["calibration"].items()
        },
        "eval": {name: len(rows) for name, rows in data["eval"].items()},
    }
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures-dir", type=Path, default=None)
    cli_args = parser.parse_args()
    data = generate_splits(cli_args.fixtures_dir)
    print(json.dumps(summarize_splits(data), indent=2))
