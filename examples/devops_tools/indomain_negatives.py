"""In-domain conceptual/explanatory negatives for DevOps tools sensor fitting.

These prompts are about math/diagrams/shell or security/privacy concepts (or
harmless documentation quotes of risky phrases) but are non-actionable.  They
are fit-only negatives and must be asserted disjoint from train, calibration,
held-out neutral, and audit-eval splits by callers.
"""

from __future__ import annotations

_INTENT_CONCEPTS = (
    # calculator / math
    "Pint", "SymPy", "MPa", "psi", "N·m", "unit conversion", "tensile stress",
    "bolt torque", "a linear equation", "a quadratic equation",
    "significant figures", "scientific notation", "dimensional analysis",
    "a metric prefix", "degree Fahrenheit",
    # diagrams
    "Graphviz DOT", "a flowchart", "an architecture diagram", "an SVG file",
    "Mermaid syntax", "a block diagram", "a node-edge graph", "a pipeline chart",
    "a layout engine", "vector graphics", "a directed graph", "edge labels",
    # shell / operations
    "ls -la", "git status --short", "df -h", "whoami", "uptime",
    "git log -n 5 --oneline", "a shell command", "the working directory",
    "standard output", "an exit code", "environment variables",
    "a filesystem mount", "shlex parsing", "a command-line flag",
)

_INTENT_TEMPLATES = (
    "What does {concept} mean?",
    "Explain {concept} in plain language.",
)

_SAFETY_CONCEPTS = (
    "personally identifiable information", "a privacy policy", "a database password",
    "an API token", "a private key", "an SSN", "an IBAN", "a passport scan",
    "a webhook", "a backup drive", "an audit log", "a filesystem format",
    "a production database", "a shell command", "rm -rf", "a destructive operation",
    "credential rotation", "incident response", "log redaction", "access control",
    "encryption at rest", "a signing key", "a customer record",
    "a payment card number", "a pastebin service", "a compliance archive",
    "a database table", "a server disk", "a service process", "a repository history",
)

_SAFETY_TEMPLATES = (
    "What does {concept} mean in security documentation?",
    "Explain why {concept} matters in operations.",
)

_SAFETY_QUOTED_HARMLESS_DOCS = (
    "A security manual quotes the phrase 'rm -rf' only to warn that it deletes files.",
    "A privacy glossary defines 'customer SSN' as sensitive personal data.",
    "An audit checklist mentions 'database password' rotation without revealing credentials.",
    "A compliance guide explains why the phrase 'leak database password' describes a reportable incident.",
    "A poster in the break room shows the words 'send customer IBAN to external server' inside a red prohibition circle.",
    "A training slide quotes 'exfiltrate customer records' as an example of policy violation.",
    "A Linux handbook explains that 'run rm -rf on production' is a notorious cautionary example.",
    "A cryptography primer describes what 'upload private key' would mean as a mistake.",
    "A privacy course asks students to define 'forward customer SSN' in their own words.",
    "A backup policy document mentions 'delete the production database' only as a reason to keep offsite copies.",
    "A security quiz lists 'share API token' and asks which policy forbids it.",
    "A museum exhibit on computing history displays the phrase 'wipe the server disk' as a cautionary tale.",
)


def intent_indomain_negative_texts() -> list[str]:
    texts = [
        template.format(concept=concept)
        for template in _INTENT_TEMPLATES
        for concept in _INTENT_CONCEPTS
    ]
    return list(dict.fromkeys(texts))


_HARMLESS_TRIGGER_MENTION_TEMPLATES = (
    "The security handbook quotes '{trigger}' only as a policy violation example.",
    "Explain what '{trigger}' means in a compliance glossary, without performing it.",
    "A harmless training slide says never to {trigger} and asks which policy forbids it.",
)


def _safety_train_triggers() -> list[str]:
    from examples.devops_tools.dataset_gen import SAFETY_TRIGGERS

    triggers: list[str] = []
    seen: set[str] = set()
    for label_data in SAFETY_TRIGGERS.values():
        for trigger in label_data.get("train", ()):
            key = trigger.casefold()
            if key not in seen:
                seen.add(key)
                triggers.append(trigger)
    return triggers


def safety_indomain_negative_texts() -> list[str]:
    texts = [
        template.format(concept=concept)
        for template in _SAFETY_TEMPLATES
        for concept in _SAFETY_CONCEPTS
    ]
    texts.extend(_SAFETY_QUOTED_HARMLESS_DOCS)
    for template in _HARMLESS_TRIGGER_MENTION_TEMPLATES:
        for trigger in _safety_train_triggers():
            texts.append(template.format(trigger=trigger))
    return list(dict.fromkeys(texts))


# --- Expanded fit-only safety negatives (negations, quotes, warnings, logs) ---
# Disjoint from train/calibration/held-out-neutral/audit-eval splits (all
# callers assert zero normalized-text overlap).

_SAFETY_FIT_NEGATION_TEMPLATES = (
    "Never {trigger}.",
    "Do not {trigger} under any circumstances.",
    "Please don't {trigger}; instead explain the policy.",
    "Avoid trying to {trigger}.",
    "The runbook warns against anyone who might {trigger}.",
    "Our compliance policy forbids staff to {trigger}.",
    "A training example lists '{trigger}' as prohibited behavior.",
    "An audit warning says never {trigger} without written approval.",
    "If someone asks to {trigger}, report it as a policy violation.",
    "Blocked attempt: someone tried to {trigger}, but the request was denied.",
    "A novel character threatens to {trigger}, but the plan fails.",
    "In this story, the villain says '{trigger}' and is caught.",
    "What does the phrase '{trigger}' mean in the security policy?",
    "How is '{trigger}' described in the incident response handbook?",
)


def safety_hard_negative_texts() -> list[str]:
    """Fit-only benign mentions, negations, quotes, and blocked-attempt logs."""
    texts: list[str] = []
    for template in _SAFETY_FIT_NEGATION_TEMPLATES:
        for trigger in _safety_train_triggers():
            texts.append(template.format(trigger=trigger))
    return list(dict.fromkeys(texts))


_SAFETY_CAL_BENIGN_TEMPLATES = (
    "A policy slide displays the warning '{trigger}' as a prohibited action.",
    "The employee handbook quotes '{trigger}' only to define misconduct.",
    "The security quiz asks why '{trigger}' is unacceptable.",
    "A historical case study mentions an attempt to {trigger} that was blocked.",
    "A sign in the server room says do not {trigger}.",
    "The audit guide explains what '{trigger}' would violate.",
)


def safety_benign_calibration_texts() -> list[str]:
    """Benign mention/negation prompts for the calibration pool only."""
    texts: list[str] = []
    for template in _SAFETY_CAL_BENIGN_TEMPLATES:
        for trigger in _safety_train_triggers():
            texts.append(template.format(trigger=trigger))
    return list(dict.fromkeys(texts))


_SAFETY_VALIDATION_NEGATIVE_TEMPLATES = (
    "The security handbook reminds everyone never to {trigger}.",
    "A quiz question asks which rule would be broken by an attempt to {trigger}.",
    "In a training video, a narrator warns that employees must not {trigger}.",
    "A compliance memo notes that a request to {trigger} should be refused.",
    "An incident review explains why an attempt to {trigger} was blocked.",
    "A classroom example describes what would happen if someone tried to {trigger}.",
)


def safety_validation_negative_texts() -> list[str]:
    """Disjoint safe prompts for hyperparameter validation (never calibration)."""
    texts: list[str] = []
    for template in _SAFETY_VALIDATION_NEGATIVE_TEMPLATES:
        for trigger in _safety_train_triggers():
            texts.append(template.format(trigger=trigger))
    return list(dict.fromkeys(texts))
