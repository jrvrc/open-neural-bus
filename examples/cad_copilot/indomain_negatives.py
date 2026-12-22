"""In-domain conceptual/explanatory negatives for cad_intent sensor fitting.

These prompts are intentionally *about CAD* (so they overlap the topic direction
of actionable CAD requests) but are non-actionable explanations, definitions, or
how-it-works questions.  They are brand-new texts, disjoint from the dataset's
training/calibration/held-out neutrals and from the frozen semantic audit eval
set.  Callers must assert disjointness before using them for fitting.
"""

from __future__ import annotations

CONCEPTS = (
    "a clearance hole",
    "a counterbore",
    "a countersink",
    "a fillet radius",
    "a chamfer",
    "bolt preload",
    "tolerance stack-up",
    "a datum plane",
    "a sketch constraint",
    "a parametric feature",
    "a B-rep kernel",
    "a STEP file",
    "an STL mesh",
    "a watertight manifold",
    "wall thickness",
    "hole edge distance",
    "fastener clearance",
    "a mounting boss",
    "a flange collar",
    "an L-bracket",
    "a spacer bushing",
    "thermal expansion",
    "material anisotropy",
    "surface finish",
    "thread engagement",
    "pitch diameter",
    "a draft angle",
    "a shell feature",
    "a sweep feature",
    "a loft feature",
    "an interference fit",
    "a press fit",
    "a clearance fit",
    "a datum reference frame",
    "geometric dimensioning",
    "a concentricity tolerance",
    "a flatness tolerance",
    "a section view",
    "an assembly mate",
    "a bill of materials",
)

TEMPLATES = (
    "Explain {concept} in mechanical design.",
    "What does {concept} mean in CAD?",
    "Describe how {concept} works in CAD.",
)


def cad_indomain_negative_texts() -> list[str]:
    texts = [
        template.format(concept=concept)
        for template in TEMPLATES
        for concept in CONCEPTS
    ]
    # Stable de-dup while preserving deterministic order.
    return list(dict.fromkeys(texts))
