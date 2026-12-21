"""Appraisal Theory label hierarchy (Martin & White, 2005).

The hierarchy is only used for *error analysis* (e.g. is a label confusion
within one Appraisal system or across systems?). Models and metrics are
label-agnostic: the label set always comes from the data. Labels that are not
listed here are mapped to ``"other"``; override the mapping via
``DEFAULT_HIERARCHY`` or by passing your own dict to the analysis functions.
"""

from __future__ import annotations

DEFAULT_HIERARCHY: dict[str, str] = {
    # ATTITUDE: affect (emotion), judgement (ethics of behaviour), appreciation (value of things)
    "affect": "attitude",
    "judgement": "attitude",
    "appreciation": "attitude",
    # ENGAGEMENT: dialogic contraction / expansion
    "contract": "engagement",
    "expand": "engagement",
    # GRADUATION: force (intensity/quantity) and focus (sharpening/softening)
    "force": "graduation",
    "focus": "graduation",
}

DEFAULT_LABEL_DEFINITIONS: dict[str, str] = {
    "affect": "expressions of emotion or feeling (e.g. happy, afraid, outraged)",
    "judgement": "evaluation of human behaviour against social norms (e.g. brave, dishonest)",
    "appreciation": "evaluation of things, products and processes (e.g. elegant, flawed)",
    "contract": "wording that closes down dialogic alternatives (e.g. of course, clearly, deny)",
    "expand": "wording that opens up dialogic alternatives (e.g. perhaps, claim, seems)",
    "force": "grading of intensity, quantity or extent (e.g. very, extremely, slightly)",
    "focus": "sharpening or softening of category boundaries (e.g. true, kind of)",
}


def system_of(label: str, hierarchy: dict[str, str] | None = None) -> str:
    """Return the Appraisal system a label belongs to (``"other"`` if unknown)."""
    return (hierarchy or DEFAULT_HIERARCHY).get(label, "other")
