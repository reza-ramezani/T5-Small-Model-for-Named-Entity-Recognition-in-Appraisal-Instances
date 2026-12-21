"""Appraisal-aware error taxonomy.

Every gold/predicted span is assigned exactly one error type. Label confusions are split
into *within-system* (e.g. judgement vs. appreciation, both ATTITUDE) and *across-system*
(e.g. affect vs. force) using the hierarchy in :mod:`appraisal_ner.schema`; this is the
hook for linguistically grounded interpretation of model behaviour. The code surfaces
and counts the cases; interpreting *why* they occur is a manual analytic step.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from .data import Example, Span
from .metrics import match_spans
from .schema import DEFAULT_HIERARCHY, system_of


class ErrorType(str, Enum):
    CORRECT = "correct"
    BOUNDARY = "boundary_error"  # right label, wrong extent
    LABEL_WITHIN_SYSTEM = "label_confusion_within_system"
    LABEL_ACROSS_SYSTEM = "label_confusion_across_systems"
    MISSED = "missed"  # gold span with no overlapping prediction
    SPURIOUS = "spurious"  # prediction with no overlapping gold span


@dataclass(frozen=True)
class ErrorRecord:
    doc_id: str
    kind: ErrorType
    gold: Span | None
    pred: Span | None


def classify_errors(
    gold_examples: Sequence[Example],
    pred_docs: Sequence[Sequence[Span]],
    *,
    min_iou: float = 0.5,
    hierarchy: dict[str, str] | None = None,
) -> list[ErrorRecord]:
    """Assign an :class:`ErrorType` to every span in the corpus."""
    if len(gold_examples) != len(pred_docs):
        raise ValueError("gold and predictions must be parallel")
    hierarchy = hierarchy or DEFAULT_HIERARCHY
    records: list[ErrorRecord] = []
    for ex, pred in zip(gold_examples, pred_docs, strict=True):
        gold = sorted(ex.spans)
        pred = sorted(pred)
        pairs, fn_idx, fp_idx = match_spans(gold, pred, min_iou=min_iou, match_label=False)
        for gi, pi in pairs:
            g, p = gold[gi], pred[pi]
            if g.label == p.label:
                same_bounds = (g.start, g.end) == (p.start, p.end)
                kind = ErrorType.CORRECT if same_bounds else ErrorType.BOUNDARY
            elif system_of(g.label, hierarchy) == system_of(p.label, hierarchy) != "other":
                kind = ErrorType.LABEL_WITHIN_SYSTEM
            else:
                kind = ErrorType.LABEL_ACROSS_SYSTEM
            records.append(ErrorRecord(ex.id, kind, g, p))
        records += [ErrorRecord(ex.id, ErrorType.MISSED, gold[gi], None) for gi in fn_idx]
        records += [ErrorRecord(ex.id, ErrorType.SPURIOUS, None, pred[pi]) for pi in fp_idx]
    return records


def summarize(records: Sequence[ErrorRecord]) -> Counter[str]:
    return Counter(r.kind.value for r in records)


def top_label_confusions(
    records: Sequence[ErrorRecord], n: int = 10
) -> list[tuple[tuple[str, str], int]]:
    """Most frequent (gold, predicted) label confusions."""
    counts = Counter(
        (r.gold.label, r.pred.label)
        for r in records
        if r.kind in (ErrorType.LABEL_WITHIN_SYSTEM, ErrorType.LABEL_ACROSS_SYSTEM)
        and r.gold is not None
        and r.pred is not None
    )
    return counts.most_common(n)


def _snippet(text: str, span: Span, window: int = 40) -> str:
    lo, hi = max(0, span.start - window), min(len(text), span.end + window)
    return (
        ("..." if lo else "")
        + text[lo : span.start]
        + "**["
        + text[span.start : span.end]
        + "]**"
        + text[span.end : hi]
        + ("..." if hi < len(text) else "")
    )


def render_markdown(
    records: Sequence[ErrorRecord],
    examples: Sequence[Example],
    *,
    per_type: int = 5,
) -> str:
    """Markdown report: counts, top confusions and illustrative examples per error type."""
    texts = {ex.id: ex.text for ex in examples}
    counts = summarize(records)
    total = sum(counts.values()) or 1
    lines = ["# Error analysis", "", "| Error type | Count | Share |", "|---|---:|---:|"]
    for kind in ErrorType:
        c = counts.get(kind.value, 0)
        lines.append(f"| {kind.value} | {c} | {c / total:.1%} |")
    confusions = top_label_confusions(records)
    if confusions:
        lines += ["", "## Most frequent label confusions (gold -> predicted)", ""]
        lines += [f"- {g} -> {p}: {c}" for (g, p), c in confusions]
    for kind in ErrorType:
        if kind is ErrorType.CORRECT:
            continue
        selected = [r for r in records if r.kind is kind][:per_type]
        if not selected:
            continue
        lines += ["", f"## Examples: {kind.value}", ""]
        for r in selected:
            anchor = r.gold or r.pred
            assert anchor is not None
            text = texts.get(r.doc_id, "")
            lines.append(f"- `{r.doc_id}` gold={r.gold.label if r.gold else '-'} "
                         f"pred={r.pred.label if r.pred else '-'}: {_snippet(text, anchor)}")
    return "\n".join(lines) + "\n"
