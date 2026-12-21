"""Span-level evaluation for flat span extraction.

Three views are reported, because each answers a different question:

* **exact**: boundaries *and* label must match (the strict, comparable-to-NER score).
* **partial**: label must match and the character IoU must be >= ``partial_iou``;
  credits predictions that find the right evaluative item with slightly off boundaries.
* **boundary-only**: exact boundaries, labels ignored; separates *finding* appraisal
  expressions from *classifying* them.

Gold and predicted spans are matched one-to-one (greedy by descending IoU), so a single
prediction can never be credited twice. Confidence intervals come from a document-level
bootstrap, since spans within one document are not independent.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from .data import Span

NONE = "<none>"
_EPS = 1e-12


@dataclass(frozen=True)
class PRF:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int

    @property
    def support(self) -> int:
        return self.tp + self.fn


def prf(tp: int, fp: int, fn: int) -> PRF:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return PRF(precision, recall, f1, tp, fp, fn)


@dataclass(frozen=True)
class Scores:
    min_iou: float
    micro: PRF
    macro: dict[str, float]  # mean of per-label precision / recall / f1
    per_label: dict[str, PRF]


def match_spans(
    gold: Sequence[Span],
    pred: Sequence[Span],
    *,
    min_iou: float = 1.0,
    match_label: bool = True,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """One-to-one greedy matching.

    Returns ``(pairs, unmatched_gold, unmatched_pred)`` as index lists. A pair needs
    ``IoU > 0`` and ``IoU >= min_iou`` (and equal labels if ``match_label``).
    """
    candidates: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if match_label and g.label != p.label:
                continue
            iou = g.iou(p)
            if iou > 0 and iou >= min_iou - _EPS:
                candidates.append((iou, gi, pi))
    candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_g: set[int] = set()
    used_p: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, gi, pi in candidates:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        pairs.append((gi, pi))
    return (
        pairs,
        [i for i in range(len(gold)) if i not in used_g],
        [i for i in range(len(pred)) if i not in used_p],
    )


def _check_parallel(
    gold_docs: Sequence[Sequence[Span]], pred_docs: Sequence[Sequence[Span]]
) -> None:
    if len(gold_docs) != len(pred_docs):
        raise ValueError(f"{len(gold_docs)} gold documents vs {len(pred_docs)} predicted documents")


def _collapse(docs: Sequence[Sequence[Span]]) -> list[list[Span]]:
    return [[Span(s.start, s.end, "span") for s in doc] for doc in docs]


def _doc_counts(gold: Sequence[Span], pred: Sequence[Span], min_iou: float) -> dict[str, list[int]]:
    pairs, fn_idx, fp_idx = match_spans(gold, pred, min_iou=min_iou, match_label=True)
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for gi, _ in pairs:
        counts[gold[gi].label][0] += 1
    for pi in fp_idx:
        counts[pred[pi].label][1] += 1
    for gi in fn_idx:
        counts[gold[gi].label][2] += 1
    return counts


def evaluate_spans(
    gold_docs: Sequence[Sequence[Span]],
    pred_docs: Sequence[Sequence[Span]],
    *,
    min_iou: float = 1.0,
    ignore_labels: bool = False,
) -> Scores:
    """Micro / macro / per-label precision, recall and F1 over a corpus."""
    _check_parallel(gold_docs, pred_docs)
    if ignore_labels:
        gold_docs, pred_docs = _collapse(gold_docs), _collapse(pred_docs)
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for gold, pred in zip(gold_docs, pred_docs, strict=True):
        for label, (tp, fp, fn) in _doc_counts(gold, pred, min_iou).items():
            totals[label][0] += tp
            totals[label][1] += fp
            totals[label][2] += fn
    per_label = {label: prf(*c) for label, c in sorted(totals.items())}
    micro = prf(
        sum(c[0] for c in totals.values()),
        sum(c[1] for c in totals.values()),
        sum(c[2] for c in totals.values()),
    )
    n = len(per_label)
    macro = {
        "precision": sum(s.precision for s in per_label.values()) / n if n else 0.0,
        "recall": sum(s.recall for s in per_label.values()) / n if n else 0.0,
        "f1": sum(s.f1 for s in per_label.values()) / n if n else 0.0,
    }
    return Scores(min_iou=min_iou, micro=micro, macro=macro, per_label=per_label)


def evaluate_all(
    gold_docs: Sequence[Sequence[Span]],
    pred_docs: Sequence[Sequence[Span]],
    partial_iou: float = 0.5,
) -> dict[str, Scores]:
    """The three standard views: ``exact``, ``partial`` and ``boundary_only``."""
    return {
        "exact": evaluate_spans(gold_docs, pred_docs, min_iou=1.0),
        "partial": evaluate_spans(gold_docs, pred_docs, min_iou=partial_iou),
        "boundary_only": evaluate_spans(gold_docs, pred_docs, min_iou=1.0, ignore_labels=True),
    }


def bootstrap_micro_f1(
    gold_docs: Sequence[Sequence[Span]],
    pred_docs: Sequence[Sequence[Span]],
    *,
    min_iou: float = 1.0,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 13,
) -> tuple[float, float]:
    """Percentile bootstrap CI for micro-F1, resampling whole documents."""
    _check_parallel(gold_docs, pred_docs)
    per_doc = []
    for gold, pred in zip(gold_docs, pred_docs, strict=True):
        counts = _doc_counts(gold, pred, min_iou).values()
        per_doc.append(tuple(sum(c[i] for c in counts) for i in range(3)))
    if not per_doc:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(per_doc)
    stats = []
    for _ in range(n_resamples):
        tp = fp = fn = 0
        for idx in (rng.randrange(n) for _ in range(n)):
            d = per_doc[idx]
            tp, fp, fn = tp + d[0], fp + d[1], fn + d[2]
        stats.append(prf(tp, fp, fn).f1)
    stats.sort()
    lo = stats[int((alpha / 2) * (n_resamples - 1))]
    hi = stats[int((1 - alpha / 2) * (n_resamples - 1))]
    return lo, hi


def label_confusion(
    gold_docs: Sequence[Sequence[Span]],
    pred_docs: Sequence[Sequence[Span]],
    *,
    min_iou: float = 0.5,
) -> Counter[tuple[str, str]]:
    """Gold-label x predicted-label counts over *label-agnostically* matched spans.

    Unmatched gold spans appear as ``(gold, "<none>")`` (missed), unmatched predictions as
    ``("<none>", pred)`` (spurious).
    """
    _check_parallel(gold_docs, pred_docs)
    conf: Counter[tuple[str, str]] = Counter()
    for gold, pred in zip(gold_docs, pred_docs, strict=True):
        pairs, fn_idx, fp_idx = match_spans(gold, pred, min_iou=min_iou, match_label=False)
        for gi, pi in pairs:
            conf[(gold[gi].label, pred[pi].label)] += 1
        for gi in fn_idx:
            conf[(gold[gi].label, NONE)] += 1
        for pi in fp_idx:
            conf[(NONE, pred[pi].label)] += 1
    return conf
