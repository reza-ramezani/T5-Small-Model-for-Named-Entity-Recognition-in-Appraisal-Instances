"""Core data structures and JSONL (de)serialisation for span annotations.

File format (one JSON object per line)::

    {"id": "s1", "text": "The regime's brutal policy failed.",
     "spans": [{"start": 4, "end": 10, "label": "judgement"}]}

Offsets are Python string indices (``text[start:end]``). Spans must be flat
(non-overlapping): this package treats Appraisal extraction as flat span NER.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .linearize import SPAN_SEP


class DataError(ValueError):
    """Raised when an annotation file is malformed."""


@dataclass(frozen=True, order=True)
class Span:
    """A labelled character span ``[start, end)``."""

    start: int
    end: int
    label: str

    @property
    def length(self) -> int:
        return self.end - self.start

    def overlap(self, other: Span) -> int:
        """Number of characters shared with ``other``."""
        return max(0, min(self.end, other.end) - max(self.start, other.start))

    def iou(self, other: Span) -> float:
        """Intersection-over-union of the two character ranges."""
        inter = self.overlap(other)
        if inter == 0:
            return 0.0
        return inter / (self.length + other.length - inter)

    def to_dict(self) -> dict[str, int | str]:
        return {"start": self.start, "end": self.end, "label": self.label}


@dataclass
class Example:
    """A document with gold (or predicted) spans."""

    id: str
    text: str
    spans: list[Span] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "spans": [s.to_dict() for s in sorted(self.spans)],
        }


def read_jsonl(path: str | Path) -> list[Example]:
    """Load examples from a JSONL file, raising :class:`DataError` on bad rows."""
    path = Path(path)
    examples: list[Example] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            try:
                spans = [
                    Span(int(s["start"]), int(s["end"]), str(s["label"]).strip().lower())
                    for s in obj.get("spans", [])
                ]
                examples.append(
                    Example(
                        id=str(obj.get("id", lineno - 1)), text=obj["text"], spans=sorted(spans)
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise DataError(f"{path}:{lineno}: malformed record ({exc!r})") from exc
    return examples


def write_jsonl(path: str | Path, examples: Iterable[Example]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")


def validate_examples(
    examples: Sequence[Example], labels: Iterable[str] | None = None
) -> list[str]:
    """Return a list of human-readable problems (empty list means the data is clean)."""
    issues: list[str] = []
    allowed = set(labels) if labels is not None else None
    seen_ids: set[str] = set()
    for ex in examples:
        if ex.id in seen_ids:
            issues.append(f"{ex.id}: duplicate id")
        seen_ids.add(ex.id)
        if not ex.text.strip():
            issues.append(f"{ex.id}: empty text")
        previous: Span | None = None
        for sp in sorted(ex.spans):
            if not (0 <= sp.start < sp.end <= len(ex.text)):
                issues.append(f"{ex.id}: span {sp.start}-{sp.end} out of bounds")
                continue
            if allowed is not None and sp.label not in allowed:
                issues.append(f"{ex.id}: unknown label {sp.label!r}")
            if previous is not None and sp.start < previous.end:
                issues.append(
                    f"{ex.id}: overlapping spans {previous.start}-{previous.end} "
                    f"and {sp.start}-{sp.end} (only flat annotation is supported)"
                )
            if SPAN_SEP in ex.text[sp.start : sp.end]:
                issues.append(f"{ex.id}: span {sp.start}-{sp.end} contains the T5 separator")
            previous = sp
    return issues


def infer_labels(examples: Iterable[Example]) -> list[str]:
    """Sorted label inventory observed in the data."""
    return sorted({sp.label for ex in examples for sp in ex.spans})


def split_examples(
    examples: Sequence[Example],
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 13,
) -> tuple[list[Example], list[Example], list[Example]]:
    """Deterministic shuffled train/validation/test split."""
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6 or min(ratios) < 0:
        raise ValueError("ratios must be three non-negative numbers summing to 1")
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    n_train = round(ratios[0] * len(order))
    n_val = round(ratios[1] * len(order))
    pick = [examples[i] for i in order]
    return pick[:n_train], pick[n_train : n_train + n_val], pick[n_train + n_val :]
