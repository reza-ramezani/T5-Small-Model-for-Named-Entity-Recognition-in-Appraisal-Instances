"""Text-to-text target format for sequence-to-sequence span extraction.

A document's spans are serialised as ``label = span text ; label = span text``
(or ``none``). The delimiters use only characters that the T5 SentencePiece
vocabulary can represent. :func:`align_spans` maps generated span strings back
to character offsets, which is what makes seq2seq output comparable to BERT and
LLM output under the same span-level metrics.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .data import Example, Span

SPAN_SEP = " ; "
LABEL_SEP = " = "
EMPTY = "none"


def linearize(example: Example) -> str:
    """Serialise gold spans of ``example`` into the seq2seq target string."""
    if not example.spans:
        return EMPTY
    return SPAN_SEP.join(
        f"{sp.label}{LABEL_SEP}{example.text[sp.start : sp.end]}" for sp in sorted(example.spans)
    )


_SPAN_SPLIT = re.compile(r"\s;\s")
_CHUNK = re.compile(r"^\s*(?P<label>[^\s=;]+)\s*=\s*(?P<text>.+?)\s*$", re.DOTALL)


def delinearize(output: str) -> list[tuple[str, str]]:
    """Parse a generated string into ``(label, span_text)`` pairs; malformed chunks are skipped.

    Splitting requires whitespace on both sides of ``;`` so that a semicolon *inside* a span
    survives. Labels never contain whitespace, ``=`` or ``;``.
    """
    output = output.strip()
    if not output or output.lower() == EMPTY:
        return []
    items: list[tuple[str, str]] = []
    for chunk in _SPAN_SPLIT.split(output):
        match = _CHUNK.match(chunk)
        if match:
            items.append((match["label"].lower(), match["text"]))
    return items


@dataclass
class AlignResult:
    """Outcome of mapping generated span strings onto the source text."""

    spans: list[Span] = field(default_factory=list)
    unaligned: int = 0  # generated string not found in the source (hallucination)
    invalid_label: int = 0  # label outside the known label set


def _candidates(text: str, needle: str) -> list[tuple[int, int]]:
    """All ``(start, end)`` occurrences; exact first, whitespace/case-insensitive as fallback."""
    exact: list[tuple[int, int]] = []
    start = text.find(needle)
    while start != -1:
        exact.append((start, start + len(needle)))
        start = text.find(needle, start + 1)
    if exact:
        return exact
    parts = needle.split()
    if not parts:
        return []
    pattern = re.compile(r"\s+".join(re.escape(p) for p in parts), re.IGNORECASE)
    return [(m.start(), m.end()) for m in pattern.finditer(text)]


def align_spans(
    text: str,
    items: Iterable[tuple[str, str]],
    labels: Collection[str] | None = None,
) -> AlignResult:
    """Locate each generated ``(label, span_text)`` in ``text``.

    Items are consumed left to right: each one prefers the first occurrence after the
    previous span, then falls back to any occurrence that does not overlap an
    already-placed span. Strings that cannot be located count as ``unaligned``.
    """
    from .data import Span  # local import: data imports this module's constants

    result = AlignResult()
    cursor = 0
    for label, span_text in items:
        if labels is not None and label not in labels:
            result.invalid_label += 1
            continue
        cands = _candidates(text, span_text)
        free = [c for c in cands if not any(c[0] < s.end and s.start < c[1] for s in result.spans)]
        ahead = [c for c in free if c[0] >= cursor]
        chosen = (ahead or free or [None])[0]
        if chosen is None:
            result.unaligned += 1
            continue
        result.spans.append(Span(chosen[0], chosen[1], label))
        cursor = chosen[1]
    result.spans.sort()
    return result


def items_from_spans(text: str, spans: Sequence[Span]) -> list[tuple[str, str]]:
    """Inverse view used in tests and few-shot prompt construction."""
    return [(sp.label, text[sp.start : sp.end]) for sp in sorted(spans)]
