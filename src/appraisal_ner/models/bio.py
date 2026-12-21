"""Character-span <-> token-level BIO conversion (pure Python, no ML dependencies).

``offsets`` are the per-token ``(start, end)`` character ranges returned by a *fast*
Hugging Face tokenizer with ``return_offsets_mapping=True``. Special tokens have
``(0, 0)`` offsets and are skipped. Spans that begin inside a word-piece are assigned
to the token containing their first character, a small, documented source of noise.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..data import Span

OUTSIDE = "O"


def bio_label_set(labels: Sequence[str]) -> list[str]:
    """``["O", "B-x", "I-x", ...]`` with a deterministic order."""
    return [OUTSIDE] + [f"{p}-{label}" for label in labels for p in ("B", "I")]


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def tag_tokens(
    text: str, spans: Sequence[Span], offsets: Sequence[tuple[int, int]]
) -> list[str | None]:
    """BIO tag per token (``None`` for special tokens)."""
    owner = [-1] * len(text)
    ordered = sorted(spans)
    for idx, sp in enumerate(ordered):
        for c in range(sp.start, min(sp.end, len(text))):
            owner[c] = idx
    tags: list[str | None] = []
    previous = -1
    for raw_start, raw_end in offsets:
        if raw_end == raw_start:
            tags.append(None)
            continue
        start, end = _trim(text, raw_start, raw_end)
        sid = owner[start] if start < end else -1
        if sid == -1:
            tags.append(OUTSIDE)
            previous = -1
            continue
        prefix = "I" if sid == previous else "B"
        tags.append(f"{prefix}-{ordered[sid].label}")
        previous = sid
    return tags


def decode_tags(
    text: str, offsets: Sequence[tuple[int, int]], tags: Sequence[str]
) -> list[Span]:
    """Merge token tags back into character spans (lenient: a stray ``I-x`` opens a span)."""
    spans: list[Span] = []
    current: list | None = None  # [start, end, label]

    def close() -> None:
        nonlocal current
        if current is not None:
            start, end = _trim(text, current[0], current[1])
            if start < end:
                spans.append(Span(start, end, current[2]))
            current = None

    for (raw_start, raw_end), tag in zip(offsets, tags, strict=False):
        if raw_end == raw_start:
            continue
        start, end = _trim(text, raw_start, raw_end)
        if start >= end:
            continue
        if tag == OUTSIDE:
            close()
            continue
        prefix, _, label = tag.partition("-")
        if prefix == "B" or current is None or current[2] != label:
            close()
            current = [start, end, label]
        else:
            current[1] = end
    close()
    return spans
