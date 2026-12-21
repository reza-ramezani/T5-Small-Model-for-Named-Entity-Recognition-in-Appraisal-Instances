"""Render metric objects as Markdown / CSV for READMEs and papers."""

from __future__ import annotations

import csv
import io
from collections import Counter
from collections.abc import Sequence

from .metrics import NONE, Scores


def scores_markdown(title: str, scores: Scores) -> str:
    lines = [
        f"### {title}",
        "",
        "| Label | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, s in scores.per_label.items():
        lines.append(f"| {label} | {s.precision:.3f} | {s.recall:.3f} | {s.f1:.3f} | {s.support} |")
    m = scores.micro
    lines.append(f"| **micro** | {m.precision:.3f} | {m.recall:.3f} | {m.f1:.3f} | {m.support} |")
    mac = scores.macro
    lines.append(
        f"| **macro** | {mac['precision']:.3f} | {mac['recall']:.3f} | {mac['f1']:.3f} | |"
    )
    return "\n".join(lines) + "\n"


def confusion_csv(conf: Counter[tuple[str, str]], labels: Sequence[str]) -> str:
    """Gold-by-predicted matrix; the ``<none>`` column/row holds missed/spurious spans."""
    axis = [*labels, NONE]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["gold\\pred", *axis])
    for g in axis:
        writer.writerow([g, *(conf.get((g, p), 0) for p in axis)])
    return buf.getvalue()
