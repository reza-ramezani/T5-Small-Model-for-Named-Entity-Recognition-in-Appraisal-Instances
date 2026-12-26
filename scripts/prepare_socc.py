"""Convert the SFU SOCC Appraisal annotations into ``appraisal-ner`` JSONL.

Source: SFU Opinion and Comments Corpus (Kolhatkar et al., 2020), Appraisal layer.
Annotations are WebAnno TSV 3.x files, one per comment, with one row per word::

    1-1 <TAB> 0-4 <TAB> This <TAB> Appreciation[1] <TAB> pos[1] <TAB> Force[2] <TAB> up[2]

Columns: sentence-token id, character range in the comment, word, then the annotation
layers (Attitude label + polarity, Graduation label + polarity). A multi-word span carries
the same ``Label[n]`` on each of its words; a one-word span carries a bare ``Label``.
Several annotations on one word are separated by ``|``.

Output follows ``docs/dataset_card.md`` of the repository: one JSON object per line with
``id``, ``text`` and flat, non-overlapping character ``spans`` (``text[start:end]``).

Label mapping (SOCC -> appraisal-ner): Affect -> affect, Judgment -> judgement,
Appreciation -> appreciation, Force -> force, Focus -> focus. Polarity is dropped.
SOCC has no Engagement annotation, so ``contract`` / ``expand`` do not occur.

Attitude and Graduation are separate layers in SOCC and can cover the same words
(e.g. "pure politics" = Appreciation + Focus). The repository supports flat spans only,
so overlaps are resolved by ``--priority`` (default: Attitude wins) and every dropped
span is counted in the report.

Because Graduation spans are stacked inside Attitude spans, the default (``--layer both``)
discards every Graduation span. To evaluate both layers, convert them separately with
``--layer attitude`` and ``--layer graduation``: both runs keep the same comments (and, with
the same split seed, the same train/validation/test split) and differ only in the spans.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import zipfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

LABEL_MAP = {
    "affect": "affect",
    "judgment": "judgement",
    "judgement": "judgement",
    "appreciation": "appreciation",
    "force": "force",
    "focus": "focus",
}
FAMILY = {
    "affect": "attitude",
    "judgement": "attitude",
    "appreciation": "attitude",
    "force": "graduation",
    "focus": "graduation",
}

_TOKEN_ID = re.compile(r"^\d+-\d+$")
_CHAR_RANGE = re.compile(r"^(\d+)-(\d+)$")
_INDEXED = re.compile(r"^(?P<name>.+?)\[(?P<idx>\d+)\]$")
_UNESCAPE = re.compile(r"\\(.)", re.DOTALL)


def _unescape(value: str) -> str:
    """WebAnno TSV escapes special characters with a backslash."""
    return _UNESCAPE.sub(r"\1", value)


@dataclass(frozen=True)
class RawSpan:
    start: int
    end: int
    label: str

    @property
    def family(self) -> str:
        return FAMILY[self.label]


@dataclass
class Token:
    start: int
    end: int
    word: str
    cells: list[str]


def parse_webanno_tsv(raw: str) -> tuple[list[Token], list[str]]:
    """Return the token rows of one WebAnno TSV file and a list of parse warnings."""
    tokens: list[Token] = []
    warnings: list[str] = []
    for line in raw.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3 or not _TOKEN_ID.match(parts[0]):
            continue  # sub-token rows ("1-1.1") and anything unexpected
        m = _CHAR_RANGE.match(parts[1])
        if not m:
            warnings.append(f"bad character range {parts[1]!r}")
            continue
        tokens.append(Token(int(m[1]), int(m[2]), _unescape(parts[2]), parts[3:]))
    return tokens, warnings


def rebuild_text(tokens: list[Token]) -> str | None:
    """Rebuild the comment from its words and character ranges (gaps become spaces).

    Returns ``None`` if the ranges are inconsistent (overlapping tokens, or a word whose
    length differs from its range), so a broken file is skipped instead of mis-aligned.
    """
    pieces: list[str] = []
    pos = 0
    for tok in tokens:
        if tok.start < pos or len(tok.word) != tok.end - tok.start:
            return None
        pieces.append(" " * (tok.start - pos))
        pieces.append(tok.word)
        pos = tok.end
    return "".join(pieces)


def extract_spans(tokens: list[Token]) -> list[RawSpan]:
    """Collect labelled spans from every annotation column, whatever their order.

    Cells are read by content, not by column position: a value counts only if its name
    (index stripped) is one of the Appraisal labels in ``LABEL_MAP``. Polarity values
    (pos/neg/neu/up/down) and empty markers (``_``, ``*``) are ignored.
    """
    spans: list[RawSpan] = []
    open_spans: dict[tuple[str, str], list[int]] = {}
    for tok in tokens:
        for cell in tok.cells:
            for piece in cell.split("|"):
                piece = piece.strip()
                if piece in ("", "_", "*"):
                    continue
                m = _INDEXED.match(piece)
                name, idx = (m["name"], m["idx"]) if m else (piece, None)
                label = LABEL_MAP.get(_unescape(name).strip().lower())
                if label is None:
                    continue
                if idx is None:
                    spans.append(RawSpan(tok.start, tok.end, label))
                    continue
                key = (label, idx)
                if key in open_spans:
                    open_spans[key][1] = tok.end
                else:
                    open_spans[key] = [tok.start, tok.end]
    spans.extend(RawSpan(s, e, label) for (label, _), (s, e) in open_spans.items())
    return sorted(spans, key=lambda s: (s.start, s.end, s.label))


def resolve_flat(
    spans: list[RawSpan], priority: tuple[str, ...] = ("attitude", "graduation")
) -> tuple[list[RawSpan], Counter]:
    """Make spans non-overlapping. Higher-priority family wins, then longer, then leftmost."""
    rank = {family: i for i, family in enumerate(priority)}
    ordered = sorted(spans, key=lambda s: (rank[s.family], -(s.end - s.start), s.start))
    kept: list[RawSpan] = []
    dropped: Counter = Counter()
    for sp in ordered:
        clash = next((k for k in kept if sp.start < k.end and k.start < sp.end), None)
        if clash is None:
            kept.append(sp)
        elif (sp.start, sp.end, sp.label) == (clash.start, clash.end, clash.label):
            dropped["exact_duplicate"] += 1
        else:
            dropped[f"{sp.label}_dropped_overlapping_{clash.label}"] += 1
    return sorted(kept, key=lambda s: (s.start, s.end)), dropped


def _is_candidate(name: str) -> bool:
    low = name.lower().replace("\\", "/")
    parts = low.split("/")
    if not low.endswith(".tsv") or "__macosx" in parts:
        return False
    if any(w in low for w in ("negation", "constructiv", "toxicity")):
        return False
    return not any(p.endswith("_ser") or p == "source" for p in parts)


def iter_tsv_files(path: Path, _prefix: str = "") -> Iterator[tuple[str, str]]:
    """Yield ``(name, text)`` for every candidate TSV in a folder or (nested) zip file."""
    entries: list[tuple[str, bytes]] = []
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file() and (p.suffix.lower() in (".tsv", ".zip")):
                entries.append((str(p.relative_to(path)), p.read_bytes()))
    else:
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                low = info.filename.lower()
                if info.is_dir():
                    continue
                if low.endswith(".tsv") and _is_candidate(low):
                    entries.append((info.filename, zf.read(info)))
                elif low.endswith(".zip") and "apprais" in low:
                    entries.append((info.filename, zf.read(info)))
    for name, data in entries:
        full = f"{_prefix}{name}"
        if name.lower().endswith(".zip"):
            yield from _iter_nested_zip(data, full + "/")
        elif _is_candidate(name):
            yield full, data.decode("utf-8", errors="replace")


def _iter_nested_zip(data: bytes, prefix: str) -> Iterator[tuple[str, str]]:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if not info.is_dir() and _is_candidate(info.filename):
                yield prefix + info.filename, zf.read(info).decode("utf-8", errors="replace")


def select_appraisal_files(files: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], str]:
    """Prefer final (curation) Appraisal files; fall back with a note if names differ."""
    def has(word: str, pool):
        return [f for f in pool if word in f[0].lower()]

    pool = has("apprais", files)
    note = ""
    if not pool:
        pool, note = files, "no path contains 'appraisal'; using every candidate TSV"
    curated = has("curation", pool)
    if curated:
        return curated, note
    return pool, (note + "; no 'curation' folder, using all files").strip("; ")


def comment_id(name: str) -> str:
    p = Path(name.replace("\\", "/"))
    stem = p.stem
    if stem.upper().startswith("CURATION_USER") or stem.lower() in {"curation_user", "user"}:
        return p.parent.name
    return re.sub(r"_cleaned$", "", stem)


def convert(
    source: str | Path,
    priority: tuple[str, ...] = ("attitude", "graduation"),
    keep_unannotated: bool = True,
    layer: str = "both",
) -> tuple[list[dict], dict]:
    """Convert a SOCC zip/folder into JSONL-ready records plus a report dictionary.

    ``layer`` is ``"both"`` (resolve Attitude/Graduation overlaps by ``priority``),
    ``"attitude"`` or ``"graduation"`` (keep only the spans of that layer).
    """
    if layer not in ("both", "attitude", "graduation"):
        raise ValueError(f"layer must be 'both', 'attitude' or 'graduation', got {layer!r}")
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(source)
    files = list(iter_tsv_files(source))
    chosen, note = select_appraisal_files(files)
    if not chosen:
        raise SystemExit(
            f"No WebAnno .tsv files found in {source}. Expected something like "
            "<...>/appraisal/curation/<comment-id>/CURATION_USER.tsv"
        )

    report: dict = {
        "source": str(source),
        "tsv_files_found": len(files),
        "tsv_files_used": len(chosen),
        "selection_note": note,
        "skipped_inconsistent_offsets": 0,
        "skipped_empty": 0,
        "skipped_duplicate_text": 0,
        "parse_warnings": 0,
        "spans_before_flattening": 0,
        "spans_dropped": Counter(),
    }
    records: list[dict] = []
    seen_text: set[str] = set()
    seen_ids: Counter = Counter()
    for name, raw in sorted(chosen):
        tokens, warns = parse_webanno_tsv(raw)
        report["parse_warnings"] += len(warns)
        text = rebuild_text(tokens)
        if text is None:
            report["skipped_inconsistent_offsets"] += 1
            continue
        if not text.strip():
            report["skipped_empty"] += 1
            continue
        key = " ".join(text.split()).lower()
        if key in seen_text:
            report["skipped_duplicate_text"] += 1
            continue
        raw_spans = extract_spans(tokens)
        if layer != "both":
            raw_spans = [s for s in raw_spans if s.family == layer]
        report["spans_before_flattening"] += len(raw_spans)
        spans, dropped = resolve_flat(raw_spans, priority)
        report["spans_dropped"].update(dropped)
        if not spans and not keep_unannotated:
            continue
        seen_text.add(key)
        cid = comment_id(name)
        seen_ids[cid] += 1
        if seen_ids[cid] > 1:
            cid = f"{cid}__{seen_ids[cid]}"
        records.append(
            {
                "id": cid,
                "text": text,
                "spans": [{"start": s.start, "end": s.end, "label": s.label} for s in spans],
            }
        )
    report["documents_written"] = len(records)
    report["documents_without_spans"] = sum(not r["spans"] for r in records)
    report["spans_written"] = sum(len(r["spans"]) for r in records)
    report["spans_dropped"] = dict(report["spans_dropped"])
    report["label_counts"] = dict(
        sorted(Counter(s["label"] for r in records for s in r["spans"]).items())
    )
    report["overlap_priority"] = list(priority)
    report["layer"] = layer
    return records, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="SOCC zip file or extracted folder")
    ap.add_argument("--output", default="data/raw/appraisal.jsonl")
    ap.add_argument(
        "--priority",
        nargs=2,
        choices=["attitude", "graduation"],
        default=["attitude", "graduation"],
        help="which layer wins when Attitude and Graduation spans overlap",
    )
    ap.add_argument(
        "--layer",
        choices=["both", "attitude", "graduation"],
        default="both",
        help="keep one Appraisal layer (needed to obtain Graduation spans) or resolve both",
    )
    ap.add_argument("--drop-unannotated", action="store_true", help="omit comments without spans")
    args = ap.parse_args(argv)

    records, report = convert(
        args.input, tuple(args.priority), not args.drop_unannotated, args.layer
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out.with_suffix(".report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {len(records)} documents to {out}")
    return 0 if records else 1


if __name__ == "__main__":
    sys.exit(main())
