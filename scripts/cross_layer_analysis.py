#!/usr/bin/env python
"""Cross-layer analysis of the SOCC Attitude and Graduation runs.

The repository evaluates *flat* span extraction, so Attitude and Graduation (which is stacked
inside Attitude spans in SOCC) are trained and tested in two separate runs. This script
re-computes every reported number from the stored predictions, then aggregates the two runs and
analyses their relationship. It writes tables, statistics and figures to ``results/analysis/``.

Inputs
------
``--data-root``     ``<root>/<layer>/{train,validation,test}.jsonl`` (flat-span JSONL with text;
                    produced by ``scripts/prepare_socc.py`` + ``appraisal-ner split``; the
                    comment text is licensed CC BY-NC-SA 4.0 and is therefore not in the repo)
``--results-root``  ``<root>/<layer>/systems/<system>/{predictions_test.jsonl,eval/metrics.json}``
                    (predictions carry ids and spans only; text is re-attached from the gold
                    test file by id and the match is asserted)

Everything is deterministic (fixed seeds, pure-Python statistics). Analyses are tagged
``confirmatory`` (re-computation of stored metrics, paired tests of the three systems) or
``exploratory`` (everything else); the tag is written into the output tables/summary.

Usage::

    python scripts/cross_layer_analysis.py --data-root data/processed --results-root results
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from appraisal_ner.analysis import classify_errors
from appraisal_ner.data import Example, Span, read_jsonl
from appraisal_ner.metrics import evaluate_all, match_spans, prf

LAYERS = ("attitude", "graduation")
SYSTEMS = ("t5-small", "bert-base", "llm-fewshot")
SYSTEM_NAMES = {
    "t5-small": "T5-small",
    "bert-base": "BERT-base",
    "llm-fewshot": "LLM few-shot",
}
LAYER_LABELS = {
    "attitude": ("affect", "appreciation", "judgement"),
    "graduation": ("focus", "force"),
}
VIEWS = {"exact": 1.0, "partial": 0.5}
SEED = 13


# --------------------------------------------------------------------------- statistics helpers


def f1_of(vec: Sequence[float]) -> float:
    return prf(int(vec[0]), int(vec[1]), int(vec[2])).f1


def doc_counts(
    gold: Sequence[Span], pred: Sequence[Span], min_iou: float, ignore_labels: bool = False
) -> dict[str, list[int]]:
    """Per-label ``[tp, fp, fn]`` of one document (same matching as ``metrics.evaluate_spans``)."""
    if ignore_labels:
        gold = [Span(s.start, s.end, "span") for s in gold]
        pred = [Span(s.start, s.end, "span") for s in pred]
    pairs, fn_idx, fp_idx = match_spans(gold, pred, min_iou=min_iou, match_label=True)
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for gi, _ in pairs:
        out[gold[gi].label][0] += 1
    for pi in fp_idx:
        out[pred[pi].label][1] += 1
    for gi in fn_idx:
        out[gold[gi].label][2] += 1
    return out


def total_vec(counts: dict[str, list[int]]) -> tuple[int, int, int]:
    return tuple(sum(c[i] for c in counts.values()) for i in range(3))  # type: ignore[return-value]


def bootstrap(
    per_doc: Sequence[Sequence[float]],
    stat: Callable[[Sequence[float]], float],
    n_resamples: int,
    seed: int = SEED,
) -> list[float]:
    """Document-level bootstrap replicates of ``stat(sum of per-document vectors)``.

    The draw order (``n`` calls of ``randrange(n)`` per resample) is identical to
    ``appraisal_ner.metrics.bootstrap_micro_f1`` so single-system CIs reproduce the stored ones.
    """
    rng = random.Random(seed)
    n, k = len(per_doc), len(per_doc[0])
    reps = []
    for _ in range(n_resamples):
        acc = [0.0] * k
        for _ in range(n):
            d = per_doc[rng.randrange(n)]
            for j in range(k):
                acc[j] += d[j]
        reps.append(stat(acc))
    return reps


def percentile_ci(reps: Sequence[float], alpha: float = 0.05) -> tuple[float, float]:
    s = sorted(reps)
    b = len(s)
    return s[int((alpha / 2) * (b - 1))], s[int((1 - alpha / 2) * (b - 1))]


def paired_pvalue(reps: Sequence[float]) -> float:
    """Two-sided bootstrap p-value for 'difference == 0' (add-one smoothed)."""
    b = len(reps)
    le = sum(1 for r in reps if r <= 0)
    ge = sum(1 for r in reps if r >= 0)
    return min(1.0, 2 * (min(le, ge) + 1) / (b + 1))


def holm(pvals: Sequence[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj = [0.0] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def ranks(xs: Sequence[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else float("nan")


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    return pearson(ranks(x), ranks(y))


def spearman_perm_p(x: Sequence[float], y: Sequence[float], b: int = 10000, seed: int = SEED):
    rho = spearman(x, y)
    if math.isnan(rho):
        return rho, float("nan")
    rng = random.Random(seed)
    ry, rx = ranks(y), ranks(x)
    ys = list(ry)
    hits = 0
    for _ in range(b):
        rng.shuffle(ys)
        if abs(pearson(rx, ys)) >= abs(rho) - 1e-12:
            hits += 1
    return rho, (hits + 1) / (b + 1)


def partial_spearman(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> float:
    """Spearman correlation of x and y controlling for z (Pearson on ranks, first order)."""
    rxy, rxz, ryz = spearman(x, y), spearman(x, z), spearman(y, z)
    den = math.sqrt((1 - rxz**2) * (1 - ryz**2))
    return (rxy - rxz * ryz) / den if den else float("nan")


def chi2_stat(table: Sequence[Sequence[int]]) -> float:
    rows = [sum(r) for r in table]
    cols = [sum(c) for c in zip(*table, strict=True)]
    total = sum(rows)
    stat = 0.0
    for i, r in enumerate(table):
        for j, obs in enumerate(r):
            exp = rows[i] * cols[j] / total
            if exp:
                stat += (obs - exp) ** 2 / exp
    return stat


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def words(text: str) -> int:
    return len(text.split())


def median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if not n:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def quantile(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    pos = q * (len(s) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


# --------------------------------------------------------------------------------- IO helpers


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r])


def load_predictions(path: Path, gold: Sequence[Example]) -> list[list[Span]]:
    """Read id+spans prediction rows and align them to ``gold`` by id (asserting order)."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    ids = [r["id"] for r in rows]
    if ids != [g.id for g in gold]:
        raise ValueError(f"{path}: prediction ids differ from the gold test ids / order")
    out = []
    for r, g in zip(rows, gold, strict=True):
        if "text" in r and r["text"] != g.text:
            raise ValueError(f"{path}: text mismatch for {g.id}")
        out.append(
            sorted(Span(int(s["start"]), int(s["end"]), str(s["label"])) for s in r["spans"])
        )
    return out


class Data:
    """All gold data and predictions, keyed by layer / system."""

    def __init__(self, data_root: Path, results_root: Path) -> None:
        self.splits: dict[str, dict[str, list[Example]]] = {}
        for layer in LAYERS:
            self.splits[layer] = {
                sp: read_jsonl(data_root / layer / f"{sp}.jsonl")
                for sp in ("train", "validation", "test")
            }
        self.pred: dict[tuple[str, str], list[list[Span]]] = {}
        self.stored: dict[tuple[str, str], dict] = {}
        for layer in LAYERS:
            for system in SYSTEMS:
                base = results_root / layer / "systems" / system
                self.pred[(layer, system)] = load_predictions(
                    base / "predictions_test.jsonl", self.splits[layer]["test"]
                )
                self.stored[(layer, system)] = json.loads(
                    (base / "eval" / "metrics.json").read_text(encoding="utf-8")
                )

    def test(self, layer: str) -> list[Example]:
        return self.splits[layer]["test"]

    def all_docs(self, layer: str) -> list[Example]:
        s = self.splits[layer]
        return s["train"] + s["validation"] + s["test"]


# ------------------------------------------------------------------------------- analyses


def check_integrity(data: Data) -> list[list]:
    """Cross-run consistency checks. Returns rows ``[check, result, detail]``."""
    rows = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        rows.append([name, "PASS" if ok else "FAIL", detail])

    a, g = data.splits["attitude"], data.splits["graduation"]
    for sp in ("train", "validation", "test"):
        same_ids = [e.id for e in a[sp]] == [e.id for e in g[sp]]
        same_txt = [e.text for e in a[sp]] == [e.text for e in g[sp]]
        add(f"split '{sp}': identical ids and order across layers", same_ids, f"n={len(a[sp])}")
        add(f"split '{sp}': identical texts across layers", same_txt)
    sets = {sp: {e.id for e in a[sp]} for sp in a}
    add(
        "splits are pairwise disjoint",
        not (
            sets["train"] & sets["validation"]
            or sets["train"] & sets["test"]
            or sets["validation"] & sets["test"]
        ),
    )
    for layer in LAYERS:
        bad = 0
        for e in data.all_docs(layer):
            for s in e.spans:
                if not (0 <= s.start < s.end <= len(e.text)) or s.label not in LAYER_LABELS[layer]:
                    bad += 1
        add(f"{layer}: all spans in bounds with expected labels", bad == 0, f"violations={bad}")
        overlaps = 0
        for e in data.all_docs(layer):
            sp = sorted(e.spans)
            overlaps += sum(1 for x, y in zip(sp, sp[1:], strict=False) if y.start < x.end)
        add(f"{layer}: gold spans are flat (no overlaps)", overlaps == 0, f"overlaps={overlaps}")
        for system in SYSTEMS:
            preds = data.pred[(layer, system)]
            bad = sum(
                1
                for doc, ex in zip(preds, data.test(layer), strict=True)
                for s in doc
                if not (0 <= s.start < s.end <= len(ex.text))
                or s.label not in LAYER_LABELS[layer]
            )
            ov = sum(
                1
                for doc in preds
                for x, y in zip(doc, doc[1:], strict=False)
                if y.start < x.end
            )
            add(
                f"{layer}/{system}: predictions in bounds, valid labels, flat",
                bad == 0 and ov == 0,
                f"invalid={bad}, overlaps={ov}",
            )
    return rows


def verify_stored(data: Data, n_boot: int) -> tuple[list[list], bool]:
    """Recompute every number in each stored ``metrics.json`` and compare (tolerance 1e-9)."""
    rows, ok_all, n_checked = [], True, 0
    from appraisal_ner.metrics import bootstrap_micro_f1  # local: only needed here

    for layer in LAYERS:
        gold = [e.spans for e in data.test(layer)]
        for system in SYSTEMS:
            stored = data.stored[(layer, system)]
            res = evaluate_all(gold, data.pred[(layer, system)], partial_iou=0.5)
            worst = 0.0
            n = 0
            for view, sc in res.items():
                st = stored["scores"][view]
                items = {f"micro.{k}": getattr(sc.micro, k) for k in ("precision", "recall", "f1")}
                items.update({f"micro.{k}": getattr(sc.micro, k) for k in ("tp", "fp", "fn")})
                items.update({f"macro.{k}": v for k, v in sc.macro.items()})
                for lab, p in sc.per_label.items():
                    for k in ("precision", "recall", "f1", "tp", "fp", "fn"):
                        items[f"{lab}.{k}"] = getattr(p, k)
                ref = {f"micro.{k}": v for k, v in st["micro"].items()}
                ref.update({f"macro.{k}": v for k, v in st["macro"].items()})
                for lab, p in st["per_label"].items():
                    ref.update({f"{lab}.{k}": v for k, v in p.items()})
                for k, v in ref.items():
                    worst = max(worst, abs(items[k] - v))
                    n += 1
            ci_worst = 0.0
            for view, key in (("exact", "exact"), ("partial", "partial")):
                lo, hi = bootstrap_micro_f1(
                    gold,
                    data.pred[(layer, system)],
                    min_iou=VIEWS[view],
                    n_resamples=n_boot,
                    seed=SEED,
                )
                ci = stored.get("micro_f1_ci95", {}).get(key)
                if ci is not None and n_boot == 1000:
                    ci_worst = max(ci_worst, abs(lo - ci[0]), abs(hi - ci[1]))
                    n += 2
            ok = worst < 1e-9 and ci_worst < 1e-9
            ok_all &= ok
            n_checked += n
            rows.append([layer, system, n, f"{worst:.2e}", f"{ci_worst:.2e}", "PASS" if ok else "FAIL"])
    return rows, ok_all


def per_doc_table(data: Data) -> dict:
    """Pre-compute per-document, per-view, per-label counts for every layer/system."""
    pre: dict = {}
    for layer in LAYERS:
        gold = [e.spans for e in data.test(layer)]
        for system in SYSTEMS:
            pred = data.pred[(layer, system)]
            for view, iou in VIEWS.items():
                pre[(layer, system, view)] = [
                    doc_counts(g, p, iou) for g, p in zip(gold, pred, strict=True)
                ]
            pre[(layer, system, "boundary")] = [
                doc_counts(g, p, 1.0, ignore_labels=True) for g, p in zip(gold, pred, strict=True)
            ]
    return pre


def vec_for(pre: dict, layer: str, system: str, view: str) -> list[tuple[int, int, int]]:
    if layer == "combined":
        a = vec_for(pre, "attitude", system, view)
        g = vec_for(pre, "graduation", system, view)
        return [(x[0] + y[0], x[1] + y[1], x[2] + y[2]) for x, y in zip(a, g, strict=True)]
    return [total_vec(c) for c in pre[(layer, system, view)]]


def main_tables(pre: dict, data: Data, n_boot: int, n_boot_paired: int) -> dict:
    out: dict = {}
    # --- main results incl. combined two-pass (pooled counts over both layers)
    rows = []
    for layer in (*LAYERS, "combined"):
        for system in SYSTEMS:
            for view in ("exact", "partial", "boundary"):
                if layer == "combined" and view == "boundary":
                    continue
                vecs = vec_for(pre, layer, system, view)
                tot = [sum(v[i] for v in vecs) for i in range(3)]
                s = prf(*tot)
                reps = bootstrap(vecs, f1_of, n_boot)
                lo, hi = percentile_ci(reps)
                rows.append(
                    [layer, system, view, s.precision, s.recall, s.f1, lo, hi, *tot]
                )
    out["main"] = rows
    # --- macro F1 over all five labels (combined) and per layer
    mrows = []
    for system in SYSTEMS:
        for view in ("exact", "partial"):
            f1s = {}
            for layer in LAYERS:
                gold = [e.spans for e in data.test(layer)]
                sc = evaluate_all(gold, data.pred[(layer, system)])[view]
                for lab in LAYER_LABELS[layer]:
                    f1s[lab] = sc.per_label[lab].f1 if lab in sc.per_label else 0.0
            mrows.append([system, view, sum(f1s.values()) / len(f1s), *[f1s[k] for k in sorted(f1s)]])
    out["macro5"] = mrows
    # --- per-label with bootstrap CI and support
    lrows = []
    for layer in LAYERS:
        gold = [e.spans for e in data.test(layer)]
        for system in SYSTEMS:
            for view in ("exact", "partial"):
                for lab in LAYER_LABELS[layer]:
                    dv = [tuple(c.get(lab, [0, 0, 0])) for c in pre[(layer, system, view)]]
                    tot = [sum(v[i] for v in dv) for i in range(3)]
                    s = prf(*tot)
                    reps = bootstrap(dv, f1_of, n_boot)
                    lo, hi = percentile_ci(reps)
                    npred = tot[0] + tot[1]
                    lrows.append(
                        [layer, system, view, lab, tot[0] + tot[2], npred, s.precision,
                         s.recall, s.f1, lo, hi, tot[0], tot[1], tot[2]]
                    )
        del gold
    out["per_label"] = lrows
    # --- paired bootstrap between systems
    pairs = [("t5-small", "bert-base"), ("t5-small", "llm-fewshot"), ("bert-base", "llm-fewshot")]
    prow = []
    for view in ("exact", "partial"):
        block = []
        for layer in (*LAYERS, "combined"):
            for a, b in pairs:
                va, vb = vec_for(pre, layer, a, view), vec_for(pre, layer, b, view)
                joint = [(*x, *y) for x, y in zip(va, vb, strict=True)]
                reps = bootstrap(joint, lambda v: f1_of(v[:3]) - f1_of(v[3:]), n_boot_paired)
                fa = f1_of([sum(x[i] for x in va) for i in range(3)])
                fb = f1_of([sum(x[i] for x in vb) for i in range(3)])
                lo, hi = percentile_ci(reps)
                block.append([layer, view, a, b, fa, fb, fa - fb, lo, hi, paired_pvalue(reps)])
        adj = holm([r[-1] for r in block])
        for r, p in zip(block, adj, strict=True):
            prow.append([*r, p])
    out["paired"] = prow
    return out


def error_tables(data: Data) -> dict:
    out: dict = {}
    rows, vol, conf = [], [], []
    for layer in LAYERS:
        test = data.test(layer)
        for system in SYSTEMS:
            pred = data.pred[(layer, system)]
            recs = classify_errors(test, pred, min_iou=0.5)
            c = Counter(r.kind.value for r in recs)
            kinds = [
                "correct",
                "boundary_error",
                "label_confusion_within_system",
                "label_confusion_across_systems",
                "missed",
                "spurious",
            ]
            rows.append([layer, system, *[c.get(k, 0) for k in kinds]])
            for r in recs:
                if r.kind.value == "label_confusion_within_system":
                    conf.append((layer, system, r.gold.label, r.pred.label))
            gold_c = Counter(s.label for e in test for s in e.spans)
            pred_c = Counter(s.label for doc in pred for s in doc)
            for lab in LAYER_LABELS[layer]:
                ratio = pred_c[lab] / gold_c[lab] if gold_c[lab] else float("nan")
                vol.append([layer, system, lab, gold_c[lab], pred_c[lab], ratio])
            vol.append(
                [layer, system, "ALL", sum(gold_c.values()), sum(pred_c.values()),
                 sum(pred_c.values()) / sum(gold_c.values())]
            )
    out["taxonomy"] = rows
    out["volume"] = vol
    cc = Counter(conf)
    out["confusions"] = [[*k, v] for k, v in sorted(cc.items())]
    return out


def length_tables(data: Data) -> dict:
    """Exact-match recall by gold span length (words) and span-length statistics."""
    bins = [("1", 1, 1), ("2-3", 2, 3), ("4-6", 4, 6), ("7+", 7, 10**6)]
    rec_rows, stat_rows = [], []
    for layer in LAYERS:
        test = data.test(layer)
        spans_all = [(d.text[s.start : s.end], s.label) for d in data.all_docs(layer) for s in d.spans]
        for lab in LAYER_LABELS[layer]:
            ws = [words(t) for t, label in spans_all if label == lab]
            stat_rows.append(
                [layer, lab, len(ws), median(ws), quantile(ws, 0.25), quantile(ws, 0.75),
                 sum(1 for w in ws if w == 1) / len(ws)]
            )
        for system in SYSTEMS:
            hit = Counter()
            tot = Counter()
            for ex, pred in zip(test, data.pred[(layer, system)], strict=True):
                pairs, _, _ = match_spans(ex.spans, pred, min_iou=1.0, match_label=True)
                hits = {gi for gi, _ in pairs}
                for gi, s in enumerate(ex.spans):
                    w = words(ex.text[s.start : s.end])
                    for name, lo, hi in bins:
                        if lo <= w <= hi:
                            tot[name] += 1
                            hit[name] += gi in hits
            for name, _, _ in bins:
                k, n = hit[name], tot[name]
                lo, hi = wilson(k, n) if n else (float("nan"),) * 2
                rec_rows.append([layer, system, name, n, k, k / n if n else float("nan"), lo, hi])
    return {"recall_by_length": rec_rows, "span_length": stat_rows}


def position_tables(data: Data) -> list[list]:
    """Exact recall by gold-span start offset (relevant to T5/BERT truncation)."""
    edges = [(0, 250), (250, 500), (500, 1000), (1000, 10**9)]
    rows = []
    for layer in LAYERS:
        test = data.test(layer)
        for system in SYSTEMS:
            for lo, hi in edges:
                n = k = 0
                for ex, pred in zip(test, data.pred[(layer, system)], strict=True):
                    pairs, _, _ = match_spans(ex.spans, pred, min_iou=1.0, match_label=True)
                    hits = {gi for gi, _ in pairs}
                    for gi, s in enumerate(ex.spans):
                        if lo <= s.start < hi:
                            n += 1
                            k += gi in hits
                name = f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
                rows.append([layer, system, name, n, k, k / n if n else float("nan")])
    return rows


def relation_tables(data: Data, n_perm: int = 10000) -> dict:
    """Gold Attitude <-> Graduation relations on all 1,043 documents (descriptive)."""
    att = {e.id: sorted(e.spans) for e in data.all_docs("attitude")}
    grad = {e.id: sorted(e.spans) for e in data.all_docs("graduation")}
    texts = {e.id: e.text for e in data.all_docs("attitude")}
    kinds: Counter = Counter()
    host: Counter = Counter()
    hosted_flags: list[tuple[str, str, int]] = []  # (doc, host label, hosts grad?)
    for did, gs in grad.items():
        hosted = set()
        for g in gs:
            ov = [a for a in att[did] if a.overlap(g) > 0]
            if not ov:
                kinds[(g.label, "no_overlap")] += 1
                continue
            if len(ov) > 1:
                kinds[(g.label, "multiple_hosts")] += 1
                continue
            a = ov[0]
            if (a.start, a.end) == (g.start, g.end):
                k = "identical"
            elif a.start <= g.start and g.end <= a.end:
                k = "strictly_inside"
            elif g.start <= a.start and a.end <= g.end:
                k = "contains_host"
            else:
                k = "partial_overlap"
            kinds[(g.label, k)] += 1
            host[(g.label, a.label)] += 1
            hosted.add(att[did].index(a))
        for i, a in enumerate(att[did]):
            hosted_flags.append((did, a.label, int(i in hosted)))
    rel_rows = [[lab, k, v] for (lab, k), v in sorted(kinds.items())]
    host_rows = [[g, a, v] for (g, a), v in sorted(host.items())]
    # graduation rate per attitude host label
    labs = LAYER_LABELS["attitude"]
    table = [[sum(1 for _, l, h in hosted_flags if l == lab and h == v) for v in (1, 0)] for lab in labs]
    rate_rows = []
    for lab, (h, n) in zip(labs, table, strict=True):
        lo, hi = wilson(h, h + n)
        rate_rows.append([lab, h + n, h, h / (h + n), lo, hi])
    obs = chi2_stat(table)
    rng = random.Random(SEED)
    # (a) unconditional permutation of host labels over all Attitude spans
    flat_labels = [l for _, l, _ in hosted_flags]
    flat_h = [h for _, _, h in hosted_flags]
    ge_a = 0
    for _ in range(n_perm):
        rng.shuffle(flat_labels)
        t = [[0, 0] for _ in labs]
        for l, h in zip(flat_labels, flat_h, strict=True):
            t[labs.index(l)][0 if h else 1] += 1
        ge_a += chi2_stat(t) >= obs - 1e-12
    # (b) permutation of labels within each document (controls for document composition)
    by_doc: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for d, l, h in hosted_flags:
        by_doc[d].append((l, h))
    ge_b = 0
    for _ in range(n_perm):
        t = [[0, 0] for _ in labs]
        for items in by_doc.values():
            ls = [l for l, _ in items]
            rng.shuffle(ls)
            for l, (_, h) in zip(ls, items, strict=True):
                t[labs.index(l)][0 if h else 1] += 1
        ge_b += chi2_stat(t) >= obs - 1e-12
    test_rows = [
        ["chi2 statistic (host label x hosts-Graduation)", obs],
        ["permutation p, labels shuffled over all spans", (ge_a + 1) / (n_perm + 1)],
        ["permutation p, labels shuffled within documents", (ge_b + 1) / (n_perm + 1)],
    ]
    # per-comment association
    ids = list(att)
    na = [len(att[i]) for i in ids]
    ng = [len(grad[i]) for i in ids]
    nc = [len(texts[i]) for i in ids]
    r1, p1 = spearman_perm_p(na, ng, n_perm)
    r2, p2 = spearman_perm_p(nc, ng, n_perm)
    r3, p3 = spearman_perm_p(nc, na, n_perm)
    rng2 = random.Random(SEED)
    boots = []
    for _ in range(1000):
        idx = [rng2.randrange(len(ids)) for _ in ids]
        boots.append(
            partial_spearman([na[i] for i in idx], [ng[i] for i in idx], [nc[i] for i in idx])
        )
    plo, phi = percentile_ci(boots)
    pr = partial_spearman(na, ng, nc)
    assoc = [
        ["n Attitude spans vs n Graduation spans (per comment)", len(ids), r1, p1],
        ["comment length (chars) vs n Graduation spans", len(ids), r2, p2],
        ["comment length (chars) vs n Attitude spans", len(ids), r3, p3],
        [f"partial: n Attitude vs n Graduation | length (bootstrap 95% CI {plo:.3f} to {phi:.3f})",
         len(ids), pr, ""],
    ]
    # per-comment share
    share = [
        ["comments", len(ids)],
        ["comments with >=1 Attitude span", sum(1 for x in na if x)],
        ["comments with >=1 Graduation span", sum(1 for x in ng if x)],
        ["comments with Graduation but no Attitude", sum(1 for a, g in zip(na, ng, strict=True) if g and not a)],
    ]
    return {
        "relations": rel_rows,
        "hosts": host_rows,
        "host_rates": rate_rows,
        "independence": test_rows,
        "association": assoc,
        "comment_counts": share,
    }


def overlaps_any(s: Span, spans: Sequence[Span]) -> bool:
    return any(s.overlap(x) > 0 for x in spans)


def consistency_tables(pre: dict, data: Data) -> dict:
    """Do predicted Graduation spans sit inside predicted Attitude spans? (exploratory)"""
    rows, filt = [], []
    gtest = data.test("graduation")
    atest = data.test("attitude")
    for system in SYSTEMS:
        pa, pg = data.pred[("attitude", system)], data.pred[("graduation", system)]
        orphan = total = correct = correct_orphan = 0
        kept_doc, kept_oracle = [], []
        for ga, gg, apred, gpred in zip(atest, gtest, pa, pg, strict=True):
            pairs, _, _ = match_spans(gg.spans, gpred, min_iou=1.0, match_label=True)
            tp_pred = {pi for _, pi in pairs}
            keep, keep_o = [], []
            for i, s in enumerate(gpred):
                total += 1
                orph = not overlaps_any(s, apred)
                orphan += orph
                correct += i in tp_pred
                correct_orphan += orph and i in tp_pred
                if not orph:
                    keep.append(s)
                if overlaps_any(s, ga.spans):
                    keep_o.append(s)
            kept_doc.append(keep)
            kept_oracle.append(keep_o)
        gold = [e.spans for e in gtest]
        base = evaluate_all(gold, pg)["exact"].micro
        filt_p = evaluate_all(gold, kept_doc)["exact"].micro
        orac = evaluate_all(gold, kept_oracle)["exact"].micro
        rows.append([system, total, orphan, orphan / total if total else float("nan"), correct, correct_orphan])
        filt.append(
            [system, base.f1, base.precision, base.recall, filt_p.f1, filt_p.precision,
             filt_p.recall, orac.f1, orac.precision, orac.recall]
        )
    # gold orphan rate sanity check (should be 0 by the nesting structure)
    gold_orphans = sum(
        1
        for ga, gg in zip(atest, gtest, strict=True)
        for s in gg.spans
        if not overlaps_any(s, ga.spans)
    )
    # per-document difficulty correlation (docs with gold in both layers), exact recall
    drows = []
    for system in SYSTEMS:
        xs, ys = [], []
        for ga, gg, apred, gpred in zip(atest, gtest, data.pred[("attitude", system)],
                                        data.pred[("graduation", system)], strict=True):
            if ga.spans and gg.spans:
                xs.append(total_vec(doc_counts(ga.spans, apred, 1.0))[0] / len(ga.spans))
                ys.append(total_vec(doc_counts(gg.spans, gpred, 1.0))[0] / len(gg.spans))
        rho, p = spearman_perm_p(xs, ys, 10000)
        drows.append([system, len(xs), rho, p])
    return {
        "orphans": rows,
        "filter": filt,
        "doc_difficulty": drows,
        "gold_orphans": gold_orphans,
    }


def empty_doc_rates(data: Data) -> list[list]:
    rows = []
    for layer in LAYERS:
        test = data.test(layer)
        empty = [i for i, e in enumerate(test) if not e.spans]
        for system in SYSTEMS:
            pred = data.pred[(layer, system)]
            fired = sum(1 for i in empty if pred[i])
            rows.append([layer, system, len(test), len(empty), fired,
                         fired / len(empty) if empty else float("nan")])
    return rows


def complementarity(data: Data) -> dict:
    rows, vote_rows = [], []
    for layer in LAYERS:
        test = data.test(layer)
        found: list[list[int]] = []  # per gold span: systems that find it exactly
        vote_tp = vote_n = 0
        for di, ex in enumerate(test):
            per_sys_sets = []
            for system in SYSTEMS:
                pred = data.pred[(layer, system)][di]
                pairs, _, _ = match_spans(ex.spans, pred, min_iou=1.0, match_label=True)
                per_sys_sets.append({gi for gi, _ in pairs})
            for gi in range(len(ex.spans)):
                found.append([k for k, s in enumerate(per_sys_sets) if gi in s])
            # >=2-of-3 vote on exact (start, end, label) triples
            cnt = Counter(
                (s.start, s.end, s.label)
                for system in SYSTEMS
                for s in data.pred[(layer, system)][di]
            )
            voted = {t for t, c in cnt.items() if c >= 2}
            gold_t = {(s.start, s.end, s.label) for s in ex.spans}
            vote_tp += len(voted & gold_t)
            vote_n += len(voted)
        n = len(found)
        c = Counter(len(f) for f in found)
        rows.append([layer, n, c[0], c[1], c[2], c[3], (n - c[0]) / n])
        tot_gold = n
        p = vote_tp / vote_n if vote_n else 0.0
        r = vote_tp / tot_gold
        f = 2 * p * r / (p + r) if p + r else 0.0
        vote_rows.append([layer, vote_n, vote_tp, p, r, f])
    return {"coverage": rows, "vote": vote_rows}


# ---- lexicon baseline (exploratory) ---------------------------------------------------------

MAX_LEX_WORDS = 5


def norm(s: str) -> str:
    return " ".join(s.lower().split())


def build_lexicon(train: Sequence[Example]) -> tuple[dict, dict]:
    """string -> label counter; string -> number of occurrences as a whole-word string."""
    by_label: dict[str, Counter] = defaultdict(Counter)
    for e in train:
        for s in e.spans:
            t = norm(e.text[s.start : s.end])
            if t and words(t) <= MAX_LEX_WORDS:
                by_label[t][s.label] += 1
    big = "\n\x00\n".join(norm(e.text) for e in train)
    occ = {}
    for t in by_label:
        occ[t] = len(re.findall(r"(?<!\w)" + re.escape(t) + r"(?!\w)", big))
    return by_label, occ


class Finder:
    """Find whole-word, case-insensitive occurrences of lexicon strings in a document set."""

    def __init__(self, docs: Sequence[Example], strings: Sequence[str]) -> None:
        self.docs = docs
        self.hits: list[list[tuple[int, int, str]]] = [[] for _ in docs]
        # Offsets must refer to the *original* text, so search a lowercased, length-preserving copy
        self.lower = [e.text.lower() for e in docs]
        big = "\n\x00\n".join(self.lower)
        starts, pos = [], 0
        for t in self.lower:
            starts.append(pos)
            pos += len(t) + 3
        for st in strings:
            pat = r"(?<!\w)" + r"\s+".join(re.escape(w) for w in st.split()) + r"(?!\w)"
            for m in re.finditer(pat, big):
                di = bisect.bisect_right(starts, m.start()) - 1
                off = starts[di]
                if m.end() - off <= len(self.lower[di]):
                    self.hits[di].append((m.start() - off, m.end() - off, st))


def lexicon_predict(
    finder: Finder, lex: dict, occ: dict, min_prec: float, min_count: int
) -> list[list[Span]]:
    out = []
    for hits in finder.hits:
        cands = []
        for a, b, st in hits:
            n_as = sum(lex[st].values())
            prec = n_as / max(occ[st], n_as)
            if n_as >= min_count and prec >= min_prec:
                label = sorted(lex[st].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                cands.append((-prec, -(b - a), a, b, label))
        cands.sort()
        chosen: list[Span] = []
        for _, _, a, b, label in cands:
            if not any(a < s.end and s.start < b for s in chosen):
                chosen.append(Span(a, b, label))
        out.append(sorted(chosen))
    return out


def lexicon_baseline(data: Data, n_boot: int) -> dict:
    rows, grid_rows = [], []
    preds_out = {}
    for layer in LAYERS:
        train = data.splits[layer]["train"]
        val, test = data.splits[layer]["validation"], data.test(layer)
        lex, occ = build_lexicon(train)
        strings = list(lex)
        fv, ft = Finder(val, strings), Finder(test, strings)
        vgold = [e.spans for e in val]
        best = None
        for mp in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            for mc in (1, 2, 3, 5):
                pv = lexicon_predict(fv, lex, occ, mp, mc)
                f1 = evaluate_all(vgold, pv)["exact"].micro.f1
                grid_rows.append([layer, mp, mc, f1])
                key = (f1, mp, mc)
                if best is None or key > best[0]:
                    best = (key, mp, mc)
        _, mp, mc = best
        pt = lexicon_predict(ft, lex, occ, mp, mc)
        preds_out[layer] = pt
        tgold = [e.spans for e in test]
        res = evaluate_all(tgold, pt)
        for view in ("exact", "partial"):
            vecs = [total_vec(doc_counts(g, p, VIEWS[view])) for g, p in zip(tgold, pt, strict=True)]
            lo, hi = percentile_ci(bootstrap(vecs, f1_of, n_boot))
            s = res[view].micro
            rows.append([layer, view, mp, mc, len(lex), s.precision, s.recall, s.f1, lo, hi,
                         s.tp, s.fp, s.fn])
            for lab in LAYER_LABELS[layer]:
                p = res[view].per_label.get(lab)
                rows.append([layer, f"{view}:{lab}", mp, mc, len(lex),
                             p.precision if p else 0.0, p.recall if p else 0.0,
                             p.f1 if p else 0.0, "", "", p.tp if p else 0, p.fp if p else 0,
                             p.fn if p else 0])
    return {"rows": rows, "grid": grid_rows, "preds": preds_out}


def lexicon_paired(data: Data, lex_preds: dict, n_boot: int) -> list[list]:
    """Paired bootstrap of lexicon baseline minus each neural system (exact micro-F1)."""
    rows = []
    for layer in LAYERS:
        gold = [e.spans for e in data.test(layer)]
        va = [total_vec(doc_counts(g, p, 1.0)) for g, p in zip(gold, lex_preds[layer], strict=True)]
        for system in SYSTEMS:
            vb = [total_vec(doc_counts(g, p, 1.0))
                  for g, p in zip(gold, data.pred[(layer, system)], strict=True)]
            joint = [(*x, *y) for x, y in zip(va, vb, strict=True)]
            reps = bootstrap(joint, lambda v: f1_of(v[:3]) - f1_of(v[3:]), n_boot)
            fa = f1_of([sum(x[i] for x in va) for i in range(3)])
            fb = f1_of([sum(x[i] for x in vb) for i in range(3)])
            lo, hi = percentile_ci(reps)
            rows.append([layer, system, fa, fb, fa - fb, lo, hi, paired_pvalue(reps)])
    return rows


def lexical_tables(data: Data) -> dict:
    """Most frequent Graduation strings (train) and test-set string coverage (descriptive)."""
    train = data.splits["graduation"]["train"]
    cnt: dict[str, Counter] = defaultdict(Counter)
    for e in train:
        for s in e.spans:
            cnt[norm(e.text[s.start : s.end])][s.label] += 1
    top = sorted(cnt.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))[:25]
    top_rows = [[t, sum(c.values()), c.get("force", 0), c.get("focus", 0)] for t, c in top]
    seen = tot = 0
    for e in data.test("graduation"):
        for s in e.spans:
            tot += 1
            seen += norm(e.text[s.start : s.end]) in cnt
    return {"top": top_rows, "coverage": [["test Graduation spans", tot],
                                          ["string seen in train as Graduation", seen]]}


def training_tables(results_root: Path) -> list[list]:
    rows = []
    for layer in LAYERS:
        for system in ("t5-small", "bert-base"):
            p = results_root / layer / "systems" / system / "train" / "trainer_state.json"
            st = json.loads(p.read_text(encoding="utf-8"))
            ev = [(h["epoch"], h["eval_loss"]) for h in st["log_history"] if "eval_loss" in h]
            tr = [(h["epoch"], h["loss"]) for h in st["log_history"] if "loss" in h]
            best = min(ev, key=lambda t: t[1])
            rows.append([layer, system, len(ev), best[0], best[1], ev[-1][0], ev[-1][1],
                         tr[-1][1], st["global_step"], st["best_global_step"]])
    return rows


def curve_rows(results_root: Path) -> list[list]:
    rows = []
    for layer in LAYERS:
        for system in ("t5-small", "bert-base"):
            p = results_root / layer / "systems" / system / "train" / "trainer_state.json"
            st = json.loads(p.read_text(encoding="utf-8"))
            for h in st["log_history"]:
                if "eval_loss" in h:
                    rows.append([layer, system, "eval", h["epoch"], h["eval_loss"]])
                elif "loss" in h:
                    rows.append([layer, system, "train", h["epoch"], h["loss"]])
    return rows


def dataset_tables(data: Data) -> dict:
    rows = []
    for layer in LAYERS:
        for sp, docs in data.splits[layer].items():
            c = Counter(s.label for e in docs for s in e.spans)
            n_with = sum(1 for e in docs if e.spans)
            chars = [len(e.text) for e in docs]
            rows.append([layer, sp, len(docs), n_with, sum(c.values()),
                         *[c.get(lab, 0) for lab in ("affect", "appreciation", "judgement",
                                                      "focus", "force")],
                         median(chars), max(chars), sum(1 for c in chars if c > 1000)])
    return {"splits": rows}


# ------------------------------------------------------------------------------------- figures


def make_figures(out: Path, tables: dict, curves: list[list]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"t5-small": "#0072B2", "bert-base": "#E69F00", "llm-fewshot": "#009E73"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 100, "savefig.dpi": 200})
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    made = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figs / name, metadata={"Software": None})
        plt.close(fig)
        made.append(name)

    # 1. main results
    main = {(r[0], r[1], r[2]): r for r in tables["main"]}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, view in zip(axes, ("exact", "partial"), strict=True):
        for si, system in enumerate(SYSTEMS):
            for li, layer in enumerate((*LAYERS, "combined")):
                r = main[(layer, system, view)]
                x = li + (si - 1) * 0.26
                ax.bar(x, r[5], 0.24, color=colors[system], label=SYSTEM_NAMES[system] if li == 0 else None)
                ax.errorbar(x, r[5], yerr=[[r[5] - r[6]], [r[7] - r[5]]], color="black", lw=0.8, capsize=2)
        ax.set_xticks(range(3), ["Attitude", "Graduation", "Combined\n(two-pass)"])
        ax.set_title(f"{view.capitalize()} micro-F1 (test, n=105; 95% bootstrap CI)")
    axes[0].set_ylabel("micro-F1")
    axes[0].legend(frameon=False)
    save(fig, "fig1_main_results.png")

    # 2. per-label heatmap (exact F1)
    labs = ["affect", "appreciation", "judgement", "focus", "force"]
    pl = {(r[1], r[2], r[3]): r for r in tables["per_label"] if r[2] == "exact"}
    pl = {(r[1], r[3]): r for r in tables["per_label"] if r[2] == "exact"}
    import numpy as np

    mat = np.zeros((3, 5))
    ann = [[""] * 5 for _ in range(3)]
    for i, system in enumerate(SYSTEMS):
        for j, lab in enumerate(labs):
            r = pl[(system, lab)] if (system, lab) in pl else None
            if r:
                mat[i, j] = r[8]
                ann[i][j] = f"{r[8]:.2f}\n(n={r[4]})"
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=0.5)
    ax.set_xticks(range(5), labs)
    ax.set_yticks(range(3), [SYSTEM_NAMES[s] for s in SYSTEMS])
    for i in range(3):
        for j in range(5):
            ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=8,
                    color="white" if mat[i, j] > 0.3 else "black")
    ax.set_title("Per-label exact F1 (n = gold test spans)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    save(fig, "fig2_per_label_f1.png")

    # 3. error taxonomy
    kinds = ["correct", "boundary_error", "label_confusion_within_system",
             "label_confusion_across_systems", "missed", "spurious"]
    kc = ["#009E73", "#F0E442", "#E69F00", "#CC79A7", "#999999", "#D55E00"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ylabels = []
    for r in tables["taxonomy"]:
        ylabels.append(f"{r[0][:3].title()} / {SYSTEM_NAMES[r[1]]}")
    ypos = list(range(len(ylabels)))[::-1]
    for r, y in zip(tables["taxonomy"], ypos, strict=True):
        tot = sum(r[2:])
        left = 0
        for k, (kind, col) in enumerate(zip(kinds, kc, strict=True)):
            v = r[2 + k] / tot
            ax.barh(y, v, left=left, color=col, label=kind if y == ypos[0] else None)
            left += v
    ax.set_yticks(ypos, ylabels)
    ax.set_xlabel("share of gold + predicted items (IoU>=0.5 matching)")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.set_title("Error taxonomy (test)")
    save(fig, "fig3_error_taxonomy.png")

    # 4. training curves
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
    for ax, (layer, system) in zip(axes, [(l, s) for l in LAYERS for s in ("t5-small", "bert-base")],
                                    strict=True):
        ev = [(r[3], r[4]) for r in curves if r[0] == layer and r[1] == system and r[2] == "eval"]
        tr = [(r[3], r[4]) for r in curves if r[0] == layer and r[1] == system and r[2] == "train"]
        ax.plot(*zip(*tr, strict=True), color="#999999", lw=1, label="train (every 25 steps)")
        ax.plot(*zip(*ev, strict=True), color=colors[system], marker="o", ms=3, label="validation")
        ax.set_yscale("log")
        ax.set_title(f"{layer.title()} / {SYSTEM_NAMES[system]}", fontsize=8)
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, "fig4_training_curves.png")

    # 5. recall by span length
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    names = ["1", "2-3", "4-6", "7+"]
    for ax, layer in zip(axes, LAYERS, strict=True):
        for si, system in enumerate(SYSTEMS):
            rr = {r[2]: r for r in tables["recall_by_length"] if r[0] == layer and r[1] == system}
            xs = [i + (si - 1) * 0.26 for i in range(4)]
            ys = [rr[n][5] if rr[n][3] else 0 for n in names]
            ax.bar(xs, ys, 0.24, color=colors[system], label=SYSTEM_NAMES[system])
        n_ref = {r[2]: r[3] for r in tables["recall_by_length"] if r[0] == layer and r[1] == "t5-small"}
        ax.set_xticks(range(4), [f"{n}\n(n={n_ref[n]})" for n in names])
        ax.set_xlabel("gold span length (words)")
        ax.set_title(layer.title())
    axes[0].set_ylabel("exact recall")
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, "fig5_recall_by_length.png")

    # 6. host heatmap
    hosts = ["affect", "appreciation", "judgement"]
    hm = np.zeros((2, 3))
    hr = {(r[0], r[1]): r[2] for r in tables["hosts"]}
    for i, g in enumerate(("force", "focus")):
        for j, a in enumerate(hosts):
            hm[i, j] = hr.get((g, a), 0)
    fig, ax = plt.subplots(figsize=(5, 2.4))
    im = ax.imshow(hm, cmap="Purples")
    ax.set_xticks(range(3), hosts)
    ax.set_yticks(range(2), ["force", "focus"])
    for i in range(2):
        for j in range(3):
            ax.text(j, i, int(hm[i, j]), ha="center", va="center",
                    color="white" if hm[i, j] > hm.max() * 0.6 else "black")
    ax.set_xlabel("host Attitude label")
    ax.set_title("Gold Graduation spans by host Attitude span (n=718)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    save(fig, "fig6_graduation_hosts.png")

    # 7. predicted / gold volume
    vol = [r for r in tables["volume"] if r[2] != "ALL"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for si, system in enumerate(SYSTEMS):
        vs = [r for r in vol if r[1] == system]
        xs = [i + (si - 1) * 0.26 for i in range(len(vs))]
        ax.bar(xs, [r[5] for r in vs], 0.24, color=colors[system], label=SYSTEM_NAMES[system])
    ax.axhline(1, color="black", lw=0.8, ls="--")
    labs_x = [r[2] for r in vol if r[1] == "t5-small"]
    ax.set_xticks(range(len(labs_x)), labs_x)
    ax.set_ylabel("predicted spans / gold spans")
    ax.set_title("Output volume relative to gold (1.0 = same count; test)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig7_prediction_volume.png")

    # 8. complementarity
    cov = tables["coverage"]
    fig, ax = plt.subplots(figsize=(5.6, 3))
    for i, r in enumerate(cov):
        n = r[1]
        left = 0
        for k, col in zip(range(2, 6), ["#D9D9D9", "#9ecae1", "#4292c6", "#08519c"], strict=True):
            ax.barh(i, r[k] / n, left=left, color=col,
                    label=f"found by {k - 2} system(s)" if i == 0 else None)
            left += r[k] / n
    ax.set_yticks(range(len(cov)), [f"{r[0].title()} (n={r[1]})" for r in cov])
    ax.set_xlabel("share of gold test spans (exact match)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    save(fig, "fig8_complementarity.png")
    return made


# ----------------------------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=Path("data/processed"))
    ap.add_argument("--results-root", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=None, help="default: <results-root>/analysis")
    ap.add_argument("--n-boot", type=int, default=1000, help="resamples for single-system CIs")
    ap.add_argument("--n-boot-paired", type=int, default=10000, help="resamples for paired tests")
    ap.add_argument("--n-perm", type=int, default=10000, help="permutations for association tests")
    ap.add_argument("--skip-figures", action="store_true")
    ap.add_argument("--verify-only", action="store_true", help="only re-compute stored metrics")
    args = ap.parse_args(argv)
    out = args.out or args.results_root / "analysis"
    tdir = out / "tables"

    data = Data(args.data_root, args.results_root)
    integrity = check_integrity(data)
    verify, verify_ok = verify_stored(data, args.n_boot)
    write_csv(tdir / "01_integrity_checks.csv", ["check", "result", "detail"], integrity)
    write_csv(tdir / "02_stored_metrics_reproduction.csv",
              ["layer", "system", "n_numbers_compared", "max_abs_diff_scores", "max_abs_diff_ci", "result"],
              verify)
    all_ok = verify_ok and all(r[1] == "PASS" for r in integrity)
    print(f"integrity + reproduction: {'ALL PASS' if all_ok else 'FAILURES - see tables'}")
    if args.verify_only or not all_ok:
        return 0 if all_ok else 1

    pre = per_doc_table(data)
    t: dict = {}
    t.update(main_tables(pre, data, args.n_boot, args.n_boot_paired))
    t.update(error_tables(data))
    t.update(length_tables(data))
    t["position"] = position_tables(data)
    t.update(relation_tables(data, args.n_perm))
    cons = consistency_tables(pre, data)
    t["empty"] = empty_doc_rates(data)
    comp = complementarity(data)
    lex = lexicon_baseline(data, args.n_boot)
    lexi = lexical_tables(data)
    lex_pair = lexicon_paired(data, lex["preds"], args.n_boot_paired)
    train_rows = training_tables(args.results_root)
    curves = curve_rows(args.results_root)
    ds = dataset_tables(data)

    S = "system"
    write_csv(tdir / "03_main_results.csv",
              ["layer", S, "view", "precision", "recall", "f1", "f1_ci95_low", "f1_ci95_high", "tp", "fp", "fn"],
              t["main"])
    write_csv(tdir / "04_macro_f1_five_labels.csv",
              [S, "view", "macro_f1_5_labels", "affect", "appreciation", "focus", "force", "judgement"],
              t["macro5"])
    write_csv(tdir / "05_per_label_results.csv",
              ["layer", S, "view", "label", "n_gold", "n_pred", "precision", "recall", "f1",
               "f1_ci95_low", "f1_ci95_high", "tp", "fp", "fn"], t["per_label"])
    write_csv(tdir / "06_paired_system_comparisons.csv",
              ["layer", "view", "system_a", "system_b", "f1_a", "f1_b", "diff_a_minus_b",
               "diff_ci95_low", "diff_ci95_high", "p_raw", "p_holm"], t["paired"])
    write_csv(tdir / "07_error_taxonomy.csv",
              ["layer", S, "correct", "boundary_error", "label_confusion_within_system",
               "label_confusion_across_systems", "missed", "spurious"], t["taxonomy"])
    write_csv(tdir / "08_prediction_volume.csv",
              ["layer", S, "label", "n_gold", "n_pred", "pred_over_gold"], t["volume"])
    write_csv(tdir / "09_label_confusions_within_system.csv",
              ["layer", S, "gold_label", "pred_label", "count"], t["confusions"])
    write_csv(tdir / "10_recall_by_span_length.csv",
              ["layer", S, "length_words", "n_gold", "n_found", "recall", "wilson95_low", "wilson95_high"],
              t["recall_by_length"])
    write_csv(tdir / "11_span_length_statistics.csv",
              ["layer", "label", "n_spans", "median_words", "q1_words", "q3_words", "share_single_word"],
              t["span_length"])
    write_csv(tdir / "12_recall_by_start_offset.csv",
              ["layer", S, "start_offset_chars", "n_gold", "n_found", "recall"], t["position"])
    write_csv(tdir / "13_graduation_attitude_relations.csv",
              ["graduation_label", "relation_to_attitude_span", "count"], t["relations"])
    write_csv(tdir / "14_graduation_host_labels.csv",
              ["graduation_label", "host_attitude_label", "count"], t["hosts"])
    write_csv(tdir / "15_graduation_rate_by_host_label.csv",
              ["attitude_label", "n_spans", "n_hosting_graduation", "rate", "wilson95_low", "wilson95_high"],
              t["host_rates"])
    write_csv(tdir / "16_cross_layer_independence_tests.csv", ["quantity", "value"], t["independence"])
    write_csv(tdir / "17_per_comment_associations.csv",
              ["pair", "n_comments", "spearman_rho", "permutation_p"], t["association"])
    write_csv(tdir / "18_comment_level_counts.csv", ["quantity", "value"], t["comment_counts"])
    write_csv(tdir / "19_prediction_consistency_orphans.csv",
              [S, "n_pred_graduation", "n_orphan", "orphan_rate", "n_exact_correct", "n_exact_correct_orphan"],
              cons["orphans"])
    write_csv(tdir / "20_consistency_filter_effect.csv",
              [S, "f1_base", "p_base", "r_base", "f1_filter_pred_attitude", "p_filter_pred_attitude",
               "r_filter_pred_attitude", "f1_filter_gold_attitude_oracle", "p_oracle", "r_oracle"],
              cons["filter"])
    write_csv(tdir / "21_document_difficulty_correlation.csv",
              [S, "n_docs_with_gold_in_both_layers", "spearman_rho_exact_recall", "permutation_p"],
              cons["doc_difficulty"])
    write_csv(tdir / "22_empty_document_firing.csv",
              ["layer", S, "n_test_docs", "n_docs_without_gold", "n_of_those_with_predictions", "rate"],
              t["empty"])
    write_csv(tdir / "23_system_complementarity.csv",
              ["layer", "n_gold_spans", "found_by_0", "found_by_1", "found_by_2", "found_by_3", "union_coverage"],
              comp["coverage"])
    write_csv(tdir / "24_majority_vote_ensemble_exploratory.csv",
              ["layer", "n_voted", "n_correct", "precision", "recall", "f1"], comp["vote"])
    write_csv(tdir / "25_lexicon_baseline_exploratory.csv",
              ["layer", "view", "min_precision", "min_count", "n_lexicon_strings", "precision", "recall",
               "f1", "f1_ci95_low", "f1_ci95_high", "tp", "fp", "fn"], lex["rows"])
    write_csv(tdir / "26_lexicon_validation_grid.csv",
              ["layer", "min_precision", "min_count", "validation_exact_f1"], lex["grid"])
    write_csv(tdir / "32_lexicon_vs_neural_paired_exploratory.csv",
              ["layer", S, "f1_lexicon", "f1_system", "diff_lexicon_minus_system",
               "diff_ci95_low", "diff_ci95_high", "p_raw_uncorrected"], lex_pair)
    write_csv(tdir / "27_graduation_top_strings_train.csv",
              ["string", "n_train_spans", "n_force", "n_focus"], lexi["top"])
    write_csv(tdir / "28_graduation_test_string_coverage.csv", ["quantity", "value"], lexi["coverage"])
    write_csv(tdir / "29_training_summary.csv",
              ["layer", S, "n_eval_points", "best_epoch", "best_eval_loss", "last_epoch",
               "last_eval_loss", "last_logged_train_loss", "global_step", "best_global_step"], train_rows)
    write_csv(tdir / "30_training_curves.csv", ["layer", S, "split", "epoch", "loss"], curves)
    write_csv(tdir / "31_dataset_splits.csv",
              ["layer", "split", "n_docs", "n_docs_with_spans", "n_spans", "affect", "appreciation",
               "judgement", "focus", "force", "median_chars", "max_chars", "n_docs_over_1000_chars"], ds["splits"])

    figs = [] if args.skip_figures else make_figures(
        out, {**t, "coverage": comp["coverage"]}, curves
    )
    summary = {
        "seed": SEED,
        "n_boot": args.n_boot,
        "n_boot_paired": args.n_boot_paired,
        "n_perm": args.n_perm,
        "stored_metrics_reproduced": verify_ok,
        "gold_graduation_spans_without_attitude_host_test": cons["gold_orphans"],
        "figures": figs,
        "exploratory_tables": [
            "19-28 (consistency, complementarity, vote ensemble, lexicon baseline, lexical)",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote tables to {tdir} and {len(figs)} figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
