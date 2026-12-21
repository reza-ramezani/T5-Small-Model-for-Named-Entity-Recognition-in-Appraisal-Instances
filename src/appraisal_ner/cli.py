"""Command-line interface: ``appraisal-ner <command>``.

Commands
--------
validate   check an annotation file for malformed or overlapping spans
split      deterministic train/validation/test split of one JSONL file
train      fine-tune the configured model (t5 or bert)
predict    write predictions for a data split (t5, bert or llm)
evaluate   exact / partial / boundary-only scores, bootstrap CI and confusion matrix
analyze    Appraisal-aware error taxonomy with example sentences
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .analysis import classify_errors, render_markdown, summarize
from .config import Config, ConfigError, load_config
from .data import (
    DataError,
    Example,
    infer_labels,
    read_jsonl,
    split_examples,
    validate_examples,
    write_jsonl,
)
from .metrics import bootstrap_micro_f1, evaluate_all, label_confusion
from .reporting import confusion_csv, scores_markdown
from .utils import get_logger

log = get_logger("appraisal_ner.cli")

_BACKENDS = {
    "t5": "appraisal_ner.models.t5",
    "bert": "appraisal_ner.models.bert",
    "llm": "appraisal_ner.models.llm",
}


def _backend(cfg: Config):
    try:
        return importlib.import_module(_BACKENDS[cfg.approach])
    except ImportError as exc:  # pragma: no cover - depends on optional extras
        raise SystemExit(
            f"Could not import the {cfg.approach!r} back-end ({exc}). "
            "Install the ML extras with: pip install -e '.[train]'"
        ) from exc


def _cmd_validate(args: argparse.Namespace) -> int:
    examples = read_jsonl(args.data)
    issues = validate_examples(examples, args.labels)
    labels = infer_labels(examples)
    n_spans = sum(len(ex.spans) for ex in examples)
    print(f"{len(examples)} documents, {n_spans} spans, labels: {', '.join(labels) or '-'}")
    for issue in issues:
        print(f"  ! {issue}")
    print("OK" if not issues else f"{len(issues)} problem(s) found")
    return 1 if issues else 0


def _cmd_split(args: argparse.Namespace) -> int:
    examples = read_jsonl(args.input)
    train, val, test = split_examples(examples, tuple(args.ratios), args.seed)
    out = Path(args.out_dir)
    for name, part in (("train", train), ("validation", val), ("test", test)):
        write_jsonl(out / f"{name}.jsonl", part)
        print(f"{name}: {len(part)} documents -> {out / f'{name}.jsonl'}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if cfg.approach == "llm":
        print("The 'llm' approach is prompting only; there is nothing to train.")
        return 0
    _backend(cfg).train(cfg)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    source = getattr(cfg.data, args.split)
    examples = read_jsonl(source)
    spans = _backend(cfg).predict(cfg, examples)
    target = Path(args.output or Path(cfg.output_dir) / f"predictions_{args.split}.jsonl")
    write_jsonl(target, (Example(ex.id, ex.text, s) for ex, s in zip(examples, spans, strict=True)))
    print(f"wrote {len(examples)} predictions to {target}")
    return 0


def _load_pair(gold_path: str, pred_path: str) -> tuple[list[Example], list[list]]:
    gold = read_jsonl(gold_path)
    pred_by_id = {ex.id: ex for ex in read_jsonl(pred_path)}
    missing = [ex.id for ex in gold if ex.id not in pred_by_id]
    if missing:
        raise DataError(f"{len(missing)} gold ids have no prediction, e.g. {missing[:3]}")
    return gold, [pred_by_id[ex.id].spans for ex in gold]


def _cmd_evaluate(args: argparse.Namespace) -> int:
    gold, pred_docs = _load_pair(args.gold, args.pred)
    gold_docs = [ex.spans for ex in gold]
    scores = evaluate_all(gold_docs, pred_docs, partial_iou=args.partial_iou)
    ci = bootstrap_micro_f1(gold_docs, pred_docs, n_resamples=args.bootstrap, seed=args.seed)
    ci_partial = bootstrap_micro_f1(
        gold_docs, pred_docs, min_iou=args.partial_iou, n_resamples=args.bootstrap, seed=args.seed
    )
    labels = infer_labels(gold)
    conf = label_confusion(gold_docs, pred_docs, min_iou=args.partial_iou)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_documents": len(gold),
        "partial_iou": args.partial_iou,
        "scores": {k: asdict(v) for k, v in scores.items()},
        "micro_f1_ci95": {"exact": ci, "partial": ci_partial},
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "confusion.csv").write_text(confusion_csv(conf, labels), encoding="utf-8")
    report = [
        scores_markdown("Exact match (boundaries + label)", scores["exact"]),
        scores_markdown(
            f"Partial match (IoU >= {args.partial_iou}, label must match)", scores["partial"]
        ),
        scores_markdown("Boundary-only (labels ignored)", scores["boundary_only"]),
        f"Micro-F1 95% bootstrap CI: exact [{ci[0]:.3f}, {ci[1]:.3f}], "
        f"partial [{ci_partial[0]:.3f}, {ci_partial[1]:.3f}]\n",
    ]
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"artifacts written to {out}/ (metrics.json, report.md, confusion.csv)")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    gold, pred_docs = _load_pair(args.gold, args.pred)
    records = classify_errors(gold, pred_docs, min_iou=args.partial_iou)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "error_analysis.md").write_text(
        render_markdown(records, gold, per_type=args.examples), encoding="utf-8"
    )
    for kind, count in sorted(summarize(records).items()):
        print(f"{kind:34s}{count}")
    print(f"report written to {out / 'error_analysis.md'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="appraisal-ner", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="check an annotation file")
    p.add_argument("--data", required=True)
    p.add_argument("--labels", nargs="*", default=None, help="restrict to these labels")
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("split", help="train/validation/test split")
    p.add_argument("--input", required=True)
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    p.add_argument("--seed", type=int, default=13)
    p.set_defaults(func=_cmd_split)

    p = sub.add_parser("train", help="fine-tune a model")
    p.add_argument("--config", required=True)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("predict", help="predict spans for a split")
    p.add_argument("--config", required=True)
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--output", default=None)
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser("evaluate", help="compute span-level metrics")
    p.add_argument("--gold", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--out-dir", default="outputs/eval")
    p.add_argument("--partial-iou", type=float, default=0.5)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=13)
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("analyze", help="Appraisal-aware error analysis")
    p.add_argument("--gold", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--out-dir", default="outputs/eval")
    p.add_argument("--partial-iou", type=float, default=0.5)
    p.add_argument("--examples", type=int, default=5, help="examples shown per error type")
    p.set_defaults(func=_cmd_analyze)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (DataError, ConfigError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
