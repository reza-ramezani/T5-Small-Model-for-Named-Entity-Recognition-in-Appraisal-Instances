#!/usr/bin/env python
"""Tooling for the Hugging Face release of the four fine-tuned appraisal-ner models.

The models (T5-small and BERT-base, one per Appraisal layer) were re-trained with the repository's
published configs in a dedicated Colab notebook that packages each model as a self-describing Hub
folder and writes a small *metadata* archive per layer (everything except the weights). This script
is the repository side of that release:

``ingest``   unpack the metadata archives into ``results/hf_release/`` (zip-slip safe, layout checked,
             every file verified against the folder's own ``MANIFEST.json``)
``verify``   re-hash a release folder (and, optionally, a directory holding the weights)
``analyze``  replication, run-to-run agreement, training dynamics, error taxonomy, alignment and
             truncation counts, and the resource profile of the four models (tables + figures)
``cards``    generate the Hub model cards, the dataset-card for the split ids, a manifest revision
             and the per-model figures, from the stored data only (no number is typed by hand)

Everything is deterministic (fixed bootstrap seed, sorted iteration, no timestamps in outputs).
Resource figures are *measurements of one run on one shared Colab T4*; their definitions are in
``docs/huggingface.md`` and in every card.

    python scripts/hf_release.py ingest --zip attitude_metadata.zip --zip graduation_metadata.zip
    python scripts/hf_release.py analyze --data-root data/processed
    python scripts/hf_release.py cards
    python scripts/hf_release.py verify --weights-dir /path/with/<repo>/model.safetensors
    python scripts/hf_release.py check-hub        # live Hub repositories vs their MANIFEST.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import shutil
import statistics
import struct
import sys
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYERS = ("attitude", "graduation")
SYSTEMS = ("t5-small", "bert-base")
SYSTEM_NAMES = {"t5-small": "T5-small", "bert-base": "BERT-base", "llm-fewshot": "LLM few-shot"}
LABELS = {"attitude": ("affect", "appreciation", "judgement"), "graduation": ("focus", "force")}
GITHUB = "https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances"
HUB_USER = "reza-ramezani"
SPLITS_REPO = "socc-appraisal-splits"
SEED = 13
# Mirrored from the Hub folders into the GitHub repository. Weights and the (large, third-party)
# tokenizer files stay on the Hub; their hashes remain in MANIFEST.json.
SKIP_ON_MIRROR = {"README.md", ".gitattributes", "tokenizer.json", "spiece.model", "vocab.txt"}
WEIGHT_SUFFIXES = (".safetensors", ".bin")


def repo_name(layer: str, system: str) -> str:
    return f"appraisal-{system}-{layer}"


MODELS = [(layer, system) for layer in LAYERS for system in SYSTEMS]


# --------------------------------------------------------------------------- small utilities


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r])


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def safetensors_parameters(path: Path) -> int:
    """Parameter count from the safetensors header; no tensor is loaded."""
    with path.open("rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    total = 0
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        count = 1
        for dim in meta["shape"]:
            count *= dim
        total += count
    return total


def _load_script(name: str):
    """Import a sibling script by path (``scripts`` is not a package)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- ingest and verify


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract ``archive`` into ``dest`` refusing paths that escape it (zip-slip)."""
    dest = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if dest != target and dest not in target.parents:
                raise ValueError(f"{archive.name}: unsafe path in archive: {member.filename}")
        zf.extractall(dest)


TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".md", ".yaml", ".yml", ".log", ".txt", ".py"}


def _hash_matches(path: Path, size: int, sha: str) -> bool:
    """True if ``path`` is the manifest's file, byte for byte or up to line endings.

    The notebook wrote some text files (the csv ones) with CRLF line endings; git normalises
    them to LF on commit (``.gitattributes``). A text file counts as intact if converting its
    LF endings back to CRLF reproduces the recorded hash.
    """
    if path.stat().st_size == size and sha256_file(path) == sha:
        return True
    if path.suffix in TEXT_SUFFIXES:
        data = path.read_bytes().replace(b"\r\n", b"\n")
        return hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest() == sha
    return False


def verify_folder(folder: Path, weights_dir: Path | None = None) -> list[dict]:
    """Compare every file listed in ``folder/MANIFEST.json`` with the file on disk.

    Files that are not mirrored (weights, tokenizer files) are reported as ``missing`` unless
    ``weights_dir`` contains them. A file's own MANIFEST entry is not checked (it cannot contain
    its own hash). Text files are compared up to CRLF/LF line endings (see ``_hash_matches``).
    """
    manifest = read_json(folder / "MANIFEST.json")
    rows = []
    for rel, meta in sorted(manifest["files"].items()):
        candidates = [folder / rel]
        if weights_dir is not None:
            candidates.insert(0, weights_dir / rel)
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            status = "missing"
        elif _hash_matches(found, meta["bytes"], meta["sha256"]):
            status = "ok"
        else:
            status = "size-mismatch" if found.stat().st_size != meta["bytes"] and found.suffix not in TEXT_SUFFIXES else "hash-mismatch"
        rows.append({"file": rel, "status": status, "bytes": meta["bytes"], "sha256": meta["sha256"]})
    return rows


def ingest(zips: Sequence[Path], out: Path) -> dict:
    """Unpack release metadata archives into ``out`` (``layers/<layer>`` and ``models/<repo>``)."""
    report: dict = {"archives": {}, "models": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for z in zips:
            work = Path(tmp) / z.stem
            safe_extract(z, work)
            tops = [p for p in work.iterdir() if p.is_dir()]
            if len(tops) != 1 or not tops[0].name.endswith("_metadata"):
                raise ValueError(f"{z.name}: expected one '<layer>_metadata' folder, found {[p.name for p in tops]}")
            top = tops[0]
            layer = top.name.removesuffix("_metadata")
            if layer not in LAYERS:
                raise ValueError(f"{z.name}: unknown layer {layer!r}")
            for sub in ("provenance", "logs"):
                shutil.copytree(top / sub, out / "layers" / layer / sub, dirs_exist_ok=True)
            for system in SYSTEMS:
                name = repo_name(layer, system)
                src = top / "hf" / name
                if not (src / "MANIFEST.json").is_file():
                    raise ValueError(f"{z.name}: {name}/MANIFEST.json missing")
                dst = out / "models" / name
                for f in sorted(src.rglob("*")):
                    rel = f.relative_to(src)
                    if f.is_file() and rel.as_posix() not in SKIP_ON_MIRROR and f.suffix not in WEIGHT_SUFFIXES:
                        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, dst / rel)
                rows = verify_folder(src)
                bad = [r["file"] for r in rows if r["status"] in ("size-mismatch", "hash-mismatch")]
                if bad:
                    raise ValueError(f"{name}: files differ from MANIFEST.json: {bad}")
                report["models"][name] = {
                    "files_in_manifest": len(rows),
                    "verified_in_archive": sum(r["status"] == "ok" for r in rows),
                    "not_in_archive": sorted(r["file"] for r in rows if r["status"] == "missing"),
                }
            report["archives"][z.name] = {"sha256": sha256_file(z), "bytes": z.stat().st_size, "layer": layer}
    write_json(out / "ingest_report.json", report)
    return report


# --------------------------------------------------------------------------- pipeline-log parser


@dataclass
class RunRecord:
    """One training run of one system as recorded in a notebook pipeline log."""

    layer: str
    system: str
    index: int  # 1-based order of this system's training runs in the log
    eval_loss: list[tuple[float, float]] = field(default_factory=list)  # (epoch, validation loss)
    test: dict[str, tuple[float, float, float]] = field(default_factory=dict)  # view -> (P, R, F1)
    test_support: int | None = None
    test_ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    unaligned: dict[str, int] = field(default_factory=dict)  # split -> unalignable T5 strings
    truncated: dict[str, tuple[int, ...]] = field(default_factory=dict)

    @property
    def best_epoch(self) -> float | None:
        return min(self.eval_loss, key=lambda t: t[1])[0] if self.eval_loss else None


_CMD = re.compile(r"^\$ \S+ -m appraisal_ner\.cli (?P<sub>\w+)(?P<rest>.*)$")
_SYS = re.compile(r"(?:config_as_run_|/outputs/|roundtrip_)(?P<sys>t5-small|bert-base)")
_EVAL_LOSS = re.compile(r"'eval_loss': ([0-9.eE+-]+).*?'epoch': ([0-9.]+)")
_MICRO = re.compile(r"^\|\s*\*\*micro\*\*\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*(\d+)\s*\|")
_CI = re.compile(r"exact \[([0-9.]+), ([0-9.]+)\], partial \[([0-9.]+), ([0-9.]+)\]")
_UNALIGNED = re.compile(r"generated spans for (\d+) documents \((\d+) unalignable")
_T5_TRUNC = re.compile(r"truncated (\d+) source and (\d+) target sequences")
_BERT_TRUNC = re.compile(r"(\d+) documents reached max_source_length")


def parse_pipeline_log(text: str, layer: str) -> list[RunRecord]:
    """Recover per-run metrics from a notebook pipeline log.

    The log tees every command (``$ ...``) and its output. A run starts at each ``train`` command;
    the ``predict``/``evaluate`` commands that follow (until the next ``train``) belong to it. Only
    the *first* ``predict --split test`` of a run is read for alignment counts, because the second
    one is the determinism re-prediction.
    """
    runs: list[RunRecord] = []
    counters: dict[str, int] = defaultdict(int)
    current: RunRecord | None = None
    sub = split = None
    micro_seen = 0
    predicted: set[str] = set()
    trunc_seen = 0
    for line in text.splitlines():
        m = _CMD.match(line)
        if m:
            sub, rest = m["sub"], m["rest"]
            s = _SYS.search(rest)
            system = s["sys"] if s else None
            split = None
            micro_seen = 0
            if "roundtrip_" in rest:
                sub = "roundtrip"  # reload-from-package check, not a run
            if "--split test" in rest:
                split = "test"
            elif "--split validation" in rest:
                split = "validation"
            if "/eval/test" in rest:
                split = "test"
            elif "/eval/validation" in rest:
                split = "validation"
            if sub == "train" and system:
                counters[system] += 1
                current = RunRecord(layer, system, counters[system])
                runs.append(current)
                predicted, trunc_seen = set(), 0
            continue
        if current is None:
            continue
        if sub == "train":
            e = _EVAL_LOSS.search(line)
            if e:
                current.eval_loss.append((float(e[2]), float(e[1])))
            t = _T5_TRUNC.search(line)
            b = _BERT_TRUNC.search(line)
            if t or b:
                key = ("train", "validation")[min(trunc_seen, 1)]
                current.truncated[key] = (int(t[1]), int(t[2])) if t else (int(b[1]),)
                trunc_seen += 1
        elif sub == "predict" and split:
            u = _UNALIGNED.search(line)
            if u and split not in predicted:
                predicted.add(split)
                current.unaligned[split] = int(u[2])
        elif sub == "evaluate" and split == "test":
            mm = _MICRO.match(line)
            if mm:
                view = ("exact", "partial", "boundary_only")[min(micro_seen, 2)]
                current.test[view] = (float(mm[1]), float(mm[2]), float(mm[3]))
                if view == "exact":
                    current.test_support = int(mm[4])
                micro_seen += 1
            c = _CI.search(line)
            if c:
                current.test_ci = {"exact": (float(c[1]), float(c[2])), "partial": (float(c[3]), float(c[4]))}
    return runs


def parse_events(path: Path) -> dict:
    """Timeline of a layer's notebook runs: attempts, failures and per-stage seconds."""
    attempts: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["event"] == "layer_start":
            attempts.append({"started": e["ts"], "failed_stage": None, "error": None, "stage_seconds": {}})
        elif attempts and e["event"] == "stage_failed":
            attempts[-1].update(failed_stage=e["stage"], error=e["error"])
        elif attempts and e["event"] == "stage_done":
            attempts[-1]["stage_seconds"][e["stage"]] = e["seconds"]
        elif attempts and e["event"] == "layer_done":
            attempts[-1]["completed"] = True
    return {"attempts": attempts, "complete_runs": [a for a in attempts if a.get("completed")]}


# --------------------------------------------------------------------------- release data access


class Release:
    """Read access to ``results/hf_release`` (the mirrored Hub metadata of the four models)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def model(self, layer: str, system: str) -> Path:
        return self.root / "models" / repo_name(layer, system)

    def metrics(self, layer: str, system: str, split: str = "test") -> dict:
        return read_json(self.model(layer, system) / "eval" / split / "metrics.json")

    def training_summary(self, layer: str, system: str) -> dict:
        return read_json(self.model(layer, system) / "training" / "training_summary.json")

    def trainer_state(self, layer: str, system: str) -> dict:
        return read_json(self.model(layer, system) / "training" / "trainer_state.json")

    def manifest(self, layer: str, system: str) -> dict:
        return read_json(self.model(layer, system) / "MANIFEST.json")

    def provenance(self, layer: str, system: str, name: str):
        return read_json(self.model(layer, system) / "provenance" / name)

    def layer_runs(self, layer: str) -> list[RunRecord]:
        log = self.root / "layers" / layer / "logs" / f"{layer}_pipeline.log"
        return parse_pipeline_log(log.read_text(encoding="utf-8"), layer)

    def layer_events(self, layer: str) -> dict:
        return parse_events(self.root / "layers" / layer / "logs" / f"{layer}_events.jsonl")


def published_unaligned(results_root: Path, layer: str) -> int | None:
    """Unalignable T5 strings on the test set in the published run (first 105-document T5 line)."""
    log = results_root / layer / "run_logs" / "run.log"
    for line in log.read_text(encoding="utf-8").splitlines():
        m = _UNALIGNED.search(line)
        if m and "models.t5" in line and m[1] == "105":
            return int(m[2])
    return None


def published_eval_loss(results_root: Path, layer: str, system: str) -> list[tuple[float, float]]:
    rows = read_csv(results_root / layer / "systems" / system / "train" / "train_log.csv")
    return [(float(r["epoch"]), float(r["eval_loss"])) for r in rows if r.get("eval_loss")]


# --------------------------------------------------------------------------- analysis


def _prf_counts(vec: Sequence[float]) -> tuple[float, float, float]:
    tp, fp, fn = vec[0], vec[1], vec[2]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def analyze(data_root: Path, results_root: Path, release_root: Path, out: Path, n_boot: int = 2000) -> dict:
    """Compute every table of the release analysis. Returns the in-memory tables."""
    from appraisal_ner.analysis import classify_errors, summarize
    from appraisal_ner.metrics import match_spans

    cla = _load_script("cross_layer_analysis")
    rel = Release(release_root)
    tables: dict[str, list[list]] = {}
    extra: dict = {"runs": {}, "events": {}}

    gold = {layer: cla.read_jsonl(data_root / layer / "test.jsonl") for layer in LAYERS}
    pub_pred, new_pred = {}, {}
    for layer, system in MODELS:
        pub_pred[(layer, system)] = cla.load_predictions(
            results_root / layer / "systems" / system / "predictions_test.jsonl", gold[layer])
        new_pred[(layer, system)] = cla.load_predictions(
            rel.model(layer, system) / "predictions" / "predictions_test.jsonl", gold[layer])

    # ---- H01 release integrity
    rows = []
    for layer, system in MODELS:
        files = verify_folder(rel.model(layer, system))
        man = rel.manifest(layer, system)
        checks = rel.provenance(layer, system, "checks.json")
        rt = rel.provenance(layer, system, "package_roundtrip.json")
        layer_sum = read_json(release_root / "layers" / layer / "provenance" / "layer_summary.json")
        wfile = man["files"].get("model.safetensors", {})
        rows.append([layer, system, repo_name(layer, system), len(files),
                     sum(f["status"] == "ok" for f in files),
                     sum(f["status"] in ("size-mismatch", "hash-mismatch") for f in files),
                     sum(f["status"] == "missing" for f in files),
                     sum(bool(c["ok"]) for c in checks), len(checks),
                     "yes" if rt["identical"] else "NO",
                     "yes" if layer_sum["systems"][system]["eval"]["deterministic"] else "NO",
                     man["parameters"], wfile.get("bytes"), wfile.get("sha256")])
    tables["H01_release_integrity"] = rows
    head01 = ["layer", "system", "hub_repo", "manifest_files", "verified_here", "mismatching", "not_mirrored",
              "checks_passed", "checks_total", "package_roundtrip_identical", "repeat_prediction_identical",
              "parameters", "weights_bytes", "weights_sha256"]

    # ---- per-run records (published / retained re-run / earlier re-run recovered from the log)
    runs_by = {}
    for layer in LAYERS:
        ev = rel.layer_events(layer)
        extra["events"][layer] = ev
        for r in rel.layer_runs(layer):
            runs_by[(layer, r.system, r.index)] = r
    n_runs = {k: max(i for (l, s, i) in runs_by if (l, s) == k) for k in MODELS}

    # ---- H02 replication across runs (exact / partial / boundary-only micro-F1)
    rows = []
    for layer, system in MODELS:
        pub = read_json(results_root / layer / "systems" / system / "eval" / "metrics.json")
        pci = pub["micro_f1_ci95"]
        entries = [("published", pub["scores"], pci, published_unaligned(results_root, layer) if system == "t5-small" else None)]
        for i in range(1, n_runs[(layer, system)] + 1):
            r = runs_by[(layer, system, i)]
            last = i == n_runs[(layer, system)]
            label = "re-run (released weights)" if last else f"re-run {i} (earlier, from log)"
            sc = {v: {"micro": dict(zip(("precision", "recall", "f1"), r.test[v], strict=True))} for v in r.test}
            ci = {k: list(v) for k, v in r.test_ci.items()}
            entries.append((label, sc, ci, r.unaligned.get("test")))
        for label, sc, ci, unal in entries:
            rows.append([layer, system, label, sc["exact"]["micro"]["precision"], sc["exact"]["micro"]["recall"],
                         sc["exact"]["micro"]["f1"], ci["exact"][0], ci["exact"][1],
                         sc["partial"]["micro"]["f1"], sc["boundary_only"]["micro"]["f1"],
                         unal if unal is not None else ""])
    tables["H02_replication_scores"] = rows
    head02 = ["layer", "system", "run", "exact_precision", "exact_recall", "exact_f1", "exact_f1_ci_low",
              "exact_f1_ci_high", "partial_f1", "boundary_only_f1", "t5_unalignable_strings_test"]

    # ---- H03 agreement between the published run and the released weights
    rows = []
    for layer, system in MODELS:
        g = [d.spans for d in gold[layer]]
        a, b = pub_pred[(layer, system)], new_pred[(layer, system)]
        both = only_a = only_b = identical = 0
        for x, y in zip(a, b, strict=True):
            pairs, fn, fp = match_spans(x, y, min_iou=1.0, match_label=True)
            both, only_a, only_b = both + len(pairs), only_a + len(fn), only_b + len(fp)
            identical += not fn and not fp
        vec_a = [cla.total_vec(cla.doc_counts(gg, aa, 1.0)) for gg, aa in zip(g, a, strict=True)]
        vec_b = [cla.total_vec(cla.doc_counts(gg, bb, 1.0)) for gg, bb in zip(g, b, strict=True)]
        per_doc = [list(u) + list(v) for u, v in zip(vec_a, vec_b, strict=True)]

        def delta(acc):
            return _prf_counts(acc[3:6])[2] - _prf_counts(acc[0:3])[2]

        reps = cla.bootstrap(per_doc, delta, n_boot, seed=SEED)
        lo, hi = cla.percentile_ci(reps)
        tot_a = [sum(v[i] for v in per_doc) for i in range(6)]
        d0 = delta(tot_a)
        rows.append([layer, system, len(g), identical, both, only_a, only_b,
                     both / (both + only_a + only_b) if both + only_a + only_b else 1.0,
                     2 * both / (2 * both + only_a + only_b) if both + only_a + only_b else 1.0,
                     d0, lo, hi, cla.paired_pvalue(reps)])
    tables["H03_run_agreement"] = rows
    head03 = ["layer", "system", "documents", "documents_identical", "spans_in_both", "spans_only_published",
              "spans_only_rerun", "span_jaccard", "span_agreement_f1", "delta_exact_f1_rerun_minus_published",
              "delta_ci_low", "delta_ci_high", "delta_p_bootstrap"]

    # ---- H04 training dynamics (validation loss per epoch)
    rows = []
    for layer, system in MODELS:
        curves = {"published": published_eval_loss(results_root, layer, system)}
        for i in range(1, n_runs[(layer, system)] + 1):
            curves[f"re-run {i}"] = runs_by[(layer, system, i)].eval_loss
        for label, pts in curves.items():
            best = min(pts, key=lambda t: t[1])[0] if pts else None
            for epoch, loss in pts:
                rows.append([layer, system, label, epoch, loss, int(epoch == best)])
    tables["H04_validation_loss_by_epoch"] = rows
    head04 = ["layer", "system", "run", "epoch", "validation_loss", "is_best_epoch"]

    # ---- H05 error taxonomy, published vs released weights (IoU >= 0.5, as in the model cards)
    rows = []
    for layer, system in MODELS:
        for label, preds in (("published", pub_pred), ("re-run (released)", new_pred)):
            counts = dict(summarize(classify_errors(gold[layer], preds[(layer, system)], min_iou=0.5)))
            total = sum(counts.values())
            for kind, n in sorted(counts.items()):
                rows.append([layer, system, label, kind, n, n / total if total else 0.0])
    tables["H05_error_taxonomy"] = rows
    head05 = ["layer", "system", "run", "error_type", "count", "share"]
    for layer, system in MODELS:  # cross-check against the numbers stored with the release
        mine = {r[3]: r[4] for r in rows if r[0] == layer and r[1] == system and r[2] == "re-run (released)"}
        stored = rel.provenance(layer, system, "error_taxonomy_test.json")
        if mine != stored:
            raise AssertionError(f"{layer}/{system}: recomputed error taxonomy differs from the stored one")

    # ---- H06 alignment and truncation (published vs each re-run)
    rows = []
    for layer, system in MODELS:
        pub_log = (results_root / layer / "run_logs" / "run.log").read_text(encoding="utf-8")
        if system == "t5-small":
            pairs = [(int(m[1]), int(m[2])) for m in _T5_TRUNC.finditer(pub_log)][:2]
        else:
            pairs = [(int(m[1]), "") for m in _BERT_TRUNC.finditer(pub_log)][:2]
        pairs += [("", "")] * (2 - len(pairs))
        rows.append([layer, system, "published", *pairs[0], *pairs[1],
                     published_unaligned(results_root, layer) if system == "t5-small" else ""])
        for i in range(1, n_runs[(layer, system)] + 1):
            r = runs_by[(layer, system, i)]
            tr = [tuple(r.truncated.get(k, ())) + ("", "") for k in ("train", "validation")]
            rows.append([layer, system, f"re-run {i}", *tr[0][:2], *tr[1][:2], r.unaligned.get("test", "")])
    tables["H06_truncation_alignment"] = rows
    head06 = ["layer", "system", "run", "train_truncated_sources", "train_truncated_targets",
              "validation_truncated_sources", "validation_truncated_targets", "t5_unalignable_strings_test"]

    # ---- H07 resource profile of the released training runs
    rows = []
    for layer, system in MODELS:
        ts = rel.training_summary(layer, system)
        st = rel.trainer_state(layer, system)
        tm = rel.provenance(layer, system, "inference_timing.json")["test"]
        man = rel.manifest(layer, system)
        gpu = ts["gpu"]
        epochs = ts["epochs_completed"]
        m = rel.metrics(layer, system)
        rows.append([layer, system, man["parameters"], man["files"]["model.safetensors"]["bytes"] / 2**20,
                     ts["wall_clock_seconds"], epochs, ts["wall_clock_seconds"] / epochs, ts["global_step"],
                     ts["global_step"] / ts["wall_clock_seconds"], st.get("total_flos", ""),
                     gpu["peak_memory_mib"], gpu["mean_utilization_pct"], gpu["mean_power_w"],
                     gpu["estimated_gpu_energy_wh"], gpu["max_temperature_c"],
                     tm["documents"], tm["cli_wall_seconds"], tm["documents_per_second_end_to_end"],
                     tm["cli_wall_seconds"] / tm["documents"], m["scores"]["exact"]["micro"]["f1"]])
    tables["H07_resource_profile"] = rows
    head07 = ["layer", "system", "parameters", "weights_mib", "train_seconds", "epochs_run", "seconds_per_epoch",
              "optimizer_steps", "steps_per_second", "trainer_total_flos", "peak_gpu_memory_mib",
              "mean_gpu_utilization_pct", "mean_gpu_power_w", "estimated_gpu_energy_wh", "max_gpu_temperature_c",
              "test_documents", "predict_cli_seconds", "documents_per_second_end_to_end", "seconds_per_document",
              "test_exact_micro_f1"]

    # ---- H08 wall-clock of repeated identical runs (shared Colab T4)
    rows = []
    for layer in LAYERS:
        for n, a in enumerate(extra["events"][layer]["complete_runs"], start=1):
            for stage, sec in sorted(a["stage_seconds"].items()):
                if stage.endswith(": train"):
                    rows.append([layer, stage.split(":")[0], n, a["started"], sec])
        for a in extra["events"][layer]["attempts"]:
            if a.get("failed_stage"):
                rows.append([layer, "-", "failed attempt", a["started"], a["error"][:80]])
    tables["H08_notebook_attempts"] = rows
    head08 = ["layer", "system", "complete_run", "started_utc", "train_seconds_or_error"]

    heads = {"H01_release_integrity": head01, "H02_replication_scores": head02, "H03_run_agreement": head03,
             "H04_validation_loss_by_epoch": head04, "H05_error_taxonomy": head05,
             "H06_truncation_alignment": head06, "H07_resource_profile": head07, "H08_notebook_attempts": head08}
    for name, rows in tables.items():
        write_csv(out / "tables" / f"{name}.csv", heads[name], rows)
    extra["runs"] = {f"{k[0]}/{k[1]}/{k[2]}": {"eval_loss": v.eval_loss, "test": v.test, "ci": v.test_ci,
                                                "unaligned": v.unaligned, "truncated": v.truncated}
                     for k, v in sorted(runs_by.items())}
    write_json(out / "summary.json", {
        "bootstrap_resamples": n_boot, "seed": SEED, "tables": sorted(tables),
        "attempts": {layer: [{k: v for k, v in a.items() if k != "stage_seconds"} for a in extra["events"][layer]["attempts"]]
                     for layer in LAYERS},
        "recovered_runs": extra["runs"]})
    return {"tables": tables, "heads": heads, "gold": gold, "pub": pub_pred, "new": new_pred, "runs": runs_by,
            "n_runs": n_runs, "rel": rel}



# --------------------------------------------------------------------------- figures

COLORS = {"t5-small": "#0072B2", "bert-base": "#E69F00"}
RUN_MARKERS = {"published": "o", "earlier": "s", "released": "D"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
                         "figure.dpi": 100, "savefig.dpi": 200})
    return plt


def _save(plt, fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    return path.name


def _run_kind(label: str) -> str:
    return "published" if label == "published" else ("released" if "released" in label else "earlier")


def make_figures(res: dict, out: Path) -> list[str]:
    plt = _plt()
    figs = out / "figures"
    made: list[str] = []
    tab = res["tables"]
    rel: Release = res["rel"]

    # 1. exact micro-F1 of every training run, with the 95 % bootstrap CI of that run
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    for ax, layer in zip(axes, LAYERS, strict=True):
        rows = [r for r in tab["H02_replication_scores"] if r[0] == layer]
        for gi, system in enumerate(SYSTEMS):
            sel = [r for r in rows if r[1] == system]
            for k, r in enumerate(sel):
                x = gi + (k - (len(sel) - 1) / 2) * 0.17
                kind = _run_kind(r[2])
                ax.errorbar(x, r[5], yerr=[[r[5] - r[6]], [r[7] - r[5]]], fmt=RUN_MARKERS[kind],
                            color=COLORS[system], mfc=COLORS[system] if kind != "earlier" else "white",
                            ms=6, lw=1.0, capsize=2.5)
        ax.set_xticks(range(2), [SYSTEM_NAMES[s] for s in SYSTEMS])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, None)
        ax.set_title(f"{layer.capitalize()}: exact micro-F1, test (n=105)")
        ax.set_ylabel("micro-F1 (95% bootstrap CI)")
    from matplotlib.lines import Line2D

    axes[1].legend([Line2D([], [], marker=m, color="0.3", mfc="0.3" if k != "earlier" else "white", ls="")
                    for k, m in RUN_MARKERS.items()],
                   ["published run", "earlier re-run (scores from log)", "re-run, released weights"],
                   frameon=False, fontsize=7.5, loc="upper left")
    made.append(_save(plt, fig, figs / "figH1_replication.png"))

    # 2. validation loss per epoch for every run
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=False)
    for ax, (layer, system) in zip(axes.flat, MODELS, strict=True):
        rows = [r for r in tab["H04_validation_loss_by_epoch"] if r[0] == layer and r[1] == system]
        for label in dict.fromkeys(r[2] for r in rows):
            pts = [(r[3], r[4]) for r in rows if r[2] == label]
            kind = "published" if label == "published" else ("released" if label == f"re-run {res['n_runs'][(layer, system)]}" else "earlier")
            ax.plot(*zip(*pts, strict=True), marker=RUN_MARKERS[kind], ms=4, lw=1.1, color=COLORS[system],
                    mfc=COLORS[system] if kind != "earlier" else "white",
                    alpha=0.95 if kind == "released" else 0.7, label=("re-run (released)" if kind == "released" else label))
            b = min(pts, key=lambda t: t[1])
            ax.axvline(b[0], color=COLORS[system], lw=0.6, ls=":", alpha=0.6)
        ax.set_title(f"{SYSTEM_NAMES[system]}, {layer.capitalize()}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation loss")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.legend(frameon=False, fontsize=7.5)
    made.append(_save(plt, fig, figs / "figH2_training_dynamics.png"))

    # 3. resource profile
    prof = {(r[0], r[1]): r for r in tab["H07_resource_profile"]}
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.3))
    spec = [(4, "training time (s)"), (13, "estimated GPU energy (Wh)"), (10, "peak GPU memory (MiB)"),
            (17, "inference throughput (documents/s)")]
    for ax, (col, title) in zip(axes, spec, strict=True):
        for li, layer in enumerate(LAYERS):
            for si, system in enumerate(SYSTEMS):
                v = prof[(layer, system)][col]
                x = li + (si - 0.5) * 0.36
                ax.bar(x, v, 0.32, color=COLORS[system], label=SYSTEM_NAMES[system] if li == 0 else None)
                ax.text(x, v, f"{v:,.1f}" if v < 100 else f"{v:,.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(2), [layer.capitalize() for layer in LAYERS])
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    axes[0].legend(frameon=False, fontsize=8)
    made.append(_save(plt, fig, figs / "figH3_resource_profile.png"))

    # 4. GPU utilisation and memory during training
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.4))
    for ax, (layer, system) in zip(axes.flat, MODELS, strict=True):
        rows = read_csv(rel.model(layer, system) / "training" / "gpu_monitor.csv")
        t = [float(r["seconds"]) for r in rows]
        ax.plot(t, [float(r["utilization_pct"]) for r in rows], color=COLORS[system], lw=1.0)
        peak = max(float(r["memory_mib"]) for r in rows)
        temp = max(float(r["temperature_c"]) for r in rows)
        ax.set(ylim=(0, 105), xlabel="seconds since training start", ylabel="GPU utilisation (%)")
        ax.set_title(f"{SYSTEM_NAMES[system]}, {layer.capitalize()}\n"
                     f"peak memory {peak:,.0f} MiB, max temperature {temp:.0f} C", fontsize=8.5)
    made.append(_save(plt, fig, figs / "figH4_gpu_utilisation.png"))

    # 5. span-level agreement between the published run and the released weights
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    rows = tab["H03_run_agreement"]
    ypos = list(range(len(rows)))[::-1]
    for y, r in zip(ypos, rows, strict=True):
        left = 0
        for val, shade, lab in ((r[4], 1.0, "in both runs"), (r[5], 0.55, "published run only"),
                                (r[6], 0.3, "re-run only")):
            ax.barh(y, val, left=left, height=0.55, color=COLORS[r[1]], alpha=shade,
                    label=lab if y == ypos[0] else None, edgecolor="white", linewidth=1.5)
            left += val
        ax.text(left + 15, y, f"{r[4]} | {r[5]} | {r[6]}", va="center", fontsize=8)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
    ax.set_yticks(ypos, [f"{SYSTEM_NAMES[r[1]]}, {r[0]}" for r in rows])
    ax.set_xlabel("predicted test-set spans, exact boundaries and label (labels: in both | published only | re-run only)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    made.append(_save(plt, fig, figs / "figH5_run_agreement.png"))

    # 6. error taxonomy
    kinds = ["correct", "boundary_error", "label_confusion_within_system", "missed", "spurious"]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.4))
    for ax, (layer, system) in zip(axes.flat, MODELS, strict=True):
        rows = [r for r in tab["H05_error_taxonomy"] if r[0] == layer and r[1] == system]
        for k, run in enumerate(("published", "re-run (released)")):
            vals = [next((r[4] for r in rows if r[2] == run and r[3] == kd), 0) for kd in kinds]
            ax.bar([i + (k - 0.5) * 0.38 for i in range(len(kinds))], vals, 0.36, color=COLORS[system],
                   alpha=1.0 if k else 0.5, label=run)
        ax.set_xticks(range(len(kinds)), ["correct", "boundary", "label", "missed", "spurious"], fontsize=8)
        ax.set_title(f"{SYSTEM_NAMES[system]}, {layer.capitalize()}")
        ax.set_ylabel("count (test)")
        ax.legend(frameon=False, fontsize=7.5)
    made.append(_save(plt, fig, figs / "figH6_error_taxonomy.png"))
    return made



# --------------------------------------------------------------------------- Hub cards


def _f(x: float) -> str:
    return f"{float(x):.3f}"


def _md_table(header: Sequence[str], rows: Iterable[Sequence], align: Sequence[str] | None = None) -> str:
    align = align or ["---"] * len(header)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def read_table(release: Path, name: str) -> list[dict]:
    return read_csv(release / "analysis" / "tables" / f"{name}.csv")


def per_model_figures(release: Path, layer: str, system: str, dest: Path) -> list[str]:
    """Per-label scores and the label confusion matrix of the released model (test set)."""
    plt = _plt()
    rel = Release(release)
    m = rel.metrics(layer, system)
    made = []
    labels = list(LABELS[layer])
    pl = m["scores"]["exact"]["per_label"]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    width = 0.26
    for k, (key, name, shade) in enumerate((("precision", "precision", 0.45), ("recall", "recall", 0.7),
                                            ("f1", "F1", 1.0))):
        xs = [i + (k - 1) * width for i in range(len(labels))]
        vals = [pl[lab][key] for lab in labels]
        ax.bar(xs, vals, width * 0.92, color=COLORS[system], alpha=shade, label=name)
        for x, v in zip(xs, vals, strict=True):
            ax.text(x, v + 0.008, f"{v:.2f}", ha="center", fontsize=7)
    support = {lab: pl[lab]["tp"] + pl[lab]["fn"] for lab in labels}
    ax.set_xticks(range(len(labels)), [f"{lab}\n(n={support[lab]})" for lab in labels])
    ax.set_ylim(0, max(0.5, max(pl[lab][k] for lab in labels for k in ("precision", "recall", "f1")) + 0.08))
    ax.set_title(f"{SYSTEM_NAMES[system]}, {layer.capitalize()}: exact per-label scores (test)")
    ax.legend(frameon=False, fontsize=8)
    made.append(_save(plt, fig, dest / "per_label_scores.png"))

    rows = read_csv(rel.model(layer, system) / "eval" / "test" / "confusion.csv")
    cols = [c for c in rows[0] if c != "gold\\pred"]
    mat = [[int(r[c]) for c in cols] for r in rows]
    names = [r["gold\\pred"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    norm = [[v / sum(row) if sum(row) else 0 for v in row] for row in mat]
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i, row in enumerate(mat):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if norm[i][j] > 0.55 else "black")
    ax.set_xticks(range(len(cols)), ["(no match)" if c == "<none>" else c for c in cols], rotation=25, ha="right")
    ax.set_yticks(range(len(names)), ["(spurious)" if n == "<none>" else n for n in names])
    ax.set_xlabel("predicted label")
    ax.set_ylabel("gold label")
    ax.set_title("Label confusion on test (cell colour = share of the gold row)", fontsize=8.5)
    ax.spines[:].set_visible(False)
    made.append(_save(plt, fig, dest / "label_confusion.png"))
    return made


def _stmt_per_label(pl: dict) -> list[str]:
    out = []
    for lab, v in pl.items():
        if v["tp"] + v["fp"] == 0:
            out.append(f"`{lab}` is **never predicted** ({v['fn']} gold spans, all missed).")
    return out


def model_card(layer: str, system: str, ctx: dict) -> str:
    """Render the Hub model card from stored artefacts only."""
    import yaml

    rel: Release = ctx["rel"]
    release = rel.root
    name = repo_name(layer, system)
    repo_id = f"{HUB_USER}/{name}"
    disp, lay = SYSTEM_NAMES[system], layer.capitalize()
    m, mv = rel.metrics(layer, system), rel.metrics(layer, system, "validation")
    ex, par, bo = m["scores"]["exact"], m["scores"]["partial"], m["scores"]["boundary_only"]
    ci = m["micro_f1_ci95"]
    man, ts = rel.manifest(layer, system), rel.training_summary(layer, system)
    env = rel.provenance(layer, system, "environment.json")
    stats = rel.provenance(layer, system, "dataset_statistics.json")
    cfg = yaml.safe_load((rel.model(layer, system) / "appraisal_ner_config.yaml").read_text())
    tm = rel.provenance(layer, system, "inference_timing.json")["test"]
    gpu = ts["gpu"]
    prof = next(r for r in read_table(release, "H07_resource_profile") if r["layer"] == layer and r["system"] == system)
    rep = [r for r in read_table(release, "H02_replication_scores") if r["layer"] == layer and r["system"] == system]
    agree = next(r for r in read_table(release, "H03_run_agreement") if r["layer"] == layer and r["system"] == system)
    tax = [r for r in read_table(release, "H05_error_taxonomy")
           if r["layer"] == layer and r["system"] == system and r["run"].startswith("re-run")]
    trunc = [r for r in read_table(release, "H06_truncation_alignment") if r["layer"] == layer and r["system"] == system]
    others = [r for r in read_csv(ROOT / "results" / "analysis" / "tables" / "03_main_results.csv")
              if r["layer"] == layer and r["view"] == "exact"]
    n_pred = {lab: v["tp"] + v["fp"] for lab, v in ex["per_label"].items()}
    gold_n = {lab: v["tp"] + v["fn"] for lab, v in ex["per_label"].items()}
    tot_pred, tot_gold = sum(n_pred.values()), sum(gold_n.values())
    weights_mib = man["files"]["model.safetensors"]["bytes"] / 2**20
    commit = env["repository"]["commit"]
    repo_url = GITHUB

    front = {
        "language": ["en"], "license": "cc-by-nc-sa-4.0", "library_name": "transformers",
        "base_model": "google-t5/t5-small" if system == "t5-small" else "google-bert/bert-base-uncased",
        "pipeline_tag": "text-generation" if system == "t5-small" else "token-classification",
        "tags": ["appraisal-theory", "span-extraction", "evaluative-language", "sentiment-analysis", "socc",
                 f"appraisal-{layer}", "reproducible-research", "text2text-generation" if system == "t5-small" else "bio-tagging"],
        "metrics": ["f1", "precision", "recall"], "inference": False,
        "model-index": [{"name": name, "results": [{
            "task": {"type": "text-generation" if system == "t5-small" else "token-classification",
                     "name": f"Appraisal {lay} span extraction"},
            "dataset": {"name": f"SOCC Appraisal ({lay} layer), held-out test split (105 comments)",
                        "type": "socc-appraisal"},
            "metrics": [
                {"type": "f1", "name": "exact micro-F1", "value": round(ex["micro"]["f1"], 4)},
                {"type": "precision", "name": "exact micro-precision", "value": round(ex["micro"]["precision"], 4)},
                {"type": "recall", "name": "exact micro-recall", "value": round(ex["micro"]["recall"], 4)},
                {"type": "f1", "name": f"partial micro-F1 (IoU >= {m['partial_iou']})", "value": round(par["micro"]["f1"], 4)},
                {"type": "f1", "name": "boundary-only micro-F1 (labels ignored)", "value": round(bo["micro"]["f1"], 4)},
                {"type": "f1", "name": "exact macro-F1", "value": round(ex["macro"]["f1"], 4)}],
            "source": {"name": "appraisal-ner repository", "url": repo_url}}]}],
    }

    kinds = {"correct": "correct (same label, identical boundaries)",
             "boundary_error": "same label, overlapping span with different boundaries",
             "label_confusion_within_system": "overlapping span, different label", "missed": "gold span with no overlapping prediction",
             "spurious": "predicted span with no overlapping gold span"}
    order = list(kinds)
    tax_rows = [(kinds[r["error_type"]], r["count"], f"{float(r['share']) * 100:.1f} %")
                for r in sorted(tax, key=lambda r: order.index(r["error_type"]) if r["error_type"] in order else 99)]
    others_rows = []
    for r in sorted(others, key=lambda r: ("llm" in r["system"], r["system"] != system)):
        mark = " (**this model**, re-run)" if r["system"] == system else ""
        f1 = ex["micro"]["f1"] if r["system"] == system else float(r["f1"])
        lo, hi = (ci["exact"] if r["system"] == system else (float(r["f1_ci95_low"]), float(r["f1_ci95_high"])))
        label = {"t5-small": "T5-small", "bert-base": "BERT-base", "llm-fewshot": "LLM few-shot (Qwen2.5-3B-Instruct, k=8, no training)"}[r["system"]]
        others_rows.append((label + mark, f"{f1:.3f} [{lo:.3f}, {hi:.3f}]"))
    run_rows = [(r["run"], _f(r["exact_f1"]), f"[{_f(r['exact_f1_ci_low'])}, {_f(r['exact_f1_ci_high'])}]",
                 _f(r["partial_f1"]), r["t5_unalignable_strings_test"] or "") for r in rep]
    run_cols = ["run", "exact micro-F1", "95 % CI", "partial micro-F1"] + (["unalignable strings (test)"] if system == "t5-small" else [])
    if system != "t5-small":
        run_rows = [r[:-1] for r in run_rows]
    f1s = [float(r["exact_f1"]) for r in rep]
    spread = max(f1s) - min(f1s)
    half = statistics.mean((float(r["exact_f1_ci_high"]) - float(r["exact_f1_ci_low"])) / 2 for r in rep)
    variation = ("The released weights reproduce the published predictions **exactly**; the package round trip "
                 "(`provenance/package_roundtrip.json`) reproduces the test predictions byte-for-byte."
                 if agree["documents_identical"] == agree["documents"] else
                 "Run-to-run variation exists (training is not bit-reproducible on GPU even with identical seeds), but a repeated "
                 "*prediction* with fixed weights is byte-identical, and the packaged folder reproduces the test predictions "
                 "byte-for-byte (`provenance/package_roundtrip.json`).")
    earlier_note = ("- \"earlier re-run\" scores are parsed from the notebook log (rounded to three decimals); its weights were overwritten."
                    if any("earlier" in r["run"] for r in rep) else "")
    to_end = "\n".join(f"- {s}" for s in _stmt_per_label(ex["per_label"])) or "- Every label is predicted at least once."
    vol = ", ".join(f"`{lab}` {n_pred[lab]} predicted vs {gold_n[lab]} gold" for lab in ex["per_label"])
    tr_t = [r for r in trunc if r["run"].startswith("re-run")][-1]
    if system == "t5-small":
        trunc_txt = (f"training comments truncated at {cfg['model']['max_source_length']} tokens: {tr_t['train_truncated_sources']} "
                     f"sources and {tr_t['train_truncated_targets']} targets (validation: {tr_t['validation_truncated_sources']} / "
                     f"{tr_t['validation_truncated_targets']}); {tr_t['t5_unalignable_strings_test']} generated strings on the test set "
                     "could not be placed in the comment (text not found, or only at positions already taken by another span) and were discarded")
        method = f"""**Input and output.** The model is a text-to-text span extractor. The input is `{cfg['model']['task_prefix']}<comment>`;
the target is the gold spans serialised as `label = span text ; label = span text` (or `none`), spans sorted by position.
Generation uses beam search (`num_beams={cfg['model']['num_beams']}`, maximum target length {cfg['model']['max_target_length']} tokens). Generated strings are parsed
and **aligned back to character offsets in the source text** (`appraisal_ner.linearize.align_spans`); a generated string that cannot be
placed (not in the comment, or only where another span already sits) is discarded and counted. This alignment is what makes the output
comparable to token taggers under one span-level metric."""
        why = ("Sequence-to-sequence extraction needs no task-specific head, handles discontinuous label sets with one "
               "output format, and lets a pre-trained decoder condition each span on the previous ones. The price is "
               "a decoding step that can hallucinate text, which is why alignment failures are reported rather than hidden.")
    else:
        trunc_txt = (f"{tr_t['train_truncated_sources']} training and {tr_t['validation_truncated_sources']} validation comments reached "
                     f"{cfg['model']['max_source_length']} word-pieces and were truncated")
        method = f"""**Input and output.** The model is a token classifier (`AutoModelForTokenClassification`) over **BIO tags** of the
label set ({', '.join(LABELS[layer])}). Character-level gold spans are projected onto word-pieces with the tokenizer's offset
mapping (`appraisal_ner.models.bio`); predicted tags are decoded back to character spans, so predictions are scored
by exactly the same span-level code as the T5 model. Inputs longer than {cfg['model']['max_source_length']} word-pieces are truncated."""
        why = ("Token tagging is the standard, cheap baseline for span extraction: one forward pass, no decoding, no "
               "hallucinations. Its weakness here is that BIO decisions are made per word-piece, so fragmented spans "
               "and over-prediction are typical on small data.")
    hp = cfg["train"]
    hp_rows = [("base model", cfg["model"]["name"]), ("seed", cfg["seed"]), ("epochs (maximum)", hp["epochs"]),
               ("early stopping", f"patience {hp.get('early_stopping_patience')} on validation loss; best checkpoint restored"),
               ("learning rate / weight decay", f"{hp['learning_rate']} / {hp.get('weight_decay', 'default')}"),
               ("batch size (train / eval)", f"{hp['batch_size']} / {hp['eval_batch_size']}"),
               ("warm-up ratio", hp.get("warmup_ratio", "default")), ("precision", "fp32" if hp.get("mixed_precision", "no") == "no" else hp["mixed_precision"]),
               ("maximum source length", cfg["model"]["max_source_length"])]
    if system == "t5-small":
        hp_rows += [("maximum target length", cfg["model"]["max_target_length"]), ("beams", cfg["model"]["num_beams"])]
    hp_rows += [("stopped after / best epoch", f"{ts['epochs_completed']:.0f} / {ts['best_epoch']:.0f}"),
                ("best validation loss", f"{ts['best_eval_loss']:.4f}")]

    body = f"""# {disp} for Appraisal {lay} span extraction (SOCC)

[![code](https://img.shields.io/badge/code-appraisal--ner-181717?logo=github)]({repo_url})
![task](https://img.shields.io/badge/task-span%20extraction-blue)
![layer](https://img.shields.io/badge/Appraisal-{lay}-informational)
![licence](https://img.shields.io/badge/weights-CC%20BY--NC--SA%204.0-lightgrey)

**{disp}** (`{front['base_model']}`) fine-tuned to extract flat **{lay}** spans
({', '.join(f'`{label}`' for label in LABELS[layer])}) from English news comments, following Martin & White's Appraisal framework.
It is one of four models of the research repository **[appraisal-ner]({repo_url})**, which compares T5-small, BERT-base and a
retrieval-augmented few-shot LLM under a single span-level evaluation protocol with bootstrap confidence intervals.

> **Research artefact, not a production classifier.** The task is interpretive, the training set has {stats['train']['documents']} comments, and
> scores are low with wide intervals. The card documents exactly how far the numbers can be trusted.

Sibling models: {', '.join(f"[{repo_name(l, s)}](https://huggingface.co/{HUB_USER}/{repo_name(l, s)})" for l, s in MODELS if (l, s) != (layer, system))}.

## At a glance

{_md_table(["", ""], [
    ("Test exact micro-F1", f"**{_f(ex['micro']['f1'])}** (95 % bootstrap CI {_f(ci['exact'][0])} to {_f(ci['exact'][1])}; precision {_f(ex['micro']['precision'])}, recall {_f(ex['micro']['recall'])})"),
    (f"Test partial micro-F1 (IoU >= {m['partial_iou']})", f"{_f(par['micro']['f1'])} (CI {_f(ci['partial'][0])} to {_f(ci['partial'][1])})"),
    ("Test boundary-only micro-F1 (labels ignored)", f"{_f(bo['micro']['f1'])}: how well evaluative spans are *located*, regardless of label"),
    ("Test exact macro-F1", _f(ex["macro"]["f1"])),
    ("Validation exact micro-F1", _f(mv["scores"]["exact"]["micro"]["f1"])),
    ("Parameters / weights", f"{man['parameters']:,} / {weights_mib:.0f} MiB (fp32 safetensors)"),
    ("Data", f"SOCC Appraisal, {lay} layer: {stats['train']['documents']} / {stats['validation']['documents']} / {stats['test']['documents']} comments (train / validation / test), {stats['train']['spans']} / {stats['validation']['spans']} / {stats['test']['spans']} spans"),
    ("Training", f"{ts['wall_clock_seconds']:.0f} s on one Tesla T4, {ts['epochs_completed']:.0f} epochs (best {ts['best_epoch']:.0f}), seed {cfg['seed']}"),
])}

## Results

![per-label scores](figures/per_label_scores.png)

{_md_table(["label", "precision", "recall", "F1", "TP", "FP", "FN"], [(lab, _f(v["precision"]), _f(v["recall"]), _f(v["f1"]), v["tp"], v["fp"], v["fn"]) for lab, v in ex["per_label"].items()], ["---", "---:", "---:", "---:", "---:", "---:", "---:"])}

Exact match requires identical character boundaries *and* label; partial match requires IoU >= {m['partial_iou']} and the same label;
boundary-only ignores the label. All three use the same one-to-one span matching (`appraisal_ner.metrics`).
Confidence intervals are percentile bootstrap intervals over test **documents** ({m.get('n_documents', 105)} documents, 1,000 resamples, seed 13).

**Reading the errors** (test; every gold span and every predicted span is assigned one outcome, spans are paired when IoU >= 0.5):

{_md_table(["outcome", "count", "share"], tax_rows, ["---", "---:", "---:"])}

{to_end}
- Prediction volume: {vol} (overall {tot_pred} predicted vs {tot_gold} gold).

![label confusion](figures/label_confusion.png)

### Compared with the other systems of the study

{_md_table(["system", "test exact micro-F1 [95 % CI]"], others_rows)}

Rows other than this model are from the published runs of the repository (same split, same metric); the intervals overlap
for several pairs, so the repository's paired bootstrap tests, not this table, should be used to claim a difference
(`results/analysis/tables/06_paired_system_comparisons.csv`).

## Method

{method}

**Why this design.** {why}

**Training.** The configuration is the repository's published one (`appraisal_ner_config.yaml`); it was **not tuned** on the
validation or test set.

{_md_table(["setting", "value"], hp_rows)}

Data handling: {trunc_txt}.

![training dynamics](figures/replication_training_dynamics.png)

## Reproducibility across training runs

The weights of the original run are not available; this model is a **faithful re-run** of the same code, configuration,
seed and split. The split ids and the converted data were verified byte-identical to the published ones, the code
(`src/`, `configs/`) is identical to the commit of the published runs, and the same stack was used
(transformers {env['packages']['transformers']}, torch {env['packages']['torch']}, {env['gpu']['name'] if env['gpu'] else 'CPU'}).

{_md_table(run_cols, run_rows, ["---", "---:", "---:", "---:"] + (["---:"] if system == "t5-small" else []))}

- Largest difference between runs in exact micro-F1: **{spread:.3f}**; mean 95 % CI half-width: {half:.3f}.
- Published run vs the released weights: {agree['documents_identical']} of {agree['documents']} test comments have identical predictions;
  span-level agreement F1 {_f(agree['span_agreement_f1'])}; paired-bootstrap difference in exact micro-F1
  {float(agree['delta_exact_f1_rerun_minus_published']):+.3f} (95 % CI {_f(agree['delta_ci_low'])} to {_f(agree['delta_ci_high'])}).
- {variation}
{earlier_note}

![replication](figures/replication.png)

## Efficiency and resources

Measured on **one shared Colab Tesla T4**, fp32, for the released run. Treat them as orders of magnitude, not benchmarks.
{_timing_note(rel, layer, system)}

{_md_table(["measure", "value", "how it is measured"], [
    ("parameters", f"{man['parameters']:,}", "sum of tensor sizes in the safetensors header"),
    ("weights", f"{weights_mib:.0f} MiB", "size of `model.safetensors`"),
    ("training wall-clock", f"{ts['wall_clock_seconds']:.0f} s ({float(prof['seconds_per_epoch']):.1f} s/epoch, {float(prof['steps_per_second']):.2f} steps/s)", "whole `appraisal-ner train` process, including per-epoch evaluation and checkpointing"),
    ("training compute", f"{float(prof['trainer_total_flos']):.3g} FLOPs", "`total_flos` reported by the Hugging Face Trainer (Trainer's estimate: 6 x tokens x non-embedding parameters)"),
    ("peak GPU memory", f"{gpu['peak_memory_mib']:,.0f} MiB", "maximum of `nvidia-smi` memory.used (includes the CUDA context and cached allocator memory)"),
    ("GPU energy (estimate)", f"{gpu['estimated_gpu_energy_wh']} Wh (mean {gpu['mean_power_w']} W, utilisation {gpu['mean_utilization_pct']} %)", "trapezoid integral of `nvidia-smi` power.draw sampled every 2 s; GPU board only"),
    ("inference, end to end", f"{tm['cli_wall_seconds']:.1f} s for {tm['documents']} comments = {tm['documents_per_second_end_to_end']:.1f} comments/s", f"whole `appraisal-ner predict` process (start-up and model loading included), batch size {hp['eval_batch_size']}"),
], ["---", "---", "---"])}

![resource profile](figures/resource_profile.png)

GPU utilisation during training comes in bursts (one per epoch) separated by idle gaps; the number of bursts equals the
number of epochs, which is consistent with per-epoch evaluation and checkpointing between them (not separately profiled).
The raw 2-second samples are in `training/gpu_monitor.csv`.

## Intended use, limitations and risks

- **Intended:** research on computational analysis of evaluative language; reproducing and extending the appraisal-ner study.
- **Not intended:** judging individuals, moderation or other decisions about people, other genres or languages without re-evaluation.
- **Statistical limits:** one split of {stats['test']['documents']} test comments; the {tot_gold} gold spans of the test set are the
  denominator of every score. Intervals cover test-set sampling only, not variation due to training or data splits.
- **Annotation limits:** appraisal is interpretive. In the corpus paper, raw agreement between annotators was about 81 % for Attitude
  type and 41 to 45 % for Graduation, so the ceiling is well below 1.0. Flattening nested spans discarded 7 to 10 % of the spans.
- **Domain:** English news comments (Globe and Mail) written by a non-representative population; the corpus contains
  opinionated and sometimes offensive text.
- **Inference path:** the Hub widget is disabled on purpose. Decoding requires the repository's span-alignment code; the generic
  `transformers` snippets Hugging Face shows for this model type do not apply.

## How to use

```bash
pip install "appraisal-ner[train] @ git+{repo_url}@{commit}"
```

```python
from huggingface_hub import snapshot_download
from appraisal_ner.config import load_config
from appraisal_ner.data import Example
from appraisal_ner.models import {'t5' if system == 't5-small' else 'bert'} as backend

folder = snapshot_download("{repo_id}")
cfg = load_config(f"{{folder}}/appraisal_ner_config.yaml")
cfg.model.checkpoint = folder
text = "The editorial was a brilliant, deeply honest piece, but the mayor is a liar."
spans = backend.predict(cfg, [Example(id="0", text=text, spans=[])])[0]
for s in spans:
    print(s.label, repr(text[s.start:s.end]), s.start, s.end)
```

`examples/predict_spans.py` in this repository does the same from the command line. Code commit used for training and
packaging: [`{commit[:8]}`]({repo_url}/tree/{commit}).

## Files and verification

{_md_table(["path", "content"], [
    ("`model.safetensors`, `config.json`, tokenizer files", "weights and tokenizer"),
    ("`appraisal_ner_config.yaml`", "the published training and inference configuration"),
    ("`eval/test/`, `eval/validation/`", "`metrics.json` (all views, per-label, bootstrap CIs), `confusion.csv`, `report.md`"),
    ("`predictions/`", "predicted spans per document (ids and offsets only, no comment text)"),
    ("`training/`", "`train_log.csv`, `trainer_state.json`, `training_curves.png`, `training_summary.json`, `gpu_monitor.csv`"),
    ("`provenance/`", "environment (incl. `pip freeze`), config diff against the published config, data statistics and hashes, replication report, error taxonomy, timing, log findings, check results, package round-trip, event log"),
    ("`figures/`", "figures used in this card"),
    ("`MANIFEST.json`", "SHA-256 and size of every file"),
])}

Verify a download: `python scripts/hf_release.py verify --weights-dir <folder containing {name}/>` in the GitHub repository, or hash
the files and compare with `MANIFEST.json`. The weights file has SHA-256 `{man['files']['model.safetensors']['sha256']}`.
{_checks_sentence(rel, layer, system)}

## Licence and data

The weights are derived from the SFU Opinion and Comments Corpus (CC BY-NC-SA 4.0) and are released under **CC BY-NC-SA 4.0**
(non-commercial, attribution, share-alike). The code is MIT. No comment text is redistributed here. This is not legal advice.

## Citation

```bibtex
@software{{ramezani_appraisal_ner,
  author = {{Ramezani, Mohammadreza}},
  title  = {{appraisal-ner: span-level Appraisal extraction with T5, BERT and a few-shot LLM}},
  url    = {{{repo_url}}},
  note   = {{{disp}, {lay} layer, Hugging Face release}}
}}
@article{{kolhatkar2020socc,
  author  = {{Kolhatkar, Varada and Wu, Hanhan and Cavasso, Luca and Francis, Emilie and Shukla, Kavan and Taboada, Maite}},
  title   = {{The {{SFU}} Opinion and Comments Corpus: A corpus for the analysis of online news comments}},
  journal = {{Corpus Pragmatics}}, volume = {{4}}, number = {{2}}, year = {{2020}}
}}
```
"""
    return "---\n" + yaml.safe_dump(front, sort_keys=False, allow_unicode=True) + "---\n\n" + body


def _checks_sentence(rel: Release, layer: str, system: str) -> str:
    checks = rel.provenance(layer, system, "checks.json")
    ok = sum(bool(c["ok"]) for c in checks)
    return (f"{ok} of {len(checks)} automatic checks of the packaging run passed (identical split ids and data files, config equal "
            "to the published one except for paths, code identical to the published commit, deterministic repeat prediction, "
            "package round trip); the list is in `provenance/checks.json`.")


def _timing_note(rel: Release, layer: str, system: str) -> str:
    secs = [sec for a in rel.layer_events(layer)["complete_runs"] for st, sec in a["stage_seconds"].items()
            if st == f"{system}: train"]
    if len(secs) < 2:
        return "Only one complete run of this layer was made, so no timing repeat exists."
    return ("The same training took " + " s and ".join(f"{x:.0f}" for x in secs)
            + " s in two complete runs of the same notebook, so wall-clock times vary by tens of percent on this hardware.")


def dataset_card(release: Path, results: Path) -> str:
    rows = []
    for layer in LAYERS:
        st = read_json(release / "layers" / layer / "provenance" / "dataset_statistics.json")
        for split in ("train", "validation", "test"):
            d = st[split]
            rows.append((layer, split, d["documents"], d["documents_with_spans"], d["spans"],
                         ", ".join(f"{k} {v}" for k, v in d["label_counts"].items())))
    fm = {"license": "cc-by-nc-sa-4.0", "language": ["en"], "pretty_name": "SOCC Appraisal split ids (appraisal-ner)",
          "task_categories": ["token-classification"], "size_categories": ["1K<n<10K"],
          "tags": ["appraisal-theory", "split-ids", "reproducibility", "no-text"],
          "configs": [{"config_name": layer, "data_files": [{"split": sp, "path": f"{layer}/{sp}.csv"}
                                                            for sp in ("train", "validation", "test")]} for layer in LAYERS]}
    import yaml

    body = f"""# SOCC Appraisal: document splits and fingerprints (appraisal-ner)

This repository holds **no comment text**. It is the reproducibility companion of the
[appraisal-ner]({GITHUB}) study and of the four models
[`{HUB_USER}/appraisal-t5-small-attitude`](https://huggingface.co/{HUB_USER}/appraisal-t5-small-attitude),
[`-bert-base-attitude`](https://huggingface.co/{HUB_USER}/appraisal-bert-base-attitude),
[`-t5-small-graduation`](https://huggingface.co/{HUB_USER}/appraisal-t5-small-graduation) and
[`-bert-base-graduation`](https://huggingface.co/{HUB_USER}/appraisal-bert-base-graduation).

It contains what is needed to rebuild the *exact* train / validation / test split from the original corpus, and to prove that you
did: the document ids of every split, the label counts, and SHA-256 fingerprints of the archive and of the converted files.

## Why no text

The annotated comments come from the **SFU Opinion and Comments Corpus (SOCC)**, released under CC BY-NC-SA 4.0
(<https://github.com/sfu-discourse-lab/SOCC>). This repository ships only ids, counts and hashes; the text stays with the original
distribution.

## Contents

| path | content |
|---|---|
| `attitude/{{train,validation,test}}.csv`, `graduation/...` | one column `id`: SOCC document id, in the order used by the experiments |
| `statistics.json` | documents, spans, label counts, span-length and comment-length statistics per layer and split |
| `fingerprints.json` | SHA-256 of `Appraisal.zip` and of every converted split file, plus the conversion counts |
| `conversion_report_<layer>.json` | what `scripts/prepare_socc.py` found, kept and dropped |

{_md_table(["layer", "split", "comments", "with spans", "spans", "label counts"], rows, ["---", "---", "---:", "---:", "---:", "---"])}

Both layers use the **same** 834 / 104 / 105 comment split (seed 13, ratios 0.8 / 0.1 / 0.1, `appraisal-ner split`).
Graduation is nested inside Attitude in SOCC; the repository requires flat spans, so each layer is converted and trained separately
(overlapping spans within a layer: the longer one is kept; 10.0 % of Attitude and 7.0 % of Graduation spans are dropped).

## Rebuild and verify

```bash
git clone {GITHUB} && cd T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances && pip install -e ".[train,analysis]"
python scripts/prepare_socc.py --input Appraisal.zip --layer attitude --output data/raw/attitude.jsonl
appraisal-ner split --input data/raw/attitude.jsonl --out-dir data/processed/attitude --seed 13 --ratios 0.8 0.1 0.1
sha256sum data/processed/attitude/*.jsonl   # compare with fingerprints.json
```

The input archive is the zipped `Annotated/Appraisal` folder of SOCC: 13,969,306 bytes, SHA-256
`19e504f32d398e98ea43b2cd3fa947f0a3f5a5bf18467f95455ce40f7da6f171`.

```python
from datasets import load_dataset
ids = load_dataset("{HUB_USER}/{SPLITS_REPO}", "attitude")   # DatasetDict with train / validation / test
```

## Annotation and its limits

Two annotators curated Appraisal annotations in WebAnno. In the corpus paper, raw agreement was about 81 % for Attitude type
and 41 to 45 % for Graduation, and Graduation is rare (62 % of comments have none). Engagement (`contract`, `expand`) is not annotated.
See the [dataset card in the repository]({GITHUB}/blob/main/docs/dataset_card.md) for the full discussion.

## Licence and citation

CC BY-NC-SA 4.0 (inherited from SOCC). Cite the corpus (Kolhatkar, Wu, Cavasso, Francis, Shukla and Taboada, 2020,
*Corpus Pragmatics* 4(2)) and the study repository.
"""
    return "---\n" + yaml.safe_dump(fm, sort_keys=False, allow_unicode=True) + "---\n\n" + body


def write_cards(results: Path, release: Path, out: Path) -> None:
    """Write ``hub/``: card, figures and manifest revision per model, plus the split-ids dataset."""
    rel = Release(release)
    shared = {"figH1_replication.png": "replication.png", "figH2_training_dynamics.png": "replication_training_dynamics.png",
              "figH3_resource_profile.png": "resource_profile.png"}
    shutil.rmtree(out, ignore_errors=True)
    for layer, system in MODELS:
        name = repo_name(layer, system)
        dest = out / "models" / name
        (dest / "figures").mkdir(parents=True)
        for src, dst in shared.items():
            shutil.copy2(release / "analysis" / "figures" / src, dest / "figures" / dst)
        per_model_figures(release, layer, system, dest / "figures")
        (dest / "README.md").write_text(model_card(layer, system, {"rel": rel}), encoding="utf-8")
        # manifest revision: same entries, plus the card and figures; the first manifest is kept by hash
        old_path = rel.model(layer, system) / "MANIFEST.json"
        man = read_json(old_path)
        man["revision"] = 2
        man["previous_manifest_sha256"] = sha256_file(old_path)
        man["revision_note"] = "model card regenerated and figures added by scripts/hf_release.py cards"
        for f in [dest / "README.md", *sorted((dest / "figures").iterdir())]:
            rel_path = f.relative_to(dest).as_posix()
            man["files"][rel_path] = {"bytes": f.stat().st_size, "sha256": sha256_file(f)}
        write_json(dest / "MANIFEST.json", man)
    # dataset repository with ids and fingerprints only
    dd = out / "datasets" / SPLITS_REPO
    stats, fp = {}, {"archive": {"file": "Appraisal.zip", "bytes": 13969306,
                                 "sha256": "19e504f32d398e98ea43b2cd3fa947f0a3f5a5bf18467f95455ce40f7da6f171"}}
    for layer in LAYERS:
        ids = defaultdict(list)
        for r in read_csv(results / layer / "data" / "split_ids.csv"):
            ids[r["split"]].append(r["id"])
        for split, lst in ids.items():
            write_csv(dd / layer / f"{split}.csv", ["id"], [[i] for i in lst])
        stats[layer] = read_json(release / "layers" / layer / "provenance" / "dataset_statistics.json")
        fp[layer] = {"processed_sha256": {sp: stats[layer][sp]["sha256"] for sp in ("train", "validation", "test")}}
        shutil.copy2(release / "layers" / layer / "provenance" / "conversion_report.json", dd / f"conversion_report_{layer}.json")
    for layer in LAYERS:
        for sp in stats[layer]:
            stats[layer][sp].pop("sha256", None)
    write_json(dd / "statistics.json", stats)
    write_json(dd / "fingerprints.json", fp)
    (dd / "README.md").write_text(dataset_card(release, results), encoding="utf-8")
    print(f"wrote {out}")


# --------------------------------------------------------------------------- Hub check


def check_hub(api, download, user: str = HUB_USER) -> list[dict]:
    """Compare the live Hub repositories with the manifests they carry.

    ``api`` needs ``model_info(repo, files_metadata=True)`` and ``dataset_info(repo)`` as in
    ``huggingface_hub.HfApi``; ``download(repo, filename)`` returns a local path of that file.
    Public repositories need no token. Returns one row per check: ``repo, check, ok, detail``.
    """
    rows: list[dict] = []

    def add(repo: str, check: str, ok: bool, detail: str = "") -> None:
        rows.append({"repo": repo, "check": check, "ok": bool(ok), "detail": detail})

    for layer, system in MODELS:
        repo = f"{user}/{repo_name(layer, system)}"
        try:
            info = api.model_info(repo, files_metadata=True)
        except Exception as exc:  # network, 404, private repo without token
            add(repo, "repository reachable", False, f"{type(exc).__name__}: {exc}"[:160])
            continue
        remote = {sib.rfilename: sib for sib in info.siblings}
        manifest = read_json(Path(download(repo, "MANIFEST.json")))
        add(repo, "manifest is revision 2", manifest.get("revision") == 2, f"revision={manifest.get('revision')}")
        missing = sorted(f for f in manifest["files"] if f != "MANIFEST.json" and f not in remote)
        add(repo, "every manifest file exists on the Hub", not missing, ", ".join(missing[:5]))
        wrong_size = sorted(f for f, m in manifest["files"].items() if f in remote and f != "MANIFEST.json"
                            and remote[f].size is not None and remote[f].size != m["bytes"])
        add(repo, "file sizes equal the manifest", not wrong_size, ", ".join(wrong_size[:5]))
        lfs_bad = sorted(f for f, m in manifest["files"].items()
                         if f in remote and getattr(remote[f], "lfs", None) and remote[f].lfs["sha256"] != m["sha256"])
        n_lfs = sum(1 for f in manifest["files"] if f in remote and getattr(remote[f], "lfs", None))
        add(repo, f"LFS files carry the manifest SHA-256 ({n_lfs} files)", not lfs_bad and n_lfs > 0, ", ".join(lfs_bad[:5]))
        card_path = Path(download(repo, "README.md"))
        card = card_path.read_text(encoding="utf-8")
        add(repo, "card hash equals the manifest", sha256_file(card_path) == manifest["files"].get("README.md", {}).get("sha256"))
        add(repo, "card is the generated one", "## Reproducibility across training runs" in card
            and "text2text-generation\npipeline" not in card and "pipeline_tag: text2text-generation" not in card)
        add(repo, "figures present", all(f"figures/{n}" in remote for n in ("per_label_scores.png", "label_confusion.png",
                                                                          "replication.png", "resource_profile.png")))
    ds = f"{user}/{SPLITS_REPO}"
    try:
        dinfo = api.dataset_info(ds)
        files = {sib.rfilename for sib in dinfo.siblings}
        need = {f"{layer}/{split}.csv" for layer in LAYERS for split in ("train", "validation", "test")} | {
            "README.md", "statistics.json", "fingerprints.json"}
        add(ds, "dataset files present", need <= files, ", ".join(sorted(need - files)[:5]))
    except Exception as exc:
        add(ds, "dataset repository reachable", False, f"{type(exc).__name__}: {exc}"[:160])
    return rows



def write_results_manifest(results: Path) -> int:
    """Rewrite ``results/MANIFEST.csv``: size and SHA-256 of every file below ``results`` except itself."""
    rows = [[p.relative_to(results).as_posix(), p.stat().st_size, sha256_file(p)]
            for p in sorted(results.rglob("*"), key=lambda q: q.relative_to(results).as_posix())
            if p.is_file() and p.name != "MANIFEST.csv" and "__pycache__" not in p.parts]
    write_csv(results / "MANIFEST.csv", ["path", "bytes", "sha256"], rows)
    return len(rows)


# --------------------------------------------------------------------------- command line


def _paths(args) -> tuple[Path, Path]:
    results = Path(args.results_root)
    return results, Path(args.release_root) if args.release_root else results / "hf_release"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default=str(ROOT / "results"))
    ap.add_argument("--release-root", default=None, help="default: <results-root>/hf_release")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest", help="unpack the two *_metadata.zip archives")
    p.add_argument("--zip", action="append", required=True, type=Path)
    p = sub.add_parser("verify", help="re-hash the mirrored release files")
    p.add_argument("--weights-dir", type=Path, default=None,
                   help="directory with <repo>/model.safetensors etc. (e.g. a local clone of the Hub repos)")
    p = sub.add_parser("analyze", help="tables and figures of the release analysis")
    p.add_argument("--data-root", default=str(ROOT / "data" / "processed"))
    p.add_argument("--bootstrap", type=int, default=2000)
    sub.add_parser("check-hub", help="compare the live Hub repositories with their manifests (needs network, no token)")
    sub.add_parser("manifest", help="rewrite results/MANIFEST.csv (size and SHA-256 of every results file)")
    sub.add_parser("cards", help="generate the Hub cards, figures and manifest revisions")
    args = ap.parse_args(argv)
    results, release = _paths(args)

    if args.cmd == "ingest":
        rep = ingest(args.zip, release)
        for name, info in rep["models"].items():
            print(f"{name}: {info['verified_in_archive']}/{info['files_in_manifest']} manifest files verified "
                  f"(not in archive: {', '.join(info['not_in_archive']) or '-'})")
        return 0
    if args.cmd == "verify":
        bad = 0
        for layer, system in MODELS:
            rows = verify_folder(release / "models" / repo_name(layer, system), args.weights_dir)
            counts = defaultdict(int)
            for r in rows:
                counts[r["status"]] += 1
            bad += counts["size-mismatch"] + counts["hash-mismatch"]
            print(f"{repo_name(layer, system)}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        return 1 if bad else 0
    if args.cmd == "analyze":
        res = analyze(Path(args.data_root), results, release, release / "analysis", args.bootstrap)
        make_figures(res, release / "analysis")
        print("wrote", ", ".join(sorted(res["tables"])))
        return 0
    if args.cmd == "check-hub":
        from huggingface_hub import HfApi, hf_hub_download

        rows = check_hub(HfApi(), lambda repo, name: hf_hub_download(repo, name, force_download=True))
        for r in rows:
            print(f"{'ok  ' if r['ok'] else 'FAIL'} {r['repo']}: {r['check']}" + (f" ({r['detail']})" if r["detail"] else ""))
        return 0 if all(r["ok"] for r in rows) else 1
    if args.cmd == "manifest":
        print(f"{write_results_manifest(results)} files listed")
        return 0
    if args.cmd == "cards":
        write_cards(results, release, ROOT / "hub")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
