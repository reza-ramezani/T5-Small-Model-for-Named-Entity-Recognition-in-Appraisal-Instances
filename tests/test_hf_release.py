"""Tests for scripts/hf_release.py (ingest, verification, log parsing, cards)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("hf_release", ROOT / "scripts" / "hf_release.py")
hf = importlib.util.module_from_spec(_spec)
sys.modules["hf_release"] = hf
_spec.loader.exec_module(hf)

RELEASE = ROOT / "results" / "hf_release"
needs_release = pytest.mark.skipif(not (RELEASE / "models").exists(), reason="release metadata not present")


def _write_safetensors(path: Path, shapes: dict[str, list[int]]) -> None:
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, shape in shapes.items():
        n = 4
        for d in shape:
            n *= d
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + n]}
        offset += n
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0" * offset)


def test_safetensors_parameter_count(tmp_path):
    f = tmp_path / "m.safetensors"
    _write_safetensors(f, {"a": [3, 4], "b": [5], "c": []})
    assert hf.safetensors_parameters(f) == 3 * 4 + 5 + 1


def test_safe_extract_rejects_zip_slip(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="unsafe path"):
        hf.safe_extract(z, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def _make_folder(root: Path, files: dict[str, bytes], *, extra_manifest: dict | None = None) -> Path:
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    manifest = {rel: {"bytes": len(d), "sha256": hashlib.sha256(d).hexdigest()} for rel, d in files.items()}
    manifest.update(extra_manifest or {})
    (root / "MANIFEST.json").write_text(json.dumps({"files": manifest, "parameters": 1}))
    return root


def test_verify_folder_statuses(tmp_path):
    folder = _make_folder(tmp_path / "m", {"a.dat": b"alpha", "sub/b.dat": b"beta"},
                          extra_manifest={"model.safetensors": {"bytes": 3, "sha256": hashlib.sha256(b"xyz").hexdigest()}})
    status = {r["file"]: r["status"] for r in hf.verify_folder(folder)}
    assert status == {"a.dat": "ok", "sub/b.dat": "ok", "model.safetensors": "missing"}
    (folder / "a.dat").write_bytes(b"ALPHA")  # same size, different content
    (folder / "sub" / "b.dat").write_bytes(b"be")  # different size
    status = {r["file"]: r["status"] for r in hf.verify_folder(folder)}
    assert status["a.dat"] == "hash-mismatch" and status["sub/b.dat"] == "size-mismatch"
    weights = tmp_path / "w"
    (weights / "model.safetensors").parent.mkdir()
    (weights / "model.safetensors").write_bytes(b"xyz")
    assert {r["file"]: r["status"] for r in hf.verify_folder(folder, weights)}["model.safetensors"] == "ok"


def test_verify_folder_accepts_lf_converted_text_but_not_binary(tmp_path):
    """Text files written with CRLF and normalised to LF by git still verify; changed content does not."""
    crlf = b"a,b\r\n1,2\r\n"
    folder = _make_folder(tmp_path / "m", {"t.csv": crlf, "w.bin": b"\r\n\x00"})
    (folder / "t.csv").write_bytes(crlf.replace(b"\r\n", b"\n"))  # what git stores
    status = {r["file"]: r["status"] for r in hf.verify_folder(folder)}
    assert status == {"t.csv": "ok", "w.bin": "ok"}
    (folder / "t.csv").write_bytes(b"a,b\n1,3\n")
    (folder / "w.bin").write_bytes(b"\n\x00")  # binary files are never normalised
    status = {r["file"]: r["status"] for r in hf.verify_folder(folder)}
    assert status == {"t.csv": "hash-mismatch", "w.bin": "size-mismatch"}


LOG = """\
$ /usr/bin/python3 -m appraisal_ner.cli train --config /w/provenance/config_as_run_t5-small.yaml
WARNING appraisal_ner.models.t5: truncated 47 source and 16 target sequences (max 256)
{'eval_loss': 0.84, 'eval_runtime': 3.1, 'epoch': 1.0}
{'eval_loss': 0.70, 'eval_runtime': 3.0, 'epoch': 2.0}
WARNING appraisal_ner.models.t5: truncated 5 source and 4 target sequences (max 256)
$ /usr/bin/python3 -m appraisal_ner.cli predict --config /w/provenance/config_as_run_t5-small.yaml --split test --output /w/outputs/t5-small/predictions_test.jsonl
INFO appraisal_ner.models.t5: generated spans for 105 documents (16 unalignable strings, 0 unknown labels dropped)
$ /usr/bin/python3 -m appraisal_ner.cli evaluate --gold /w/test.jsonl --pred /w/outputs/t5-small/predictions_test.jsonl --out-dir /w/outputs/t5-small/eval/test --bootstrap 1000 --seed 13
| **micro** | 0.281 | 0.230 | 0.253 | 621 |
| **micro** | 0.399 | 0.327 | 0.359 | 621 |
| **micro** | 0.395 | 0.324 | 0.356 | 621 |
Micro-F1 95% bootstrap CI: exact [0.210, 0.298], partial [0.315, 0.406]
$ /usr/bin/python3 -m appraisal_ner.cli predict --config /w/provenance/config_as_run_t5-small.yaml --split test --output /w/outputs/t5-small/predictions_test.rerun.jsonl
INFO appraisal_ner.models.t5: generated spans for 105 documents (99 unalignable strings, 0 unknown labels dropped)
$ /usr/bin/python3 -m appraisal_ner.cli predict --config /w/provenance/roundtrip_t5-small.yaml --split test --output /w/roundtrip/t5-small/predictions_test.jsonl
INFO appraisal_ner.models.t5: generated spans for 105 documents (77 unalignable strings, 0 unknown labels dropped)
$ /usr/bin/python3 -m appraisal_ner.cli train --config /w/provenance/config_as_run_t5-small.yaml
{'eval_loss': 0.85, 'eval_runtime': 3.1, 'epoch': 1.0}
$ /usr/bin/python3 -m appraisal_ner.cli train --config /w/provenance/config_as_run_bert-base.yaml
{'eval_loss': 1.04, 'eval_runtime': 1.1, 'epoch': 1.0}
"""


def test_parse_pipeline_log_separates_runs_and_ignores_repeats():
    runs = hf.parse_pipeline_log(LOG, "attitude")
    assert [(r.system, r.index) for r in runs] == [("t5-small", 1), ("t5-small", 2), ("bert-base", 1)]
    first = runs[0]
    assert first.eval_loss == [(1.0, 0.84), (2.0, 0.70)] and first.best_epoch == 2.0
    assert first.truncated == {"train": (47, 16), "validation": (5, 4)}
    assert first.unaligned == {"test": 16}  # the determinism re-prediction (99) and round trip (77) are not counted
    assert first.test["exact"] == (0.281, 0.230, 0.253) and first.test["boundary_only"] == (0.395, 0.324, 0.356)
    assert first.test_ci["exact"] == (0.210, 0.298) and first.test_support == 621
    assert runs[1].eval_loss == [(1.0, 0.85)] and runs[1].test == {}


def test_parse_events_reports_failed_and_complete_attempts(tmp_path):
    ev = [
        {"event": "layer_start", "ts": "t0"}, {"event": "stage_failed", "ts": "t1", "stage": "data", "error": "boom"},
        {"event": "layer_start", "ts": "t2"}, {"event": "stage_done", "ts": "t3", "stage": "t5-small: train", "seconds": 12.5},
        {"event": "layer_done", "ts": "t4"},
    ]
    p = tmp_path / "e.jsonl"
    p.write_text("\n".join(json.dumps(e) for e in ev))
    out = hf.parse_events(p)
    assert len(out["attempts"]) == 2 and out["attempts"][0]["error"] == "boom"
    assert [a["stage_seconds"] for a in out["complete_runs"]] == [{"t5-small: train": 12.5}]


def test_ingest_mirrors_metadata_and_refuses_tampered_files(tmp_path):
    def build(tamper: bool) -> Path:
        top = tmp_path / ("t" if tamper else "g") / "attitude_metadata"
        for sub in ("provenance", "logs"):
            (top / sub).mkdir(parents=True)
            (top / sub / "x.json").write_text("{}")
        for system in hf.SYSTEMS:
            folder = top / "hf" / hf.repo_name("attitude", system)
            _make_folder(folder, {"README.md": b"card", "tokenizer.json": b"tok", "eval/test/metrics.json": b"{}"})
            if tamper:
                (folder / "eval" / "test" / "metrics.json").write_bytes(b"{ }")
        z = tmp_path / ("bad.zip" if tamper else "good.zip")
        with zipfile.ZipFile(z, "w") as zf:
            for f in top.parent.rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(top.parent))
        return z

    out = tmp_path / "release"
    report = hf.ingest([build(False)], out)
    name = hf.repo_name("attitude", "t5-small")
    assert (out / "models" / name / "eval" / "test" / "metrics.json").exists()
    assert not (out / "models" / name / "README.md").exists()  # card is regenerated, not mirrored
    assert not (out / "models" / name / "tokenizer.json").exists()
    assert report["models"][name]["verified_in_archive"] == 3
    with pytest.raises(ValueError, match="differ from MANIFEST"):
        hf.ingest([build(True)], tmp_path / "release2")


# ---- checks on the stored release (skipped when the metadata is not in the checkout)


@needs_release
def test_mirrored_release_matches_manifests():
    for layer, system in hf.MODELS:
        rows = hf.verify_folder(RELEASE / "models" / hf.repo_name(layer, system))
        assert not [r for r in rows if r["status"] in ("size-mismatch", "hash-mismatch")]
        assert sum(r["status"] == "ok" for r in rows) >= 25


@needs_release
def test_every_packaging_check_passed_and_roundtrip_is_identical():
    for layer, system in hf.MODELS:
        base = RELEASE / "models" / hf.repo_name(layer, system) / "provenance"
        assert all(c["ok"] for c in json.loads((base / "checks.json").read_text()))
        assert json.loads((base / "package_roundtrip.json").read_text())["identical"] is True


@needs_release
def test_parsed_log_runs_agree_with_stored_metrics():
    """The last parsed run of each system is the released one; its parsed scores must equal metrics.json (to 3 decimals)."""
    rel = hf.Release(RELEASE)
    for layer in hf.LAYERS:
        runs = {}
        for r in rel.layer_runs(layer):
            runs[r.system] = r  # later runs overwrite earlier ones
        for system, run in runs.items():
            stored = rel.metrics(layer, system)["scores"]
            for view in ("exact", "partial", "boundary_only"):
                assert run.test[view][2] == pytest.approx(stored[view]["micro"]["f1"], abs=6e-4)
            assert run.best_epoch == rel.training_summary(layer, system)["best_epoch"]


@needs_release
def test_model_cards_render_from_stored_data():
    import yaml

    rel = hf.Release(RELEASE)
    if not (RELEASE / "analysis" / "tables" / "H07_resource_profile.csv").exists():
        pytest.skip("analysis tables not generated")
    for layer, system in hf.MODELS:
        card = hf.model_card(layer, system, {"rel": rel})
        front = yaml.safe_load(card.split("---")[1])
        stored = rel.metrics(layer, system)["scores"]["exact"]["micro"]["f1"]
        reported = front["model-index"][0]["results"][0]["metrics"][0]["value"]
        assert reported == pytest.approx(stored, abs=5e-5)
        assert front["license"] == "cc-by-nc-sa-4.0" and front["inference"] is False
        assert front["pipeline_tag"] in {"text-generation", "token-classification"}
        assert "<your-hub-username>" not in card and "{" not in card.split("```bibtex")[0].replace("{folder}", "")


def test_run_labels_and_repo_names():
    assert hf.repo_name("graduation", "bert-base") == "appraisal-bert-base-graduation"
    assert len(hf.MODELS) == 4 and set(hf.LABELS) == set(hf.LAYERS)


@pytest.mark.skipif(not (ROOT / "results" / "MANIFEST.csv").exists(), reason="no results manifest")
def test_results_manifest_matches_the_files():
    """results/MANIFEST.csv must list every results file with its current size and SHA-256."""
    results = ROOT / "results"
    listed = {r["path"]: r for r in hf.read_csv(results / "MANIFEST.csv")}
    on_disk = {
        p.relative_to(results).as_posix()
        for p in results.rglob("*")
        if p.is_file() and p.name != "MANIFEST.csv" and "__pycache__" not in p.parts
    }
    assert on_disk == set(listed), sorted(on_disk ^ set(listed))[:5]
    bad = [
        path
        for path, row in listed.items()
        if (results / path).stat().st_size != int(row["bytes"])
        or hf.sha256_file(results / path) != row["sha256"]
    ]
    assert not bad, bad[:5]


class _Sib:
    def __init__(self, name, size, sha=None):
        self.rfilename, self.size = name, size
        self.lfs = {"sha256": sha, "size": size} if sha else None


def _fake_hub(tmp_path, *, revision=2, weights_sha=None, card_text="## Reproducibility across training runs\n"):
    files = {n: b"x" for n in ("per_label_scores.png", "label_confusion.png", "replication.png", "resource_profile.png")}
    manifest_files = {f"figures/{n}": {"bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()} for n in files}
    card = card_text.encode()
    manifest_files["README.md"] = {"bytes": len(card), "sha256": hashlib.sha256(card).hexdigest()}
    manifest_files["model.safetensors"] = {"bytes": 9, "sha256": "ab" * 32}
    manifest = {"revision": revision, "files": manifest_files}
    local = {"MANIFEST.json": json.dumps(manifest).encode(), "README.md": card}
    sibs = [_Sib(f"figures/{n}", 1) for n in files] + [_Sib("README.md", len(card)), _Sib("MANIFEST.json", 10),
                                                         _Sib("model.safetensors", 9, weights_sha or "ab" * 32)]

    class Api:
        def model_info(self, repo, files_metadata=False):
            return type("I", (), {"siblings": sibs})

        def dataset_info(self, repo):
            names = [f"{layer}/{s}.csv" for layer in hf.LAYERS for s in ("train", "validation", "test")]
            names += ["README.md", "statistics.json", "fingerprints.json"]
            return type("I", (), {"siblings": [_Sib(n, 1) for n in names]})

    def download(repo, name):
        p = tmp_path / (repo.replace("/", "_") + "_" + name)
        p.write_bytes(local[name])
        return str(p)

    return Api(), download


def test_check_hub_passes_on_a_consistent_hub(tmp_path):
    rows = hf.check_hub(*_fake_hub(tmp_path))
    assert rows and all(r["ok"] for r in rows), [r for r in rows if not r["ok"]]


def test_check_hub_detects_stale_card_wrong_weights_and_old_manifest(tmp_path):
    rows = hf.check_hub(*_fake_hub(tmp_path, revision=1, weights_sha="cd" * 32, card_text="old card"))
    failed = {r["check"] for r in rows if not r["ok"]}
    assert "manifest is revision 2" in failed and "card is the generated one" in failed
    assert any(c.startswith("LFS files carry") for c in failed)


def test_check_hub_reports_unreachable_repositories(tmp_path):
    class Down:
        def model_info(self, *a, **k):
            raise ConnectionError("offline")

        def dataset_info(self, *a, **k):
            raise ConnectionError("offline")

    rows = hf.check_hub(Down(), lambda *a: "")
    assert rows and not any(r["ok"] for r in rows)
