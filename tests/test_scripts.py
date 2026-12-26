"""Tests for the helper scripts in ``scripts/`` (loaded by path; ``scripts`` is not a package)."""

import importlib.util
import math
import sys
import zipfile
from pathlib import Path

import pytest

from appraisal_ner.data import Span
from appraisal_ner.metrics import bootstrap_micro_f1

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


cla = _load("cross_layer_analysis")
socc = _load("prepare_socc")


def test_holm_matches_hand_computation():
    assert cla.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert cla.holm([0.5]) == [0.5]


def test_spearman_handles_ties_and_sign():
    assert cla.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert cla.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert cla.ranks([5, 5, 1]) == [2.5, 2.5, 1.0]
    assert math.isnan(cla.spearman([1, 1, 1], [1, 2, 3]))


def test_wilson_interval_contains_estimate():
    lo, hi = cla.wilson(5, 20)
    assert lo < 0.25 < hi and 0 <= lo and hi <= 1
    assert cla.wilson(0, 0) == (0.0, 0.0)


def test_chi2_zero_for_independent_table():
    assert cla.chi2_stat([[10, 20], [20, 40]]) == pytest.approx(0.0)
    assert cla.chi2_stat([[30, 0], [0, 30]]) == pytest.approx(60.0)


def test_bootstrap_reproduces_repository_ci():
    gold = [[Span(0, 3, "a"), Span(5, 8, "b")], [Span(0, 2, "a")], [], [Span(1, 4, "b")]]
    pred = [[Span(0, 3, "a")], [Span(0, 2, "b")], [Span(2, 3, "a")], [Span(1, 4, "b")]]
    per_doc = [cla.total_vec(cla.doc_counts(g, p, 1.0)) for g, p in zip(gold, pred, strict=True)]
    ours = cla.percentile_ci(cla.bootstrap(per_doc, cla.f1_of, 200, seed=13))
    ref = bootstrap_micro_f1(gold, pred, min_iou=1.0, n_resamples=200, seed=13)
    assert ours == pytest.approx(ref)


def test_paired_pvalue_symmetric_and_bounded():
    assert cla.paired_pvalue([0.1] * 99) <= 0.05
    assert cla.paired_pvalue([-0.1, 0.1] * 50) == 1.0


def _tsv(words):
    text = " ".join(w[0] for w in words)
    lines = ["#FORMAT=WebAnno TSV 3.3", "", f"#Text={text}"]
    off = 0
    for i, (word, *cols) in enumerate(words, 1):
        lines.append("\t".join([f"1-{i}", f"{off}-{off + len(word)}", word, *cols]))
        off += len(word) + 1
    return "\n".join(lines) + "\n"


@pytest.fixture
def synthetic_socc(tmp_path):
    path = tmp_path / "socc.zip"
    c1 = _tsv([("It", "_", "_", "_", "_"), ("is", "_", "_", "_", "_"),
               ("very", "Appreciation[1]", "pos[1]", "Force[2]", "up[2]"),
               ("good", "Appreciation[1]", "pos[1]", "_", "_")])
    c2 = _tsv([("He", "Judgment", "neg", "_", "_"), ("lies", "_", "_", "_", "_")])
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("appraisal/curation/c1/CURATION_USER.tsv", c1)
        zf.writestr("appraisal/curation/c2/CURATION_USER.tsv", c2)
    return path


def test_layer_option_separates_layers(synthetic_socc):
    both, rep_both = socc.convert(synthetic_socc)
    att, rep_att = socc.convert(synthetic_socc, layer="attitude")
    grad, rep_grad = socc.convert(synthetic_socc, layer="graduation")
    assert rep_both["label_counts"].get("force") is None  # stacked Graduation is flattened away
    assert rep_both["spans_dropped"] == {"force_dropped_overlapping_appreciation": 1}
    assert rep_att["label_counts"] == {"appreciation": 1, "judgement": 1}
    assert rep_grad["label_counts"] == {"force": 1}
    assert [r["id"] for r in att] == [r["id"] for r in grad] == [r["id"] for r in both]
    assert rep_att["layer"] == "attitude" and rep_both["layer"] == "both"


def test_attitude_layer_equals_joint_conversion_with_attitude_priority(synthetic_socc):
    """The Attitude run was made with a joint conversion; its Attitude spans must be identical."""
    both, _ = socc.convert(synthetic_socc, priority=("attitude", "graduation"))
    att, _ = socc.convert(synthetic_socc, layer="attitude")
    attitude_labels = {"affect", "appreciation", "judgement"}
    for rb, ra in zip(both, att, strict=True):
        kept = [s for s in rb["spans"] if s["label"] in attitude_labels]
        assert kept == ra["spans"]


def test_layer_option_rejects_unknown_layer(synthetic_socc):
    with pytest.raises(ValueError):
        socc.convert(synthetic_socc, layer="engagement")
