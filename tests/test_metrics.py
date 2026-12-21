import pytest

from appraisal_ner.data import Span
from appraisal_ner.metrics import (
    NONE,
    bootstrap_micro_f1,
    evaluate_all,
    evaluate_spans,
    label_confusion,
    match_spans,
    prf,
)

G = Span(0, 5, "affect")


def test_prf_handles_zero_division():
    assert prf(0, 0, 0).f1 == 0.0
    assert prf(2, 0, 2).recall == 0.5


def test_perfect_prediction():
    s = evaluate_spans([[G, Span(10, 14, "force")]], [[G, Span(10, 14, "force")]])
    assert s.micro.f1 == 1.0 and s.macro["f1"] == 1.0


def test_exact_vs_partial_boundary_error():
    gold, pred = [[Span(0, 10, "judgement")]], [[Span(0, 6, "judgement")]]
    assert evaluate_spans(gold, pred, min_iou=1.0).micro.f1 == 0.0
    assert evaluate_spans(gold, pred, min_iou=0.5).micro.f1 == 1.0  # IoU 0.6
    assert evaluate_spans(gold, pred, min_iou=0.7).micro.f1 == 0.0


def test_wrong_label_counts_as_fp_and_fn_but_not_boundary_only():
    gold, pred = [[Span(0, 5, "judgement")]], [[Span(0, 5, "appreciation")]]
    exact = evaluate_all(gold, pred)
    assert exact["exact"].micro.f1 == 0.0
    assert exact["boundary_only"].micro.f1 == 1.0


def test_one_to_one_matching_never_double_counts():
    gold = [Span(0, 10, "force")]
    pred = [Span(0, 10, "force"), Span(0, 9, "force")]
    pairs, fn, fp = match_spans(gold, pred, min_iou=0.5)
    assert pairs == [(0, 0)] and fn == [] and fp == [1]


def test_per_label_scores():
    gold = [[Span(0, 3, "affect"), Span(5, 8, "force")]]
    pred = [[Span(0, 3, "affect")]]
    s = evaluate_spans(gold, pred)
    assert s.per_label["affect"].f1 == 1.0
    assert s.per_label["force"].recall == 0.0
    assert s.macro["f1"] == 0.5


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate_spans([[G]], [])


def test_label_confusion_includes_missed_and_spurious():
    gold = [[Span(0, 5, "judgement"), Span(10, 14, "force")]]
    pred = [[Span(0, 5, "appreciation"), Span(20, 25, "affect")]]
    conf = label_confusion(gold, pred)
    assert conf[("judgement", "appreciation")] == 1
    assert conf[("force", NONE)] == 1
    assert conf[(NONE, "affect")] == 1


def test_bootstrap_ci_brackets_point_estimate_and_is_deterministic():
    gold = [[Span(0, 3, "affect")]] * 10 + [[Span(0, 3, "force")]] * 10
    pred = [[Span(0, 3, "affect")]] * 10 + [[]] * 10
    lo, hi = bootstrap_micro_f1(gold, pred, n_resamples=200, seed=1)
    point = evaluate_spans(gold, pred).micro.f1
    assert lo <= point <= hi
    assert (lo, hi) == bootstrap_micro_f1(gold, pred, n_resamples=200, seed=1)
