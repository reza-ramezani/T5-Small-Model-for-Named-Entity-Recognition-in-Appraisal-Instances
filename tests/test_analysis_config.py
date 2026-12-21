import pytest

from appraisal_ner.analysis import ErrorType, classify_errors, render_markdown, summarize
from appraisal_ner.config import Config, ConfigError
from appraisal_ner.data import (
    DataError,
    Example,
    Span,
    read_jsonl,
    split_examples,
    validate_examples,
    write_jsonl,
)


def test_error_taxonomy():
    ex = Example(
        "d1",
        "x" * 100,
        [
            Span(0, 10, "judgement"),  # predicted with wrong label, same system -> within
            Span(20, 30, "affect"),  # predicted as force -> across systems
            Span(40, 50, "force"),  # right label, shifted boundary -> boundary
            Span(60, 70, "expand"),  # nothing predicted -> missed
            Span(80, 90, "contract"),  # exact -> correct
        ],
    )
    pred = [
        Span(0, 10, "appreciation"),
        Span(20, 30, "force"),
        Span(42, 52, "force"),
        Span(80, 90, "contract"),
        Span(95, 99, "affect"),  # spurious
    ]
    summary = summarize(classify_errors([ex], [pred]))
    assert summary[ErrorType.LABEL_WITHIN_SYSTEM.value] == 1
    assert summary[ErrorType.LABEL_ACROSS_SYSTEM.value] == 1
    assert summary[ErrorType.BOUNDARY.value] == 1
    assert summary[ErrorType.MISSED.value] == 1
    assert summary[ErrorType.CORRECT.value] == 1
    assert summary[ErrorType.SPURIOUS.value] == 1


def test_markdown_report_renders():
    ex = Example("d1", "a brutal verdict", [Span(2, 8, "judgement")])
    md = render_markdown(classify_errors([ex], [[]]), [ex])
    assert "missed" in md and "**[brutal]**" in md


def test_validation_flags_problems():
    ex = Example("a", "hello world", [Span(0, 7, "x"), Span(5, 11, "y"), Span(8, 99, "x")])
    issues = validate_examples([ex, Example("a", "dup", [])], labels={"x"})
    text = " ".join(issues)
    assert "overlapping" in text and "out of bounds" in text
    assert "unknown label" in text and "duplicate id" in text


def test_jsonl_roundtrip_and_errors(tmp_path):
    ex = [Example("1", "héllo wörld", [Span(0, 5, "affect")])]
    path = tmp_path / "d.jsonl"
    write_jsonl(path, ex)
    assert read_jsonl(path) == ex
    path.write_text('{"id": 1}\n', encoding="utf-8")
    with pytest.raises(DataError):
        read_jsonl(path)


def test_split_is_deterministic_and_partitions():
    data = [Example(str(i), "t", []) for i in range(50)]
    a = split_examples(data, seed=3)
    b = split_examples(data, seed=3)
    assert [[e.id for e in part] for part in a] == [[e.id for e in part] for part in b]
    assert sum(len(p) for p in a) == 50
    assert len({e.id for part in a for e in part}) == 50


def test_config_rejects_unknown_keys_and_bad_values():
    with pytest.raises(ConfigError):
        Config.from_dict({"modle": {}})
    with pytest.raises(ConfigError):
        Config.from_dict({"model": {"nmae": "t5-small"}})
    with pytest.raises(ConfigError):
        Config.from_dict({"approach": "crf"})
    assert Config.from_dict({"approach": "bert"}).approach == "bert"
