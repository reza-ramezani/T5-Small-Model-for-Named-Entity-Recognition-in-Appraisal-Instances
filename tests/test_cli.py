import json
from pathlib import Path

from appraisal_ner.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "sample.jsonl"


def test_validate_sample_data(capsys):
    assert main(["validate", "--data", str(SAMPLE)]) == 0
    assert "OK" in capsys.readouterr().out


def test_split_then_perfect_evaluation(tmp_path, capsys):
    assert main(["split", "--input", str(SAMPLE), "--out-dir", str(tmp_path), "--seed", "1"]) == 0
    gold = tmp_path / "train.jsonl"  # evaluating gold against itself must give F1 = 1
    out = tmp_path / "eval"
    assert main(["evaluate", "--gold", str(gold), "--pred", str(gold), "--out-dir", str(out),
                 "--bootstrap", "50"]) == 0
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["scores"]["exact"]["micro"]["f1"] == 1.0
    assert (out / "report.md").exists() and (out / "confusion.csv").exists()
    assert main(["analyze", "--gold", str(gold), "--pred", str(gold), "--out-dir", str(out)]) == 0
    assert (out / "error_analysis.md").exists()


def test_missing_predictions_is_a_clean_error(tmp_path, capsys):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert main(["evaluate", "--gold", str(SAMPLE), "--pred", str(empty)]) == 2
    assert "no prediction" in capsys.readouterr().err
