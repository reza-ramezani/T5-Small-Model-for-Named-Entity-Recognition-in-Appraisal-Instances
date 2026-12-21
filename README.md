# appraisal-ner

[![CI](https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances/actions/workflows/ci.yml/badge.svg)](https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances/actions)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Span extraction of **Appraisal Theory** categories (Martin & White, 2005) as a text-to-text
task: a fine-tuned **T5** model is compared against a **BERT token-classification** baseline
and a **retrieval-augmented few-shot LLM** baseline, under one shared, span-level evaluation
protocol with bootstrap confidence intervals and an Appraisal-aware error taxonomy.

## Why this repository exists

Appraisal analysis (how speakers evaluate people, things and propositions) is normally done
by hand. Treating it as span extraction raises concrete methodological questions that this
code makes testable:

1. Does generating `label = span` strings (T5) beat BIO tagging (BERT) on small, interpretive
   annotation sets, and how do both compare with in-context learning?
2. Are errors random, or do they concentrate where Appraisal Theory predicts they should
   (e.g. *judgement* vs. *appreciation*, which hinge on whether the target is a person's
   behaviour or a thing)? The error taxonomy separates label confusions **within** an
   Appraisal system from those **across** systems.
3. How much of the difficulty is *finding* the evaluative span versus *labelling* it?
   Boundary-only scores separate the two.

## Task and data format

Input and output are JSONL, one document per line, with character offsets
(`text[start:end]`) and flat, non-overlapping spans:

```json
{"id": "s1", "text": "The committee's decision was reckless and deeply unfair.",
 "spans": [{"start": 29, "end": 37, "label": "judgement"},
           {"start": 42, "end": 48, "label": "force"},
           {"start": 49, "end": 55, "label": "judgement"}]}
```

The label set is read from the data (see `docs/dataset_card.md`). `data/sample/sample.jsonl`
is a tiny synthetic file for smoke tests only; it is **not** the research dataset.

## Installation

```bash
git clone https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances && cd appraisal-ner
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train,dev]"      # core + PyTorch/Transformers + test tools
# pip install -e ".[dev]"          # evaluation/analysis only (no GPU stack needed)
```

## Quickstart

```bash
appraisal-ner validate --data data/raw/appraisal.jsonl
appraisal-ner split    --input data/raw/appraisal.jsonl --out-dir data/processed --seed 13

appraisal-ner train    --config configs/t5_small.yaml
appraisal-ner predict  --config configs/t5_small.yaml --split test
appraisal-ner evaluate --gold data/processed/test.jsonl \
                       --pred outputs/t5-small/predictions_test.jsonl --out-dir outputs/t5-small/eval
appraisal-ner analyze  --gold data/processed/test.jsonl \
                       --pred outputs/t5-small/predictions_test.jsonl --out-dir outputs/t5-small/eval
```

Baselines use the same commands with `configs/bert_baseline.yaml` and
`configs/llm_fewshot.yaml` (the LLM approach needs no `train` step).

## Method

| Component | Design |
|---|---|
| **T5** (`models/t5.py`) | Target string `label = span ; label = span` (or `none`). Generated strings are aligned left-to-right to character offsets; unalignable generations are dropped and counted. |
| **BERT** (`models/bert.py`) | BIO tagging over word-pieces via fast-tokenizer offsets; decoding merges tags back to character spans. |
| **LLM few-shot** (`models/llm.py`) | `k` TF-IDF-nearest training documents as demonstrations; JSON answers parsed defensively. |

All three emit character spans, so every system is scored by identical code.

### Evaluation (`metrics.py`)

- **Exact:** boundaries and label must match.
- **Partial:** label must match and character IoU >= 0.5 (configurable).
- **Boundary-only:** exact boundaries, labels ignored.
- Spans are matched **one-to-one** (greedy by IoU), so a prediction can never be credited twice.
- Micro, macro and per-label P/R/F1, plus a **document-level bootstrap** 95% CI for micro-F1.
- A gold-by-predicted **label confusion matrix** (`confusion.csv`) with `<none>` for missed and
  spurious spans.

### Error analysis (`analysis.py`)

Every span receives one type: `correct`, `boundary_error`, `label_confusion_within_system`,
`label_confusion_across_systems`, `missed` or `spurious`. `error_analysis.md` lists counts,
the most frequent confusions and example sentences with context. The tool finds and counts
the cases; the linguistic interpretation of *why* they occur is the analytic step that
follows, and belongs in the write-up.

## Results

> Replace with numbers from your own runs. Do not report figures that
> `appraisal-ner evaluate` did not produce.

| System | Exact F1 | Partial F1 | Boundary-only F1 |
|---|---|---|---|
| T5-small (fine-tuned) | TBD | TBD | TBD |
| BERT-base (fine-tuned) | TBD | TBD | TBD |
| LLM few-shot (k=8) | TBD | TBD | TBD |

Report the seed(s), the split sizes and the confidence intervals alongside the table.

## Project layout

```
src/appraisal_ner/
  data.py        Span/Example, JSONL IO, validation, splitting
  linearize.py   seq2seq target format and span alignment
  metrics.py     matching, P/R/F1, bootstrap CI, confusion
  analysis.py    Appraisal-aware error taxonomy
  schema.py      Appraisal hierarchy and label glosses
  config.py      strict YAML configuration
  cli.py         `appraisal-ner` entry point
  models/        t5.py  bert.py  llm.py  bio.py (pure BIO conversion)
configs/         one YAML per system
docs/            dataset card, model card
tests/           unit tests (run without a GPU)
```

## Reproducibility

- All randomness is seeded from the config (`seed`); the data split is seeded separately.
- Every run is fully specified by one YAML file; unknown config keys are rejected.
- The test suite (`pytest`) covers parsing, alignment, metrics, BIO conversion, error
  classification and the CLI, and runs in CI without any model downloads.
- Record package versions with `pip freeze > outputs/<run>/requirements.lock`.

## Limitations

- Flat spans only: nested or overlapping Appraisal items are not represented.
- Appraisal annotation is interpretive; scores are bounded by annotator agreement.
- BERT truncates documents beyond `max_source_length` tokens (a warning reports the count).
- The LLM baseline depends on the chosen model and prompt; it is a reference point, not a
  tuned system.

## Citation and licence

See `CITATION.cff`. Released under the MIT licence.

Martin, J. R., & White, P. R. R. (2005). *The language of evaluation: Appraisal in English.*
Palgrave Macmillan.
