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
is a tiny synthetic file for smoke tests only; it is **not** the research dataset. The research
data is the Appraisal layer of the SFU Opinion and Comments Corpus (SOCC), converted with
`scripts/prepare_socc.py` (see [Dataset and layers](#dataset-and-layers)).

## Installation

```bash
git clone https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances
cd T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train,dev]"      # core + PyTorch/Transformers + test tools
# pip install -e ".[dev]"          # evaluation only (no GPU stack needed)
# pip install -e ".[analysis,dev]" # cross-layer analysis script (adds numpy, matplotlib)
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

## Dataset and layers

The study uses the **SOCC Appraisal annotations** (Kolhatkar et al., 2020; 1,043 English news
comments; CC BY-NC-SA 4.0): Attitude (`affect`, `judgement`, `appreciation`) and Graduation
(`force`, `focus`). Engagement is not annotated. In SOCC every Graduation span is stacked inside
an Attitude span, but the code accepts flat spans only, so **each layer is converted, trained and
evaluated separately** on the same 1,043 documents and the same 834 / 104 / 105 split (seed 13);
`scripts/prepare_socc.py --layer attitude|graduation` selects the layer. Results of the two runs
are then compared and pooled by `scripts/cross_layer_analysis.py`. The corpus text is not
redistributed here (see `docs/dataset_card.md`).

## Results

Exact micro-F1 on the 105-document test set (95% document-level bootstrap CI), one seed, one
split. Full tables, statistics and figures: `results/`; interpretation and limitations:
[`docs/analysis_report.md`](docs/analysis_report.md).

| Layer | System | Exact F1 | Partial F1 (IoU >= 0.5) | Boundary-only F1 |
|---|---|---|---|---|
| Attitude (621 gold spans) | T5-small | **0.247** [0.208, 0.289] | **0.357** | 0.347 |
| | BERT-base | 0.151 [0.126, 0.175] | 0.273 | 0.183 |
| | LLM few-shot (k=8) | 0.080 [0.057, 0.105] | 0.238 | 0.120 |
| Graduation (83 gold spans) | T5-small | 0.207 [0.130, 0.297] | 0.262 | 0.276 |
| | BERT-base | **0.320** [0.223, 0.413] | **0.365** | 0.387 |
| | LLM few-shot (k=8) | 0.075 [0.000, 0.149] | 0.075 | 0.090 |
| Pooled two-pass (704 gold spans) | T5-small | **0.242** [0.206, 0.280] | **0.347** | n/a |
| | BERT-base | 0.167 [0.143, 0.192] | 0.282 | n/a |
| | LLM few-shot (k=8) | 0.079 [0.057, 0.104] | 0.218 | n/a |

Main findings (details and caveats in the report):

- T5-small is significantly best on Attitude (paired bootstrap, Holm-adjusted p <= 0.002). On
  Graduation BERT-base has the highest point estimate, but its lead over T5-small is not
  significant after correction (p = 0.062); only the gap to the LLM is.
- Scores are low for every system; the output format is not the cause (representation ceilings
  0.97 to 1.00).
- T5 and BERT never predict `affect` or `focus`; confusion within Attitude is mostly
  *judgement* vs. *appreciation*; BERT over-generates Attitude spans.
- Gold Graduation spans are always nested in a single Attitude span (718 of 718). Enforcing this in
  predictions adds about 0.03 F1 at most, even with gold Attitude spans.
- A simple string-lookup baseline is statistically indistinguishable from T5 and BERT on
  Graduation (exploratory, 83 test spans).

All scores in `results/` were re-computed from the stored predictions by the analysis script and
match the stored `metrics.json` files exactly.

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
scripts/         prepare_socc.py (SOCC -> JSONL, `--layer`), cross_layer_analysis.py
notebooks/       Appraisal_NER_Colab.ipynb (end-to-end Colab run for one layer)
results/         stored runs (attitude/, graduation/) and aggregated analysis (analysis/)
docs/            dataset card, model card, analysis report
tests/           unit tests (run without a GPU)
```

## Reproducibility

- All randomness is seeded from the config (`seed`); the data split is seeded separately.
- Every run is fully specified by one YAML file; unknown config keys are rejected.
- The test suite (`pytest`) covers parsing, alignment, metrics, BIO conversion, error
  classification, the CLI and the helper scripts, and runs in CI without any model downloads.
- Record package versions with `pip freeze > outputs/<run>/requirements.lock`.

### Re-running the study

1. **Data.** Download the SOCC Appraisal folder (<https://github.com/sfu-discourse-lab/SOCC>,
   folder *Annotated > Appraisal*, about 14 MB) and zip it as `Appraisal.zip`. The input used for the stored
   runs had SHA-256 `19e504f32d398e98ea43b2cd3fa947f0a3f5a5bf18467f95455ce40f7da6f171` (see `results/*/metadata/run_metadata.json`).
2. **Train and evaluate, once per layer.** Open `notebooks/Appraisal_NER_Colab.ipynb` in Colab
   (T4 GPU), set `LAYER = "attitude"`, run all cells, then repeat with `LAYER = "graduation"`.
   The notebook calls `scripts/prepare_socc.py`, `appraisal-ner validate|split|train|predict|evaluate|analyze`
   and saves everything (metrics, predictions, logs, configs, metadata, hashes). GPU training is
   not bit-wise deterministic, so retrained numbers will differ slightly from those in `results/`.
3. **Aggregate and analyse.** Rebuild the flat JSONL splits (needed only for the text; the stored
   predictions hold ids and spans) and run the analysis, which first re-verifies the stored metrics:

```bash
python scripts/prepare_socc.py --input Appraisal.zip --layer attitude   --output data/raw/attitude/appraisal.jsonl
python scripts/prepare_socc.py --input Appraisal.zip --layer graduation --output data/raw/graduation/appraisal.jsonl
appraisal-ner split --input data/raw/attitude/appraisal.jsonl   --out-dir data/processed/attitude   --seed 13
appraisal-ner split --input data/raw/graduation/appraisal.jsonl --out-dir data/processed/graduation --seed 13
pip install -e ".[analysis,dev]"
make analysis        # = python scripts/cross_layer_analysis.py --data-root data/processed --results-root results
```

The analysis is deterministic: a repeated run reproduces every table and figure byte for byte.
`results/<layer>/data/split_ids.csv` lists the document ids of every split, and
`results/PROVENANCE_hashes.csv` the SHA-256 of the original run files, so a rebuilt split can be
checked against the one used.

## Limitations

- Flat spans only: nested or overlapping Appraisal items are not represented. This is why
  Attitude and Graduation are separate runs, and why 10.0% (Attitude) and 7.0% (Graduation) of
  the annotated spans are lost to within-layer overlaps.
- Appraisal annotation is interpretive; scores are bounded by annotator agreement (reported
  raw agreement for SOCC Graduation is only 41 to 45%).
- One seed and one split; confidence intervals reflect test-sample variability only. `affect`
  and `focus` are too rare to be learned. See `docs/analysis_report.md`, Section 8.
- BERT truncates documents beyond `max_source_length` tokens (a warning reports the count).
- The LLM baseline depends on the chosen model and prompt; it is a reference point, not a
  tuned system.

## Citation and licence

See `CITATION.cff`. The code is released under the MIT licence. The SOCC corpus is licensed
separately (CC BY-NC-SA 4.0); the files in `results/` contain span offsets, labels and
short quoted excerpts in `error_analysis.md`, derived from SOCC (see `results/NOTICE.md`).

Kolhatkar, V., Wu, H., Cavasso, L., Francis, E., Shukla, K., & Taboada, M. (2020). The SFU
Opinion and Comments Corpus: A corpus for the analysis of online news comments.
*Corpus Pragmatics*, 4(2).

Martin, J. R., & White, P. R. R. (2005). *The language of evaluation: Appraisal in English.*
Palgrave Macmillan.
