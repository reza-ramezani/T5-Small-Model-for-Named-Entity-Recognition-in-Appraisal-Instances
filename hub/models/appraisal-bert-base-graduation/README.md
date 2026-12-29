---
language:
- en
license: cc-by-nc-sa-4.0
library_name: transformers
base_model: google-bert/bert-base-uncased
pipeline_tag: token-classification
tags:
- appraisal-theory
- span-extraction
- evaluative-language
- sentiment-analysis
- socc
- appraisal-graduation
- reproducible-research
- bio-tagging
metrics:
- f1
- precision
- recall
inference: false
model-index:
- name: appraisal-bert-base-graduation
  results:
  - task:
      type: token-classification
      name: Appraisal Graduation span extraction
    dataset:
      name: SOCC Appraisal (Graduation layer), held-out test split (105 comments)
      type: socc-appraisal
    metrics:
    - type: f1
      name: exact micro-F1
      value: 0.3204
    - type: precision
      name: exact micro-precision
      value: 0.2959
    - type: recall
      name: exact micro-recall
      value: 0.3494
    - type: f1
      name: partial micro-F1 (IoU >= 0.5)
      value: 0.3646
    - type: f1
      name: boundary-only micro-F1 (labels ignored)
      value: 0.3867
    - type: f1
      name: exact macro-F1
      value: 0.1758
    source:
      name: appraisal-ner repository
      url: https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances
---

# BERT-base for Appraisal Graduation span extraction (SOCC)

[![code](https://img.shields.io/badge/code-appraisal--ner-181717?logo=github)](https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances)
![task](https://img.shields.io/badge/task-span%20extraction-blue)
![layer](https://img.shields.io/badge/Appraisal-Graduation-informational)
![licence](https://img.shields.io/badge/weights-CC%20BY--NC--SA%204.0-lightgrey)

**BERT-base** (`google-bert/bert-base-uncased`) fine-tuned to extract flat **Graduation** spans
(`focus`, `force`) from English news comments, following Martin & White's Appraisal framework.
It is one of four models of the research repository **[appraisal-ner](https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances)**, which compares T5-small, BERT-base and a
retrieval-augmented few-shot LLM under a single span-level evaluation protocol with bootstrap confidence intervals.

> **Research artefact, not a production classifier.** The task is interpretive, the training set has 834 comments, and
> scores are low with wide intervals. The card documents exactly how far the numbers can be trusted.

Sibling models: [appraisal-t5-small-attitude](https://huggingface.co/reza-ramezani/appraisal-t5-small-attitude), [appraisal-bert-base-attitude](https://huggingface.co/reza-ramezani/appraisal-bert-base-attitude), [appraisal-t5-small-graduation](https://huggingface.co/reza-ramezani/appraisal-t5-small-graduation).

## At a glance

|  |  |
|---|---|
| Test exact micro-F1 | **0.320** (95 % bootstrap CI 0.223 to 0.413; precision 0.296, recall 0.349) |
| Test partial micro-F1 (IoU >= 0.5) | 0.365 (CI 0.275 to 0.451) |
| Test boundary-only micro-F1 (labels ignored) | 0.387: how well evaluative spans are *located*, regardless of label |
| Test exact macro-F1 | 0.176 |
| Validation exact micro-F1 | 0.421 |
| Parameters / weights | 108,895,493 / 415 MiB (fp32 safetensors) |
| Data | SOCC Appraisal, Graduation layer: 834 / 104 / 105 comments (train / validation / test), 550 / 85 / 83 spans |
| Training | 260 s on one Tesla T4, 6 epochs (best 3), seed 13 |

## Results

![per-label scores](figures/per_label_scores.png)

| label | precision | recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| focus | 0.000 | 0.000 | 0.000 | 0 | 0 | 16 |
| force | 0.296 | 0.433 | 0.352 | 29 | 69 | 38 |

Exact match requires identical character boundaries *and* label; partial match requires IoU >= 0.5 and the same label;
boundary-only ignores the label. All three use the same one-to-one span matching (`appraisal_ner.metrics`).
Confidence intervals are percentile bootstrap intervals over test **documents** (105 documents, 1,000 resamples, seed 13).

**Reading the errors** (test; every gold span and every predicted span is assigned one outcome, spans are paired when IoU >= 0.5):

| outcome | count | share |
|---|---:|---:|
| correct (same label, identical boundaries) | 29 | 20.7 % |
| same label, overlapping span with different boundaries | 4 | 2.9 % |
| overlapping span, different label | 8 | 5.7 % |
| gold span with no overlapping prediction | 42 | 30.0 % |
| predicted span with no overlapping gold span | 57 | 40.7 % |

- `focus` is **never predicted** (16 gold spans, all missed).
- Prediction volume: `focus` 0 predicted vs 16 gold, `force` 98 predicted vs 67 gold (overall 98 predicted vs 83 gold).

![label confusion](figures/label_confusion.png)

### Compared with the other systems of the study

| system | test exact micro-F1 [95 % CI] |
|---|---|
| BERT-base (**this model**, re-run) | 0.320 [0.223, 0.413] |
| T5-small | 0.207 [0.130, 0.297] |
| LLM few-shot (Qwen2.5-3B-Instruct, k=8, no training) | 0.075 [0.000, 0.149] |

Rows other than this model are from the published runs of the repository (same split, same metric); the intervals overlap
for several pairs, so the repository's paired bootstrap tests, not this table, should be used to claim a difference
(`results/analysis/tables/06_paired_system_comparisons.csv`).

## Method

**Input and output.** The model is a token classifier (`AutoModelForTokenClassification`) over **BIO tags** of the
label set (focus, force). Character-level gold spans are projected onto word-pieces with the tokenizer's offset
mapping (`appraisal_ner.models.bio`); predicted tags are decoded back to character spans, so predictions are scored
by exactly the same span-level code as the T5 model. Inputs longer than 256 word-pieces are truncated.

**Why this design.** Token tagging is the standard, cheap baseline for span extraction: one forward pass, no decoding, no hallucinations. Its weakness here is that BIO decisions are made per word-piece, so fragmented spans and over-prediction are typical on small data.

**Training.** The configuration is the repository's published one (`appraisal_ner_config.yaml`); it was **not tuned** on the
validation or test set.

| setting | value |
|---|---|
| base model | bert-base-uncased |
| seed | 13 |
| epochs (maximum) | 15 |
| early stopping | patience 3 on validation loss; best checkpoint restored |
| learning rate / weight decay | 5e-05 / default |
| batch size (train / eval) | 16 / 32 |
| warm-up ratio | default |
| precision | fp32 |
| maximum source length | 256 |
| stopped after / best epoch | 6 / 3 |
| best validation loss | 0.0539 |

Data handling: 38 training and 4 validation comments reached 256 word-pieces and were truncated.

![training dynamics](figures/replication_training_dynamics.png)

## Reproducibility across training runs

The weights of the original run are not available; this model is a **faithful re-run** of the same code, configuration,
seed and split. The split ids and the converted data were verified byte-identical to the published ones, the code
(`src/`, `configs/`) is identical to the commit of the published runs, and the same stack was used
(transformers 4.57.6, torch 2.14.1+cu130, Tesla T4).

| run | exact micro-F1 | 95 % CI | partial micro-F1 |
|---|---:|---:|---:|
| published | 0.320 | [0.223, 0.413] | 0.365 |
| re-run (released weights) | 0.320 | [0.223, 0.413] | 0.365 |

- Largest difference between runs in exact micro-F1: **0.000**; mean 95 % CI half-width: 0.095.
- Published run vs the released weights: 105 of 105 test comments have identical predictions;
  span-level agreement F1 1.000; paired-bootstrap difference in exact micro-F1
  +0.000 (95 % CI 0.000 to 0.000).
- The released weights reproduce the published predictions **exactly**; the package round trip (`provenance/package_roundtrip.json`) reproduces the test predictions byte-for-byte.


![replication](figures/replication.png)

## Efficiency and resources

Measured on **one shared Colab Tesla T4**, fp32, for the released run. Treat them as orders of magnitude, not benchmarks.
Only one complete run of this layer was made, so no timing repeat exists.

| measure | value | how it is measured |
|---|---|---|
| parameters | 108,895,493 | sum of tensor sizes in the safetensors header |
| weights | 415 MiB | size of `model.safetensors` |
| training wall-clock | 260 s (43.4 s/epoch, 1.22 steps/s) | whole `appraisal-ner train` process, including per-epoch evaluation and checkpointing |
| training compute | 5.72e+14 FLOPs | `total_flos` reported by the Hugging Face Trainer (Trainer's estimate: 6 x tokens x non-embedding parameters) |
| peak GPU memory | 4,539 MiB | maximum of `nvidia-smi` memory.used (includes the CUDA context and cached allocator memory) |
| GPU energy (estimate) | 4.04 Wh (mean 55.9 W, utilisation 70.5 %) | trapezoid integral of `nvidia-smi` power.draw sampled every 2 s; GPU board only |
| inference, end to end | 17.4 s for 105 comments = 6.0 comments/s | whole `appraisal-ner predict` process (start-up and model loading included), batch size 32 |

![resource profile](figures/resource_profile.png)

GPU utilisation during training comes in bursts (one per epoch) separated by idle gaps; the number of bursts equals the
number of epochs, which is consistent with per-epoch evaluation and checkpointing between them (not separately profiled).
The raw 2-second samples are in `training/gpu_monitor.csv`.

## Intended use, limitations and risks

- **Intended:** research on computational analysis of evaluative language; reproducing and extending the appraisal-ner study.
- **Not intended:** judging individuals, moderation or other decisions about people, other genres or languages without re-evaluation.
- **Statistical limits:** one split of 105 test comments; the 83 gold spans of the test set are the
  denominator of every score. Intervals cover test-set sampling only, not variation due to training or data splits.
- **Annotation limits:** appraisal is interpretive. In the corpus paper, raw agreement between annotators was about 81 % for Attitude
  type and 41 to 45 % for Graduation, so the ceiling is well below 1.0. Flattening nested spans discarded 7 to 10 % of the spans.
- **Domain:** English news comments (Globe and Mail) written by a non-representative population; the corpus contains
  opinionated and sometimes offensive text.
- **Inference path:** the Hub widget is disabled on purpose. Decoding requires the repository's span-alignment code; the generic
  `transformers` snippets Hugging Face shows for this model type do not apply.

## How to use

```bash
pip install "appraisal-ner[train] @ git+https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances@598e3e390844e4bcf1835e705cba59c46086dfe2"
```

```python
from huggingface_hub import snapshot_download
from appraisal_ner.config import load_config
from appraisal_ner.data import Example
from appraisal_ner.models import bert as backend

folder = snapshot_download("reza-ramezani/appraisal-bert-base-graduation")
cfg = load_config(f"{folder}/appraisal_ner_config.yaml")
cfg.model.checkpoint = folder
text = "The editorial was a brilliant, deeply honest piece, but the mayor is a liar."
spans = backend.predict(cfg, [Example(id="0", text=text, spans=[])])[0]
for s in spans:
    print(s.label, repr(text[s.start:s.end]), s.start, s.end)
```

`examples/predict_spans.py` in this repository does the same from the command line. Code commit used for training and
packaging: [`598e3e39`](https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances/tree/598e3e390844e4bcf1835e705cba59c46086dfe2).

## Files and verification

| path | content |
|---|---|
| `model.safetensors`, `config.json`, tokenizer files | weights and tokenizer |
| `appraisal_ner_config.yaml` | the published training and inference configuration |
| `eval/test/`, `eval/validation/` | `metrics.json` (all views, per-label, bootstrap CIs), `confusion.csv`, `report.md` |
| `predictions/` | predicted spans per document (ids and offsets only, no comment text) |
| `training/` | `train_log.csv`, `trainer_state.json`, `training_curves.png`, `training_summary.json`, `gpu_monitor.csv` |
| `provenance/` | environment (incl. `pip freeze`), config diff against the published config, data statistics and hashes, replication report, error taxonomy, timing, log findings, check results, package round-trip, event log |
| `figures/` | figures used in this card |
| `MANIFEST.json` | SHA-256 and size of every file |

Verify a download: `python scripts/hf_release.py verify --weights-dir <folder containing appraisal-bert-base-graduation/>` in the GitHub repository, or hash
the files and compare with `MANIFEST.json`. The weights file has SHA-256 `6de825d28f078de407760351bcd4de291c50721180767161091266c04f930cd8`.
22 of 22 automatic checks of the packaging run passed (identical split ids and data files, config equal to the published one except for paths, code identical to the published commit, deterministic repeat prediction, package round trip); the list is in `provenance/checks.json`.

## Licence and data

The weights are derived from the SFU Opinion and Comments Corpus (CC BY-NC-SA 4.0) and are released under **CC BY-NC-SA 4.0**
(non-commercial, attribution, share-alike). The code is MIT. No comment text is redistributed here. This is not legal advice.

## Citation

```bibtex
@software{ramezani_appraisal_ner,
  author = {Ramezani, Mohammadreza},
  title  = {appraisal-ner: span-level Appraisal extraction with T5, BERT and a few-shot LLM},
  url    = {https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances},
  note   = {BERT-base, Graduation layer, Hugging Face release}
}
@article{kolhatkar2020socc,
  author  = {Kolhatkar, Varada and Wu, Hanhan and Cavasso, Luca and Francis, Emilie and Shukla, Kavan and Taboada, Maite},
  title   = {The {SFU} Opinion and Comments Corpus: A corpus for the analysis of online news comments},
  journal = {Corpus Pragmatics}, volume = {4}, number = {2}, year = {2020}
}
```
