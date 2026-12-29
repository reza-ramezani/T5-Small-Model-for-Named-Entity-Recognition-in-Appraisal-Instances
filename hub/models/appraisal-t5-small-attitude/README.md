---
language:
- en
license: cc-by-nc-sa-4.0
library_name: transformers
base_model: google-t5/t5-small
pipeline_tag: text-generation
tags:
- appraisal-theory
- span-extraction
- evaluative-language
- sentiment-analysis
- socc
- appraisal-attitude
- reproducible-research
- text2text-generation
metrics:
- f1
- precision
- recall
inference: false
model-index:
- name: appraisal-t5-small-attitude
  results:
  - task:
      type: text-generation
      name: Appraisal Attitude span extraction
    dataset:
      name: SOCC Appraisal (Attitude layer), held-out test split (105 comments)
      type: socc-appraisal
    metrics:
    - type: f1
      name: exact micro-F1
      value: 0.2536
    - type: precision
      name: exact micro-precision
      value: 0.2872
    - type: recall
      name: exact micro-recall
      value: 0.2271
    - type: f1
      name: partial micro-F1 (IoU >= 0.5)
      value: 0.3687
    - type: f1
      name: boundary-only micro-F1 (labels ignored)
      value: 0.3507
    - type: f1
      name: exact macro-F1
      value: 0.1705
    source:
      name: appraisal-ner repository
      url: https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances
---

# T5-small for Appraisal Attitude span extraction (SOCC)

[![code](https://img.shields.io/badge/code-appraisal--ner-181717?logo=github)](https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances)
![task](https://img.shields.io/badge/task-span%20extraction-blue)
![layer](https://img.shields.io/badge/Appraisal-Attitude-informational)
![licence](https://img.shields.io/badge/weights-CC%20BY--NC--SA%204.0-lightgrey)

**T5-small** (`google-t5/t5-small`) fine-tuned to extract flat **Attitude** spans
(`affect`, `appreciation`, `judgement`) from English news comments, following Martin & White's Appraisal framework.
It is one of four models of the research repository **[appraisal-ner](https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances)**, which compares T5-small, BERT-base and a
retrieval-augmented few-shot LLM under a single span-level evaluation protocol with bootstrap confidence intervals.

> **Research artefact, not a production classifier.** The task is interpretive, the training set has 834 comments, and
> scores are low with wide intervals. The card documents exactly how far the numbers can be trusted.

Sibling models: [appraisal-bert-base-attitude](https://huggingface.co/reza-ramezani/appraisal-bert-base-attitude), [appraisal-t5-small-graduation](https://huggingface.co/reza-ramezani/appraisal-t5-small-graduation), [appraisal-bert-base-graduation](https://huggingface.co/reza-ramezani/appraisal-bert-base-graduation).

## At a glance

|  |  |
|---|---|
| Test exact micro-F1 | **0.254** (95 % bootstrap CI 0.211 to 0.297; precision 0.287, recall 0.227) |
| Test partial micro-F1 (IoU >= 0.5) | 0.369 (CI 0.322 to 0.416) |
| Test boundary-only micro-F1 (labels ignored) | 0.351: how well evaluative spans are *located*, regardless of label |
| Test exact macro-F1 | 0.171 |
| Validation exact micro-F1 | 0.233 |
| Parameters / weights | 60,506,624 / 231 MiB (fp32 safetensors) |
| Data | SOCC Appraisal, Attitude layer: 834 / 104 / 105 comments (train / validation / test), 4776 / 571 / 621 spans |
| Training | 440 s on one Tesla T4, 9 epochs (best 6), seed 13 |

## Results

![per-label scores](figures/per_label_scores.png)

| label | precision | recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| affect | 0.000 | 0.000 | 0.000 | 0 | 0 | 21 |
| appreciation | 0.263 | 0.276 | 0.270 | 88 | 246 | 231 |
| judgement | 0.338 | 0.189 | 0.242 | 53 | 104 | 228 |

Exact match requires identical character boundaries *and* label; partial match requires IoU >= 0.5 and the same label;
boundary-only ignores the label. All three use the same one-to-one span matching (`appraisal_ner.metrics`).
Confidence intervals are percentile bootstrap intervals over test **documents** (105 documents, 1,000 resamples, seed 13).

**Reading the errors** (test; every gold span and every predicted span is assigned one outcome, spans are paired when IoU >= 0.5):

| outcome | count | share |
|---|---:|---:|
| correct (same label, identical boundaries) | 141 | 17.5 % |
| same label, overlapping span with different boundaries | 64 | 7.9 % |
| overlapping span, different label | 99 | 12.3 % |
| gold span with no overlapping prediction | 317 | 39.2 % |
| predicted span with no overlapping gold span | 187 | 23.1 % |

- `affect` is **never predicted** (21 gold spans, all missed).
- Prediction volume: `affect` 0 predicted vs 21 gold, `appreciation` 334 predicted vs 319 gold, `judgement` 157 predicted vs 281 gold (overall 491 predicted vs 621 gold).

![label confusion](figures/label_confusion.png)

### Compared with the other systems of the study

| system | test exact micro-F1 [95 % CI] |
|---|---|
| T5-small (**this model**, re-run) | 0.254 [0.211, 0.297] |
| BERT-base | 0.151 [0.126, 0.175] |
| LLM few-shot (Qwen2.5-3B-Instruct, k=8, no training) | 0.080 [0.057, 0.105] |

Rows other than this model are from the published runs of the repository (same split, same metric); the intervals overlap
for several pairs, so the repository's paired bootstrap tests, not this table, should be used to claim a difference
(`results/analysis/tables/06_paired_system_comparisons.csv`).

## Method

**Input and output.** The model is a text-to-text span extractor. The input is `extract appraisal: <comment>`;
the target is the gold spans serialised as `label = span text ; label = span text` (or `none`), spans sorted by position.
Generation uses beam search (`num_beams=4`, maximum target length 256 tokens). Generated strings are parsed
and **aligned back to character offsets in the source text** (`appraisal_ner.linearize.align_spans`); a generated string that cannot be
placed (not in the comment, or only where another span already sits) is discarded and counted. This alignment is what makes the output
comparable to token taggers under one span-level metric.

**Why this design.** Sequence-to-sequence extraction needs no task-specific head, handles discontinuous label sets with one output format, and lets a pre-trained decoder condition each span on the previous ones. The price is a decoding step that can hallucinate text, which is why alignment failures are reported rather than hidden.

**Training.** The configuration is the repository's published one (`appraisal_ner_config.yaml`); it was **not tuned** on the
validation or test set.

| setting | value |
|---|---|
| base model | t5-small |
| seed | 13 |
| epochs (maximum) | 15 |
| early stopping | patience 3 on validation loss; best checkpoint restored |
| learning rate / weight decay | 0.0003 / 0.01 |
| batch size (train / eval) | 16 / 32 |
| warm-up ratio | 0.06 |
| precision | fp32 |
| maximum source length | 256 |
| maximum target length | 256 |
| beams | 4 |
| stopped after / best epoch | 9 / 6 |
| best validation loss | 0.6361 |

Data handling: training comments truncated at 256 tokens: 47 sources and 16 targets (validation: 5 / 4); 21 generated strings on the test set could not be placed in the comment (text not found, or only at positions already taken by another span) and were discarded.

![training dynamics](figures/replication_training_dynamics.png)

## Reproducibility across training runs

The weights of the original run are not available; this model is a **faithful re-run** of the same code, configuration,
seed and split. The split ids and the converted data were verified byte-identical to the published ones, the code
(`src/`, `configs/`) is identical to the commit of the published runs, and the same stack was used
(transformers 4.57.6, torch 2.14.1+cu130, Tesla T4).

| run | exact micro-F1 | 95 % CI | partial micro-F1 | unalignable strings (test) |
|---|---:|---:|---:|---:|
| published | 0.247 | [0.208, 0.289] | 0.357 | 23 |
| re-run 1 (earlier, from log) | 0.253 | [0.210, 0.298] | 0.359 | 16 |
| re-run (released weights) | 0.254 | [0.211, 0.297] | 0.369 | 21 |

- Largest difference between runs in exact micro-F1: **0.007**; mean 95 % CI half-width: 0.042.
- Published run vs the released weights: 50 of 105 test comments have identical predictions;
  span-level agreement F1 0.750; paired-bootstrap difference in exact micro-F1
  +0.007 (95 % CI -0.017 to 0.031).
- Run-to-run variation exists (training is not bit-reproducible on GPU even with identical seeds), but a repeated *prediction* with fixed weights is byte-identical, and the packaged folder reproduces the test predictions byte-for-byte (`provenance/package_roundtrip.json`).
- "earlier re-run" scores are parsed from the notebook log (rounded to three decimals); its weights were overwritten.

![replication](figures/replication.png)

## Efficiency and resources

Measured on **one shared Colab Tesla T4**, fp32, for the released run. Treat them as orders of magnitude, not benchmarks.
The same training took 334 s and 440 s in two complete runs of the same notebook, so wall-clock times vary by tens of percent on this hardware.

| measure | value | how it is measured |
|---|---|---|
| parameters | 60,506,624 | sum of tensor sizes in the safetensors header |
| weights | 231 MiB | size of `model.safetensors` |
| training wall-clock | 440 s (48.9 s/epoch, 1.08 steps/s) | whole `appraisal-ner train` process, including per-epoch evaluation and checkpointing |
| training compute | 4.6e+14 FLOPs | `total_flos` reported by the Hugging Face Trainer (Trainer's estimate: 6 x tokens x non-embedding parameters) |
| peak GPU memory | 9,689 MiB | maximum of `nvidia-smi` memory.used (includes the CUDA context and cached allocator memory) |
| GPU energy (estimate) | 5.8 Wh (mean 47.3 W, utilisation 48.1 %) | trapezoid integral of `nvidia-smi` power.draw sampled every 2 s; GPU board only |
| inference, end to end | 39.7 s for 105 comments = 2.6 comments/s | whole `appraisal-ner predict` process (start-up and model loading included), batch size 32 |

![resource profile](figures/resource_profile.png)

GPU utilisation during training comes in bursts (one per epoch) separated by idle gaps; the number of bursts equals the
number of epochs, which is consistent with per-epoch evaluation and checkpointing between them (not separately profiled).
The raw 2-second samples are in `training/gpu_monitor.csv`.

## Intended use, limitations and risks

- **Intended:** research on computational analysis of evaluative language; reproducing and extending the appraisal-ner study.
- **Not intended:** judging individuals, moderation or other decisions about people, other genres or languages without re-evaluation.
- **Statistical limits:** one split of 105 test comments; the 621 gold spans of the test set are the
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
from appraisal_ner.models import t5 as backend

folder = snapshot_download("reza-ramezani/appraisal-t5-small-attitude")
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

Verify a download: `python scripts/hf_release.py verify --weights-dir <folder containing appraisal-t5-small-attitude/>` in the GitHub repository, or hash
the files and compare with `MANIFEST.json`. The weights file has SHA-256 `992108874947705bb846a30a4a3ca0033804b74a75560cab0a99fcc3a0b30be9`.
18 of 18 automatic checks of the packaging run passed (identical split ids and data files, config equal to the published one except for paths, code identical to the published commit, deterministic repeat prediction, package round trip); the list is in `provenance/checks.json`.

## Licence and data

The weights are derived from the SFU Opinion and Comments Corpus (CC BY-NC-SA 4.0) and are released under **CC BY-NC-SA 4.0**
(non-commercial, attribution, share-alike). The code is MIT. No comment text is redistributed here. This is not legal advice.

## Citation

```bibtex
@software{ramezani_appraisal_ner,
  author = {Ramezani, Mohammadreza},
  title  = {appraisal-ner: span-level Appraisal extraction with T5, BERT and a few-shot LLM},
  url    = {https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances},
  note   = {T5-small, Attitude layer, Hugging Face release}
}
@article{kolhatkar2020socc,
  author  = {Kolhatkar, Varada and Wu, Hanhan and Cavasso, Luca and Francis, Emilie and Shukla, Kavan and Taboada, Maite},
  title   = {The {SFU} Opinion and Comments Corpus: A corpus for the analysis of online news comments},
  journal = {Corpus Pragmatics}, volume = {4}, number = {2}, year = {2020}
}
```
