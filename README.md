<div align="center">

# appraisal-ner

### Span extraction of Appraisal Theory categories: T5-small vs. BERT-base vs. retrieval-augmented few-shot LLM

[![CI](https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances/actions/workflows/ci.yml/badge.svg)](https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances/actions)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/code-MIT-green)
![data](https://img.shields.io/badge/data-SOCC%20(CC%20BY--NC--SA%204.0)-lightgrey)
![status](https://img.shields.io/badge/stored%20metrics-reproduced%20exactly-brightgreen)
[![Hugging Face models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-4%20models-yellow)](https://huggingface.co/reza-ramezani)

[**Key results**](#key-results) ·
[**Findings**](#findings) ·
[**Released models**](#released-models-and-replication) ·
[**Method**](#method) ·
[**Data**](#data-and-the-two-layer-design) ·
[**Quickstart**](#quickstart) ·
[**Reproduce the study**](#reproducing-the-study) ·
[**Report**](docs/analysis_report.md) ·
[**Cite**](#citation)

</div>

---

## Overview

Appraisal analysis (Martin & White, 2005) describes how speakers evaluate people, things and
propositions, and how strongly they commit to those evaluations. It is normally done by hand.
This repository treats it as **span extraction** and asks, under one shared and strictly
span-level evaluation protocol:

1. Does generating `label = span` strings (**T5-small**) beat **BIO token tagging** (**BERT-base**)
   on a small, interpretive annotation set, and how do both compare with **in-context learning**
   (retrieval-augmented few-shot LLM)?
2. Are errors random, or do they concentrate where Appraisal Theory predicts (e.g. *judgement* vs.
   *appreciation*)?
3. How much of the difficulty is *finding* an evaluative span, and how much is *labelling* it?
4. How do the two Appraisal layers that SOCC annotates, **Attitude** and **Graduation**, relate to
   each other, structurally in the gold data and in what the models predict?

The study uses the Appraisal annotations of the **SFU Opinion and Comments Corpus (SOCC)**,
1,043 English news comments, with one seed and one fixed 834 / 104 / 105 split. All numbers on this
page are recomputed from the stored predictions by
[`scripts/cross_layer_analysis.py`](scripts/cross_layer_analysis.py) and match the stored metrics
files exactly (396 of 396 numbers, maximum difference 0).

---

## Key results

Exact micro-F1 on the 105-document test set, with 95% document-level bootstrap confidence intervals.

| Layer | System | Exact F1 | Partial F1 (IoU ≥ 0.5) | Boundary-only F1 |
|---|---|:---:|:---:|:---:|
| **Attitude** (621 gold spans) | **T5-small** | **0.247** [0.208, 0.289] | **0.357** | 0.347 |
| | BERT-base | 0.151 [0.126, 0.175] | 0.273 | 0.183 |
| | LLM few-shot (Qwen2.5-3B, k = 8) | 0.080 [0.057, 0.105] | 0.238 | 0.120 |
| **Graduation** (83 gold spans) | T5-small | 0.207 [0.130, 0.297] | 0.262 | 0.276 |
| | **BERT-base** | **0.320** [0.223, 0.413] | **0.365** | 0.387 |
| | LLM few-shot (Qwen2.5-3B, k = 8) | 0.075 [0.000, 0.149] | 0.075 | 0.090 |
| **Pooled two-pass** (704 gold spans) | **T5-small** | **0.242** [0.206, 0.280] | **0.347** | n/a |
| | BERT-base | 0.167 [0.143, 0.192] | 0.282 | n/a |
| | LLM few-shot (Qwen2.5-3B, k = 8) | 0.079 [0.057, 0.104] | 0.218 | n/a |

<sub>The pooled score adds the TP/FP/FN counts of the Attitude and Graduation runs per document. It
describes two independently trained models run in sequence, not a single multi-label model, and
is dominated by Attitude (88% of gold spans).</sub>

<p align="center">
  <img src="results/analysis/figures/fig1_main_results.png" width="92%" alt="Exact and partial micro-F1 for the three systems on Attitude, Graduation and pooled">
</p>

### Findings

> Findings are tagged **[established]** (direct recomputation or a pre-specified paired test on the
> test set) or **[exploratory]** (post-hoc, descriptive or hypothesis-generating). The full
> evidence and caveats are in [`docs/analysis_report.md`](docs/analysis_report.md).

1. **[established] The best system depends on the layer, but only part of that is statistically
   supported.** T5-small is clearly best on Attitude: all three pairwise differences have
   Holm-adjusted p ≤ 0.002 (T5 − BERT = +0.096, CI [0.056, 0.138]). On Graduation BERT has the
   highest point estimate, but its lead over T5 is **not** significant after correction
   (BERT − T5 = 0.114, CI [0.004, 0.222], Holm p = 0.062); only BERT vs. the LLM is (p = 0.002).
   We therefore do not claim a ranking reversal.
2. **[established] Low scores are not an artefact of the output format.** Re-encoding and decoding
   the gold annotation gives exact F1 of 0.9995 (T5) and 0.973 (BERT) on Attitude, and 0.981 and
   0.974 on Graduation. The task, not the representation, is hard: only 38% of gold Attitude spans
   and 45% of gold Graduation spans are recovered exactly by *at least one* of the three systems.
3. **[established] The two rarest labels are not learned.** T5 and BERT never predict `affect`
   (21 gold test spans) or `focus` (16), even though `focus` is 16% of Graduation training spans.
   The LLM emits both but gets 2 `affect` and 0 `focus` spans right.
4. **[established] Finding the span is easier than agreeing on its extent.** Partial F1 exceeds
   exact F1 by 0.11 to 0.16 on Attitude. The LLM shows the largest gap (0.080 exact vs. 0.238
   partial): it often locates the right region but not the annotated boundaries (75 boundary
   errors vs. 38 correct spans).
5. **[exploratory] Label confusion is concentrated where the theory says it should be.**
   89 of T5's 96 and 70 of BERT's 78 within-Attitude label confusions are *judgement* vs.
   *appreciation*, the distinction that hinges on whether the evaluated target is a person's
   behaviour or a thing. The fine-tuned models drift towards the majority label (appreciation,
   53% of training spans); the prompted LLM drifts the other way. SOCC has no target annotation, so
   this is a pattern in the error counts, not an analysis of targets.
6. **[exploratory] Systems fail in different ways.** BERT over-generates Attitude spans (1.67
   predictions per gold span, precision 0.121), T5 and the LLM under-generate (0.80 and 0.53).
   BERT's exact recall falls with span length (0.30 for one-word spans to 0.09 for seven or more
   words), while T5's does not.
7. **[established, descriptive] Graduation is strictly nested in Attitude.** Each of the 718
   retained Graduation spans overlaps exactly one retained Attitude span (685 strictly inside, 33
   identical; none partial). This is why a flat-span model cannot represent both layers at once
   and why the layers are run separately.
8. **[exploratory] Enforcing the nesting on predictions barely helps.** 10% (T5), 16% (BERT) and
   29% (LLM) of predicted Graduation spans fall outside every predicted Attitude span (gold: 0%),
   but discarding them changes Graduation F1 by less than 0.01; even an oracle that keeps only
   spans inside *gold* Attitude spans gains about 0.03 at most. Graduation errors are not mainly
   "outside any evaluation" errors.
9. **[exploratory] Graduation behaves largely like a lexical phenomenon.** A string-lookup
   baseline tuned on the validation split reaches 0.288 exact F1 (CI [0.176, 0.415]) on
   Graduation, statistically indistinguishable from T5 and BERT, and is the only system that
   recovers any `focus` spans (5 of 16). On Attitude the same baseline reaches only 0.100. The most
   frequent Graduation strings are *very*, *more*, *so*, *better*, *never*, *less*, *most*.
10. **[exploratory] Attitude labels host Graduation at slightly different rates:** affect 14.2%,
    appreciation 12.4%, judgement 9.1% of spans (permutation p ≤ 0.0005). The effect is a few
    percentage points, and the raw correlation between per-comment Attitude and Graduation counts
    (ρ = 0.455) is mostly explained by comment length (partial ρ = 0.139, CI [0.079, 0.200]).

<details>
<summary><b>Figure gallery</b> (all produced by <code>scripts/cross_layer_analysis.py</code>)</summary>

<p align="center">
  <img src="results/analysis/figures/fig2_per_label_f1.png" width="62%" alt="Per-label exact F1 heatmap"><br>
  <sub><b>Per-label exact F1</b> with gold support (n).</sub>
</p>
<p align="center">
  <img src="results/analysis/figures/fig3_error_taxonomy.png" width="78%" alt="Error taxonomy per system and layer"><br>
  <sub><b>Error taxonomy</b> (IoU ≥ 0.5 matching): correct, boundary, label confusion, missed, spurious.</sub>
</p>
<p align="center">
  <img src="results/analysis/figures/fig7_prediction_volume.png" width="70%" alt="Predicted over gold span counts per label"><br>
  <sub><b>Output volume</b> relative to gold. BERT over-generates; T5 and the LLM under-generate.</sub>
</p>
<p align="center">
  <img src="results/analysis/figures/fig5_recall_by_length.png" width="78%" alt="Exact recall by gold span length"><br>
  <sub><b>Exact recall by gold span length</b> (words).</sub>
</p>
<p align="center">
  <img src="results/analysis/figures/fig6_graduation_hosts.png" width="46%" alt="Graduation spans by host Attitude label"><br>
  <sub><b>Gold Graduation spans by host Attitude label</b> (718 spans).</sub>
</p>
<p align="center">
  <img src="results/analysis/figures/fig8_complementarity.png" width="52%" alt="Share of gold spans found by 0, 1, 2 or 3 systems"><br>
  <sub><b>Complementarity:</b> how many systems find each gold span exactly.</sub>
</p>
<p align="center">
  <img src="results/analysis/figures/fig4_training_curves.png" width="92%" alt="Training and validation loss"><br>
  <sub><b>Training dynamics.</b> BERT overfits after 2 to 3 epochs; early stopping restores the best checkpoint.</sub>
</p>

</details>

<details>
<summary><b>Per-label exact F1 with 95% CI</b></summary>

| Label (gold test spans) | T5-small | BERT-base | LLM few-shot |
|---|:---:|:---:|:---:|
| affect (21) | 0.000 | 0.000 | 0.098 [0.000, 0.250] |
| appreciation (319) | 0.244 [0.198, 0.292] | 0.179 [0.147, 0.208] | 0.068 [0.036, 0.099] |
| judgement (281) | 0.261 [0.187, 0.336] | 0.106 [0.070, 0.146] | 0.089 [0.051, 0.135] |
| focus (16) | 0.000 | 0.000 | 0.000 |
| force (67) | 0.233 [0.145, 0.330] | 0.352 [0.250, 0.449] | 0.105 [0.000, 0.202] |

Macro-F1 over the five labels (exact): T5 0.147, BERT 0.127, LLM 0.072. Because two labels are never
predicted by T5 and BERT, macro-F1 mainly measures label coverage.
</details>

<details>
<summary><b>Paired system comparisons (exact micro-F1, Holm-adjusted)</b></summary>

| Layer | A vs. B | Difference (A − B) | 95% CI | Holm p |
|---|---|:---:|:---:|:---:|
| Attitude | T5 − BERT | +0.096 | [0.056, 0.138] | 0.002 |
| | T5 − LLM | +0.167 | [0.123, 0.212] | 0.002 |
| | BERT − LLM | +0.071 | [0.036, 0.105] | 0.002 |
| Graduation | T5 − BERT | −0.114 | [−0.222, −0.004] | 0.062 |
| | T5 − LLM | +0.132 | [0.013, 0.243] | 0.062 |
| | BERT − LLM | +0.246 | [0.106, 0.372] | 0.002 |

Paired document-level bootstrap, 10,000 resamples; Holm correction over the nine comparisons of
each metric family (3 pairs × Attitude, Graduation, pooled). Intervals reflect test-sample
variability only (one seed, one split).
</details>

---

## Released models and replication

The four fine-tuned models (T5-small and BERT-base, one pair per Appraisal layer) are on the Hugging Face Hub, each with a
generated model card, the full evaluation, the training record, provenance and a SHA-256 manifest.
The checkpoints of the original runs were lost, so the released weights come from a **re-run of the same code, configuration,
seed and split** (data and split verified byte-identical, code identical to the published commit). Comparing that re-run with the
published one turned the release into a small reproducibility study.

| Hub repository | exact micro-F1 (test) | published run | parameters | training (T4) |
|---|:---:|:---:|---:|---:|
| [`appraisal-t5-small-attitude`](https://huggingface.co/reza-ramezani/appraisal-t5-small-attitude) | 0.254 [0.211, 0.297] | 0.247 | 60.5 M | 440 s |
| [`appraisal-bert-base-attitude`](https://huggingface.co/reza-ramezani/appraisal-bert-base-attitude) | 0.153 [0.126, 0.182] | 0.151 | 108.9 M | 343 s |
| [`appraisal-t5-small-graduation`](https://huggingface.co/reza-ramezani/appraisal-t5-small-graduation) | 0.191 [0.110, 0.270] | 0.207 | 60.5 M | 112 s |
| [`appraisal-bert-base-graduation`](https://huggingface.co/reza-ramezani/appraisal-bert-base-graduation) | 0.320 [0.223, 0.413] | 0.320 | 108.9 M | 260 s |

<p align="center">
  <img src="results/hf_release/analysis/figures/figH1_replication.png" width="86%" alt="Exact micro-F1 of every training run with bootstrap intervals"><br>
  <sub><b>Every training run of the same configuration.</b> Attitude was trained three times (published, an earlier re-run recovered from
  the notebook log, and the released weights), Graduation twice.</sub>
</p>

- **Same seed and configuration, different models, similar scores.** The three Attitude trainings differ by at most 0.007 exact
  micro-F1, far inside the intervals (half-widths 0.03 to 0.04). Graduation T5 differs by 0.016 (half-width 0.08).
- **BERT-Graduation is reproduced exactly:** 105 of 105 test predictions are identical.
- **The aggregate hides churn.** For the Attitude models only 27 to 50 of 105 comments keep identical predictions, and the span-level
  agreement between runs is about 0.74 to 0.75 F1: differences of that size between two systems should not be interpreted.
- **T5-Graduation is the least stable model**: generated strings that cannot be placed in the comment rose from 172 to 265 for
  83 gold spans.
- **Resources** (one run each, shared Colab T4): peak GPU memory 3,571 to 9,689 MiB, estimated GPU energy 1.6 to 5.8 Wh per training,
  end-to-end prediction 2.6 to 6.0 comments/s. A repeat of the same Attitude training took 32 % (T5) and 43 % (BERT) longer, so treat these as indicative.

What was *not* done: a seed or split sweep (all trainings use seed 13), so training variance beyond GPU non-determinism is unknown.
Definitions, per-run tables, the resource profile and the verification procedure are in [`docs/huggingface.md`](docs/huggingface.md);
the data and code behind them are in [`results/hf_release/`](results/hf_release) and [`scripts/hf_release.py`](scripts/hf_release.py).

```python
from huggingface_hub import snapshot_download
from appraisal_ner.config import load_config
from appraisal_ner.data import Example
from appraisal_ner.models import t5 as backend      # or: bert

folder = snapshot_download("reza-ramezani/appraisal-t5-small-attitude")
cfg = load_config(f"{folder}/appraisal_ner_config.yaml")
cfg.model.checkpoint = folder
text = "The editorial was a brilliant, deeply honest piece, but the mayor is a liar."
for s in backend.predict(cfg, [Example(id="0", text=text, spans=[])])[0]:
    print(s.label, repr(text[s.start:s.end]))
```

---

## Method

```mermaid
flowchart LR
    A["SOCC Appraisal<br/>WebAnno TSV"] -->|"prepare_socc.py --layer"| B["Flat span JSONL<br/>character offsets"]
    B -->|"appraisal-ner split, seed 13"| C["train / validation / test"]
    C --> D1["T5-small<br/>text-to-text"]
    C --> D2["BERT-base<br/>BIO tagging"]
    C --> D3["Qwen2.5-3B<br/>k=8 TF-IDF shots"]
    D1 --> E["Character spans"]
    D2 --> E
    D3 --> E
    E -->|"metrics.py"| F["Exact / partial / boundary-only<br/>P, R, F1 + bootstrap CI"]
    E -->|"analysis.py"| G["Appraisal-aware<br/>error taxonomy"]
    F --> H["cross_layer_analysis.py<br/>pooling, paired tests, figures"]
    G --> H
```

### Systems

| System | Implementation | Input → output |
|---|---|---|
| **T5-small** (`models/t5.py`) | fine-tuned seq2seq, prefix `extract appraisal: `, 4 beams | text → `label = span ; label = span` (or `none`); generated strings are aligned left to right to character offsets, unalignable ones are dropped and counted |
| **BERT-base** (`models/bert.py`, `bio.py`) | `bert-base-uncased` token classification | word-pieces → BIO tags; tags are merged back to character spans via fast-tokenizer offsets |
| **LLM few-shot** (`models/llm.py`) | `Qwen/Qwen2.5-3B-Instruct`, no training | k = 8 TF-IDF-nearest training comments as demonstrations; JSON answers parsed defensively |

All three emit character spans, so every system is scored by identical code.
Training settings of the reported runs: seed 13; T5 lr 3e-4, BERT lr 5e-5, batch 16, up to 15
epochs, early stopping patience 3 on validation loss (best checkpoint reloaded), 256 source/target
tokens, fp32, one Tesla T4. The exact configurations are stored in `results/<layer>/configs/`.

### Evaluation protocol (`metrics.py`)

| View | A prediction counts as correct if … |
|---|---|
| **Exact** | start, end and label all match |
| **Partial** | label matches and character IoU ≥ 0.5 |
| **Boundary-only** | start and end match, label ignored |

- Matching is **one-to-one** (greedy by IoU): a prediction is never credited twice.
- Micro, macro and per-label precision/recall/F1.
- **Document-level percentile bootstrap** 95% CIs (1,000 resamples, seed 13); **paired** bootstrap
  (10,000 resamples) with Holm correction for system comparisons.
- Gold-by-predicted label confusion matrices, with `<none>` for missed and spurious spans.

### Error taxonomy (`analysis.py`)

Every span receives one type: `correct`, `boundary_error`, `label_confusion_within_system`,
`label_confusion_across_systems`, `missed` or `spurious`. The tool finds and counts the cases;
the linguistic interpretation of *why* they occur is the analytic step that follows and is
kept apart from the counts (see the report).

---

## Data and the two-layer design

**Corpus.** SOCC Appraisal annotations (Kolhatkar et al., 2020): 1,043 de-duplicated English news
comments, annotated by two annotators with curation. Attitude (`affect`, `judgement`,
`appreciation`) and Graduation (`force`, `focus`) are annotated; **Engagement is not**.

**Why two runs.** The code accepts flat, non-overlapping spans only, but in SOCC every Graduation
span is stacked inside an Attitude span. A single flat conversion therefore silently removes all
772 Graduation spans. Each layer is instead converted, trained and evaluated separately on the
same documents and the same split, and the results are then compared and pooled.

```mermaid
flowchart TB
    S["SOCC Appraisal<br/>1,043 comments"] --> L1["--layer attitude<br/>5,968 spans retained<br/>10.0% lost to within-layer overlap"]
    S --> L2["--layer graduation<br/>718 spans retained<br/>7.0% lost to within-layer overlap"]
    L1 --> M1["3 systems: Attitude results"]
    L2 --> M2["3 systems: Graduation results"]
    M1 --> X["cross_layer_analysis.py"]
    M2 --> X
    X --> R["pooled two-pass score, nesting analysis,<br/>paired tests, consistency, complementarity"]
```

| | Train | Validation | Test | Notes |
|---|---|---|---|---|
| Comments | 834 | 104 | 105 | identical ids, order and texts in both layers |
| Attitude spans | 4,776 (affect 156 · appreciation 2,512 · judgement 2,108) | 571 | 621 (21 · 319 · 281) | phrase/clause sized |
| Graduation spans | 550 (focus 89 · force 461) | 85 | 83 (16 · 67) | 77% to 84% single words; 62% of comments have none |

The corpus text is **not** redistributed here (see [Licence](#licence-and-data-policy)).
Details: [`docs/dataset_card.md`](docs/dataset_card.md). Input archive SHA-256:
`19e504f32d398e98ea43b2cd3fa947f0a3f5a5bf18467f95455ce40f7da6f171`.

### Data format

JSONL, one document per line, character offsets (`text[start:end]`), flat spans:

```json
{"id": "s1", "text": "The committee's decision was reckless and deeply unfair.",
 "spans": [{"start": 29, "end": 37, "label": "judgement"},
           {"start": 42, "end": 48, "label": "force"},
           {"start": 49, "end": 55, "label": "judgement"}]}
```

`data/sample/sample.jsonl` is a tiny synthetic file for smoke tests; it is **not** the research data.
(The example mixes layers for illustration; in the study each run holds one layer.)

---

## Quickstart

```bash
git clone https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances
cd T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances
python -m venv .venv && source .venv/bin/activate

pip install -e ".[train,dev]"        # core + PyTorch/Transformers + test tools
# pip install -e ".[dev]"            # evaluation only (no GPU stack)
# pip install -e ".[analysis,dev]"   # cross-layer analysis (adds numpy, matplotlib)

pytest -q                            # runs without a GPU or model downloads
```

Run one system on any flat-span JSONL data:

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

The baselines use the same commands with `configs/bert_baseline.yaml` and `configs/llm_fewshot.yaml`
(the LLM approach has no `train` step).

---

## Reproducing the study

Three levels, from cheapest to most expensive.

### Level 1: inspect the stored results (no data, no GPU)

Everything is in [`results/`](results/README.md): original run outputs for both layers (metrics,
confusion matrices, error analyses, training logs, configs, metadata), 32 analysis tables and
8 figures. [`results/MANIFEST.csv`](results/MANIFEST.csv) lists the SHA-256 of every file.

### Level 2: regenerate all tables and figures (SOCC text needed, no GPU)

The stored predictions hold document ids and spans only; the analysis re-attaches text from the
gold test files and first **re-verifies every stored metric**, aborting if anything differs.

```bash
# 1. SOCC: download the "Annotated/Appraisal" folder (about 14 MB) from
#    https://github.com/sfu-discourse-lab/SOCC and zip it as Appraisal.zip

# 2. Rebuild the flat splits for each layer
for L in attitude graduation; do
  python scripts/prepare_socc.py --input Appraisal.zip --layer $L --output data/raw/$L/appraisal.jsonl
  appraisal-ner split --input data/raw/$L/appraisal.jsonl --out-dir data/processed/$L --seed 13
done

# 3. Analysis
pip install -e ".[analysis,dev]"
make analysis      # python scripts/cross_layer_analysis.py --data-root data/processed --results-root results
```

The splits are byte-identical to those of the stored runs (check against
`results/<layer>/data/split_ids.csv` and `results/PROVENANCE_hashes.csv`). Tables and figures are
deterministic: a repeated run reproduces every file byte for byte.

### Level 3: retrain and re-predict (GPU)

The configurations of the reported runs are stored in `results/<layer>/configs/`. They expect the
split in `data/processed/` and write to `outputs/`; the loop below redirects both per layer
(run Level 2 step 2 first).

```bash
mkdir -p outputs
for L in attitude graduation; do
  for S in t5 bert llm; do
    cfg=outputs/cfg_${L}_${S}.yaml
    sed "s#data/processed/#data/processed/$L/#; s#output_dir: outputs/#output_dir: outputs/$L/#" \
        results/$L/configs/colab_$S.yaml > $cfg
    if [ "$S" != llm ]; then appraisal-ner train --config $cfg; fi
    appraisal-ner predict --config $cfg --split test
  done
done
# then score each outputs/<layer>/<system>/predictions_test.jsonl with `appraisal-ner evaluate`
```

GPU training is not bit-wise deterministic, so retrained numbers will differ slightly from those
in `results/`; how much is measured in [`docs/huggingface.md`](docs/huggingface.md) (at most 0.016 exact micro-F1 for the four
models, and none for BERT on Graduation). The reported runs used a Tesla T4, `transformers` 4.57.6 and repository commit
`775aecc7` (full package list in `results/<layer>/metadata/pip_freeze.txt`).

---

## Validity, provenance and limitations

**Provenance notes** (documented in full in Section 3 of the [report](docs/analysis_report.md)):

- The Attitude run used an earlier notebook revision than the Graduation run (a joint conversion
  with Attitude priority); its retained Attitude spans are those of an Attitude-only conversion.
- BERT was trained twice in the Graduation run (the second overwrote the first). The stored
  metrics reproduce exactly from the stored predictions, but which training produced them cannot
  be determined from the files.
- On Graduation, T5 generated 172 strings that could not be aligned to the text, against 62 aligned
  spans; the cause was not investigated.

**Limitations**

- **One seed, one split.** Intervals cover test-sample variability only, not training variance.
  The Graduation test set has 83 spans in 42 comments (16 `focus`); `affect` has 21 test spans.
- **Flat spans.** 10.0% (Attitude) and 7.0% (Graduation) of annotated spans are lost to
  within-layer overlaps, and stacked Attitude + Graduation items cannot be output by one model.
- **Annotation reliability.** The SOCC authors report raw agreement on Attitude category of 81%,
  but only **41% and 45% for Graduation**. These figures are not comparable to F1, and no human
  span-level ceiling is available. Some "false positives" on Graduation may be missed annotations.
- **Systems are lightly tuned.** One configuration per system, no hyper-parameter search, one
  3B-parameter LLM with one prompt. The LLM result is not an upper bound for in-context learning.
- **Truncation.** T5 and BERT truncate at 256 tokens; four test comments exceed 1,000
  characters (T5 recovers none of the 22 gold spans that start beyond character 1,000).
- **Domain.** Canadian news-comment threads; no Engagement annotation; no target annotation.
- **Exploratory analyses** (marked above) were chosen after inspecting the data.

---

## Repository layout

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
configs/         one YAML per system (defaults)
scripts/
  prepare_socc.py           SOCC WebAnno TSV -> flat JSONL (--layer both|attitude|graduation)
  cross_layer_analysis.py   verification, pooling, paired tests, cross-layer analysis, figures
  hf_release.py             Hub release: ingest, verify, replication analysis, model/dataset cards, results manifest
results/
  attitude/  graduation/    stored runs (metrics, predictions without text, logs, configs, metadata)
  analysis/                 32 tables, 8 figures, summary.json
  hf_release/               mirrored Hub metadata of the four released models + replication/resource analysis (8 tables, 6 figures)
  MANIFEST.csv  PROVENANCE_hashes.csv  NOTICE.md  README.md
hub/                        generated Hugging Face model and dataset cards, figures, manifest revisions
docs/
  analysis_report.md        methods, results, interpretation, limitations
  huggingface.md            the Hub release: provenance, replication, resource profile, verification
  dataset_card.md           corpus, conversion, statistics, licensing
  model_card.md             systems, training procedure, results, failure modes
tests/                      unit tests (no GPU needed), also run in CI
```

| Document | Read it for |
|---|---|
| [`docs/analysis_report.md`](docs/analysis_report.md) | the full analysis: every table, test and caveat behind the findings above |
| [`docs/dataset_card.md`](docs/dataset_card.md) | label set, conversion rules, flattening losses, annotation process, agreement |
| [`docs/huggingface.md`](docs/huggingface.md) | the released models: where the weights come from, replication across training runs, resource profile, how to verify |
| [`docs/model_card.md`](docs/model_card.md) | systems, hyper-parameters, intended use, failure modes |
| [`results/README.md`](results/README.md) | file-by-file guide to the stored results and the changes made to the original run files |

---

## Suggested directions

- **Seeds and cross-validation** to estimate training variance and to settle T5 vs. BERT on Graduation (the Hub re-runs only
  measured GPU non-determinism at one fixed seed).
- **A hosted demo** (a Space) for the four models; not built.
- **A joint or hierarchical formulation** (Attitude spans, then Graduation as an attribute or
  nested span), evaluated against the two-pass pipeline reported here.
- **Class-balanced training or label-specific decoding** so that `affect` and `focus` are predicted at all.
- **Span-level inter-annotator agreement** on the SOCC curation files, to put a ceiling on the scores.
- **Target information** to help separate *judgement* from *appreciation*.

---

## Citation

If you use this code or the results, please cite the repository (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{ramezani_appraisal_ner,
  author  = {Ramezani, Mohammadreza},
  title   = {appraisal-ner: span extraction of Appraisal Theory categories},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances}
}
```

and the corpus and framework it builds on:

```bibtex
@article{kolhatkar2020socc,
  author  = {Kolhatkar, Varada and Wu, Hanhan and Cavasso, Luca and Francis, Emilie and Shukla, Kavan and Taboada, Maite},
  title   = {The {SFU} Opinion and Comments Corpus: A corpus for the analysis of online news comments},
  journal = {Corpus Pragmatics},
  volume  = {4},
  number  = {2},
  year    = {2020}
}

@book{martin2005appraisal,
  author    = {Martin, J. R. and White, P. R. R.},
  title     = {The Language of Evaluation: Appraisal in English},
  publisher = {Palgrave Macmillan},
  year      = {2005}
}
```

## Licence and data policy

The **code** is released under the [MIT licence](LICENSE). The **SOCC corpus** is licensed separately
under CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike) and its comment text is not
redistributed here: stored predictions contain document ids and spans only. The
`error_analysis.md` files under `results/` quote short test-comment excerpts and are shared under
the corpus licence ([`results/NOTICE.md`](results/NOTICE.md)). Do not commit SOCC text to this
repository (`data/raw/` and `data/processed/` are git-ignored).
