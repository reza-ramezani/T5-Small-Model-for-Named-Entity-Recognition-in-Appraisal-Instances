# Hugging Face release

Four fine-tuned models and one split-id dataset accompany this repository on the Hugging Face Hub
(<https://huggingface.co/reza-ramezani>). This page documents what was released, how the weights were obtained,
what was measured and how every claim can be checked. The Hub model cards are generated from the same stored data
(`scripts/hf_release.py cards`, sources in [`hub/`](../hub)), so numbers on the Hub and in this repository cannot drift apart.

| Hub repository | system | layer | exact micro-F1 (test) |
|---|---|---|---|
| [`appraisal-t5-small-attitude`](https://huggingface.co/reza-ramezani/appraisal-t5-small-attitude) | T5-small | Attitude | 0.254 [0.211, 0.297] |
| [`appraisal-bert-base-attitude`](https://huggingface.co/reza-ramezani/appraisal-bert-base-attitude) | BERT-base | Attitude | 0.153 [0.126, 0.182] |
| [`appraisal-t5-small-graduation`](https://huggingface.co/reza-ramezani/appraisal-t5-small-graduation) | T5-small | Graduation | 0.191 [0.110, 0.270] |
| [`appraisal-bert-base-graduation`](https://huggingface.co/reza-ramezani/appraisal-bert-base-graduation) | BERT-base | Graduation | 0.320 [0.223, 0.413] |
| [`socc-appraisal-splits`](https://huggingface.co/datasets/reza-ramezani/socc-appraisal-splits) (dataset) | document ids, counts and hashes only | both | none (no text) |

The retrieval-augmented LLM is not released: it is a prompting pipeline around a public model, with no weights of its own.

## Where the weights come from

The checkpoints of the original runs were only kept on a Google Drive that is no longer accessible. The released weights are
therefore a **re-run of the same code, configuration, seed and split**, executed by a dedicated packaging notebook (kept outside
this repository). Facts that were checked automatically inside the notebook (every one of the 18 to 22 checks per model passed; stored in
`results/hf_release/models/<repo>/provenance/checks.json`):

- the Appraisal archive has the published size and SHA-256 (`19e504f3...`);
- converted data and split ids are **byte-identical** to the published ones;
- the training configuration equals the published one except for the data and output paths (`config_diff.json`);
- `src/` and `configs/` are identical to the commit of the published runs (`775aecc`);
- repeating a prediction with fixed weights is byte-identical;
- the packaged folder, reloaded on its own, reproduces the test predictions byte-for-byte.

Because training on a GPU is not bit-reproducible, the re-run is compared with the published run in the next section instead of
being declared identical.

## Replication: what repeated training runs tell us

The Attitude layer was run to completion **twice** in one Colab session (two earlier attempts stopped within seconds, before any
training, with `ModuleNotFoundError: appraisal_ner`; see the event log). The first run's weights were overwritten, but its
complete evaluation output is in the notebook log, which `hf_release.py` parses. Attitude therefore has **three** trainings with
the same seed and configuration (published, re-run 1, re-run 2 = released), Graduation has two.

| layer | system | run | exact F1 | 95 % CI | partial F1 | boundary-only F1 | unalignable (T5) |
|---|---|---|---:|---:|---:|---:|---:|
| Attitude | T5-small | published | 0.247 | [0.208, 0.289] | 0.357 | 0.347 | 23 |
| Attitude | T5-small | re-run 1 (earlier, from log) | 0.253 | [0.210, 0.298] | 0.359 | 0.356 | 16 |
| Attitude | T5-small | re-run (released weights) | 0.254 | [0.211, 0.297] | 0.369 | 0.351 | 21 |
| Attitude | BERT-base | published | 0.151 | [0.126, 0.175] | 0.273 | 0.183 | - |
| Attitude | BERT-base | re-run 1 (earlier, from log) | 0.147 | [0.121, 0.172] | 0.269 | 0.184 | - |
| Attitude | BERT-base | re-run (released weights) | 0.153 | [0.126, 0.182] | 0.267 | 0.184 | - |
| Graduation | T5-small | published | 0.207 | [0.130, 0.297] | 0.262 | 0.276 | 172 |
| Graduation | T5-small | re-run (released weights) | 0.191 | [0.110, 0.270] | 0.268 | 0.242 | 265 |
| Graduation | BERT-base | published | 0.320 | [0.223, 0.413] | 0.365 | 0.387 | - |
| Graduation | BERT-base | re-run (released weights) | 0.320 | [0.223, 0.413] | 0.365 | 0.387 | - |

Scores of "re-run 1" are read from the log and rounded to three decimals; its prediction file no longer exists.
Intervals are 95 % document-level bootstrap intervals (1,000 resamples, seed 13).

**Findings** (all from `results/hf_release/analysis/tables/H02` and `H03`):

1. **Identical configuration and seed give different models on a GPU, but the differences are small relative to the uncertainty.**
   The three Attitude trainings differ by at most 0.007 exact micro-F1 (T5) and 0.006 (BERT); the mean CI half-widths are about 0.04
   and 0.03. Graduation T5 differs by 0.016 against a half-width of 0.08.
2. **BERT-base on Graduation is reproduced exactly:** all 105 test predictions are identical and the validation loss curve coincides
   to within 1e-5 at every epoch. (This also resolves a doubt about the original run, in which this model had been trained twice.)
3. **Aggregate scores hide span-level churn.** Even where the micro-F1 differs by 0.002 to 0.007, only 27 to 50 of 105 comments have
   identical predictions for the Attitude models and span-level agreement between runs is 0.74 to 0.75 F1. Differences between two
   systems of the same size as this churn should not be interpreted.
4. **The T5 Graduation model is the least stable and the least trustworthy.** Its unalignable generated strings rose from 172 to 265
   (83 gold spans in the test set), and 21 of 105 comments changed predictions. The scores stay inside each other's intervals.

| layer | system | identical documents | spans in both | published only | re-run only | agreement F1 | exact-F1 difference [95 % CI] | bootstrap p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Attitude | T5-small | 50 / 105 | 371 | 127 | 120 | 0.750 | +0.007 [-0.017, +0.031] | 0.567 |
| Attitude | BERT-base | 27 / 105 | 769 | 268 | 283 | 0.736 | +0.002 [-0.009, +0.014] | 0.666 |
| Graduation | T5-small | 84 / 105 | 50 | 12 | 24 | 0.735 | -0.016 [-0.070, +0.034] | 0.537 |
| Graduation | BERT-base | 105 / 105 | 98 | 0 | 0 | 1.000 | +0.000 [+0.000, +0.000] | 1.000 |

"Agreement F1" treats the published run's test spans as reference and the re-run's as prediction (exact boundaries and label);
the difference interval is a **paired** bootstrap over test documents (2,000 resamples, seed 13).

![replication](../results/hf_release/analysis/figures/figH1_replication.png)
![training dynamics](../results/hf_release/analysis/figures/figH2_training_dynamics.png)
![run agreement](../results/hf_release/analysis/figures/figH5_run_agreement.png)

What this does **not** show: it is not a multi-seed study. All trainings use seed 13 and the same split; they measure GPU-level
non-determinism, not the sensitivity to seeds or splits, which would be larger. A seed sweep is proposed future work, not done.

## Resource profile

Measured during the released runs on a shared Colab Tesla T4 (15 GB), fp32, transformers 4.57.6, torch 2.14.1+cu130.

| layer | system | parameters | weights MiB | train s | epochs | FLOPs (Trainer est.) | peak GPU MiB | GPU Wh | mean util. % | predict docs/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Attitude | T5-small | 60,506,624 | 231 | 440 | 9 | 4.60e+14 | 9,689 | 5.80 | 48 | 2.6 |
| Attitude | BERT-base | 108,897,031 | 415 | 343 | 5 | 4.80e+14 | 4,537 | 4.45 | 46 | 5.9 |
| Graduation | T5-small | 60,506,624 | 231 | 112 | 6 | 3.05e+14 | 3,571 | 1.58 | 59 | 3.8 |
| Graduation | BERT-base | 108,895,493 | 415 | 260 | 6 | 5.72e+14 | 4,539 | 4.04 | 70 | 6.0 |

Definitions (identical in the model cards):

- **train s**: wall-clock of the whole `appraisal-ner train` process, including data loading, per-epoch evaluation and checkpoint writing.
- **FLOPs**: `total_flos` reported by the Hugging Face Trainer, an approximation (6 x tokens x non-embedding parameters).
- **peak GPU MiB**: maximum `memory.used` of `nvidia-smi` sampled every 2 s; includes the CUDA context and PyTorch's cached memory.
- **GPU Wh**: trapezoid integral of `power.draw` over the samples; GPU board only, no CPU, host or cooling.
- **predict docs/s**: 105 test comments divided by the wall-clock of the whole `appraisal-ner predict` process (start-up and model
  loading included, batch size 32). It is an end-to-end figure, not a steady-state throughput benchmark.
- **parameters**: sum of tensor sizes in the safetensors header (`model.safetensors`).

Caveats that matter when reading them:

- **One run each, shared hardware.** The same notebook trained the same Attitude models twice: T5 took 334 s and then 440 s,
  BERT 240 s and then 343 s (+32 % and +43 %), so wall-clock numbers carry tens of percent of noise.
  The GPU reached 81 to 83 C in every run, which may be a factor (thermal behaviour was not studied).
- **Training time is dominated by evaluation and checkpointing as much as by gradient steps:** GPU utilisation comes in bursts, one per
  epoch, with idle gaps between them (figure below), and mean utilisation is only 46 to 71 %. The attribution of the gaps to
  evaluation and checkpoint writing is inferred from the schedule and was not profiled.
- Peak memory of the T5 Attitude run (9.7 GB) is much higher than that of T5 Graduation (3.6 GB). The runs differ in target length
  (16 versus 0 truncated targets in training); a causal analysis was not made.
- Energy and compute are comparable between rows of the same table, not with other publications.

| layer | system | complete run | started | train time / error |
|---|---|---|---|---|
| Attitude | bert-base | 1 | 19:14:55 UTC | 240 s |
| Attitude | t5-small | 1 | 19:14:55 UTC | 334 s |
| Attitude | bert-base | 2 | 19:44:30 UTC | 343 s |
| Attitude | t5-small | 2 | 19:44:30 UTC | 440 s |
| Attitude | - | failed attempt | 19:10:50 UTC | ModuleNotFoundError: No module named 'appraisal_ner' |
| Attitude | - | failed attempt | 19:14:42 UTC | ModuleNotFoundError: No module named 'appraisal_ner' |
| Graduation | bert-base | 1 | 19:30:02 UTC | 261 s |
| Graduation | t5-small | 1 | 19:30:02 UTC | 112 s |

![resource profile](../results/hf_release/analysis/figures/figH3_resource_profile.png)
![GPU utilisation](../results/hf_release/analysis/figures/figH4_gpu_utilisation.png)

## Verifying the release

```bash
# 1. the metadata mirrored in this repository matches the manifests written when the models were packaged
python scripts/hf_release.py verify
# 2. the live Hub repositories against the manifests they carry (needs `pip install huggingface_hub` and network, no token)
python scripts/hf_release.py check-hub
# 3. after cloning the four Hub repositories (git lfs) next to each other, include the weights and tokenizers
python scripts/hf_release.py verify --weights-dir /path/to/hub_clones
# 4. regenerate every table, figure and card from the stored data (needs data/processed, see README "Reproducing the study")
python scripts/hf_release.py analyze --data-root data/processed
python scripts/hf_release.py cards
```

Line endings: the notebook wrote its csv files with CRLF, and git stores them with LF (`.gitattributes`). `verify` therefore accepts a
text file if converting its LF endings back to CRLF reproduces the recorded hash; binary files must match exactly.

`MANIFEST.json` of each Hub repository lists the SHA-256 and size of every file, including the weights. The card, the figures
and the manifest were revised after the first upload (revision 2 records the hash of revision 1). The weights hash of
`appraisal-t5-small-attitude` was compared with the file served by the Hub when the release was reviewed; the other three weights files were not hash-checked.

## Tooling

| piece | what it does | tests |
|---|---|---|
| `scripts/hf_release.py ingest` | unpacks the two metadata archives (zip-slip safe), checks the layout and every file against `MANIFEST.json` | `tests/test_hf_release.py` |
| `... verify` | re-hashes the mirrored release (and, optionally, local copies of the weights) | |
| `... analyze` | replication, paired agreement, validation-loss curves, error taxonomy, truncation and alignment, resource profile; 8 tables and 6 figures | log parser and stored-data consistency tests |
| `... cards` | model cards, dataset card, per-model figures, manifest revision, written to `hub/` | card rendered from stored data is tested against `metrics.json` |
| `... check-hub` | compares the live Hub repositories with their `MANIFEST.json` (revision, file presence and sizes, LFS SHA-256, card hash, figures, dataset files) | unit tests with a fake Hub |
| `... manifest` | rewrites `results/MANIFEST.csv` | a test fails if any results file differs from the manifest |

Cross-checks built into `analyze`: the error taxonomy recomputed from gold data and predictions must equal the one stored with the
release (it raises otherwise), the parsed log scores of the released run must equal `metrics.json`, and the published and
re-run predictions must refer to the same test ids.

## Updating the Hub repositories

The cards and figures in [`hub/`](../hub) are the files to upload (weights are not touched):

```bash
for r in appraisal-t5-small-attitude appraisal-bert-base-attitude appraisal-t5-small-graduation appraisal-bert-base-graduation; do
  hf upload reza-ramezani/$r hub/models/$r . --commit-message "Model card, figures and manifest revision 2"
done
hf upload reza-ramezani/socc-appraisal-splits hub/datasets/socc-appraisal-splits . --repo-type dataset
```

## Status of claims

| claim | status |
|---|---|
| weights reproduce the published setup (data, config, code, seed) | verified automatically, see above |
| scores equal the published ones | **not** identical for three of four models; differences are inside the confidence intervals (`H02`, `H03`) |
| BERT-Graduation reproduces exactly | verified (105/105 identical predictions) |
| resource numbers | measured once per model on shared hardware; indicative |
| robustness to seeds and splits | **not studied** |
| Spaces demo, quantisation or latency on other hardware | not done |
