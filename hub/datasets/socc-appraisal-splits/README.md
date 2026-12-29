---
license: cc-by-nc-sa-4.0
language:
- en
pretty_name: SOCC Appraisal split ids (appraisal-ner)
task_categories:
- token-classification
size_categories:
- 1K<n<10K
tags:
- appraisal-theory
- split-ids
- reproducibility
- no-text
configs:
- config_name: attitude
  data_files:
  - split: train
    path: attitude/train.csv
  - split: validation
    path: attitude/validation.csv
  - split: test
    path: attitude/test.csv
- config_name: graduation
  data_files:
  - split: train
    path: graduation/train.csv
  - split: validation
    path: graduation/validation.csv
  - split: test
    path: graduation/test.csv
---

# SOCC Appraisal: document splits and fingerprints (appraisal-ner)

This repository holds **no comment text**. It is the reproducibility companion of the
[appraisal-ner](https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances) study and of the four models
[`reza-ramezani/appraisal-t5-small-attitude`](https://huggingface.co/reza-ramezani/appraisal-t5-small-attitude),
[`-bert-base-attitude`](https://huggingface.co/reza-ramezani/appraisal-bert-base-attitude),
[`-t5-small-graduation`](https://huggingface.co/reza-ramezani/appraisal-t5-small-graduation) and
[`-bert-base-graduation`](https://huggingface.co/reza-ramezani/appraisal-bert-base-graduation).

It contains what is needed to rebuild the *exact* train / validation / test split from the original corpus, and to prove that you
did: the document ids of every split, the label counts, and SHA-256 fingerprints of the archive and of the converted files.

## Why no text

The annotated comments come from the **SFU Opinion and Comments Corpus (SOCC)**, released under CC BY-NC-SA 4.0
(<https://github.com/sfu-discourse-lab/SOCC>). This repository ships only ids, counts and hashes; the text stays with the original
distribution.

## Contents

| path | content |
|---|---|
| `attitude/{train,validation,test}.csv`, `graduation/...` | one column `id`: SOCC document id, in the order used by the experiments |
| `statistics.json` | documents, spans, label counts, span-length and comment-length statistics per layer and split |
| `fingerprints.json` | SHA-256 of `Appraisal.zip` and of every converted split file, plus the conversion counts |
| `conversion_report_<layer>.json` | what `scripts/prepare_socc.py` found, kept and dropped |

| layer | split | comments | with spans | spans | label counts |
|---|---|---:|---:|---:|---|
| attitude | train | 834 | 832 | 4776 | affect 156, appreciation 2512, judgement 2108 |
| attitude | validation | 104 | 104 | 571 | affect 13, appreciation 297, judgement 261 |
| attitude | test | 105 | 104 | 621 | affect 21, appreciation 319, judgement 281 |
| graduation | train | 834 | 314 | 550 | focus 89, force 461 |
| graduation | validation | 104 | 43 | 85 | focus 4, force 81 |
| graduation | test | 105 | 42 | 83 | focus 16, force 67 |

Both layers use the **same** 834 / 104 / 105 comment split (seed 13, ratios 0.8 / 0.1 / 0.1, `appraisal-ner split`).
Graduation is nested inside Attitude in SOCC; the repository requires flat spans, so each layer is converted and trained separately
(overlapping spans within a layer: the longer one is kept; 10.0 % of Attitude and 7.0 % of Graduation spans are dropped).

## Rebuild and verify

```bash
git clone https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances && cd T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances && pip install -e ".[train,analysis]"
python scripts/prepare_socc.py --input Appraisal.zip --layer attitude --output data/raw/attitude.jsonl
appraisal-ner split --input data/raw/attitude.jsonl --out-dir data/processed/attitude --seed 13 --ratios 0.8 0.1 0.1
sha256sum data/processed/attitude/*.jsonl   # compare with fingerprints.json
```

The input archive is the zipped `Annotated/Appraisal` folder of SOCC: 13,969,306 bytes, SHA-256
`19e504f32d398e98ea43b2cd3fa947f0a3f5a5bf18467f95455ce40f7da6f171`.

```python
from datasets import load_dataset
ids = load_dataset("reza-ramezani/socc-appraisal-splits", "attitude")   # DatasetDict with train / validation / test
```

## Annotation and its limits

Two annotators curated Appraisal annotations in WebAnno. In the corpus paper, raw agreement was about 81 % for Attitude type
and 41 to 45 % for Graduation, and Graduation is rare (62 % of comments have none). Engagement (`contract`, `expand`) is not annotated.
See the [dataset card in the repository](https://github.com/reza-ramezani/T5-Small-Model-for-Named-Entity-Recognition-in-Appraisal-Instances/blob/main/docs/dataset_card.md) for the full discussion.

## Licence and citation

CC BY-NC-SA 4.0 (inherited from SOCC). Cite the corpus (Kolhatkar, Wu, Cavasso, Francis, Shukla and Taboada, 2020,
*Corpus Pragmatics* 4(2)) and the study repository.
