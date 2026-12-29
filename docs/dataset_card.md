# Dataset card: SOCC Appraisal annotations (as used by appraisal-ner)

The research data is the Appraisal layer of the **SFU Opinion and Comments Corpus (SOCC)**
(Kolhatkar, Wu, Cavasso, Francis, Shukla & Taboada, 2020). The comment text is **not** included in
this repository (CC BY-NC-SA 4.0); the repository ships the converter, the split ids and the
derived results. `data/sample/sample.jsonl` is a synthetic smoke-test file only.

## Overview
- **Task:** flat span extraction of Appraisal Theory categories (Martin & White, 2005).
- **Language:** English.
- **Domain / genre:** reader comments on news articles (Globe and Mail).
- **Size:** 1,043 comments after de-duplication of the 1,121 originally annotated; 5,968 Attitude
  spans and 718 Graduation spans after flattening (7,406 annotated spans before flattening).
- **Splits:** 834 / 104 / 105 comments (80/10/10), `appraisal-ner split --seed 13`. Identical for
  both layers; ids in `results/<layer>/data/split_ids.csv`.
- **Source and licence:** <https://github.com/sfu-discourse-lab/SOCC>, CC BY-NC-SA 4.0
  (non-commercial, attribution, share-alike).
- **Input used for the stored runs:** `Appraisal.zip`, 13,969,306 bytes, SHA-256
  `19e504f32d398e98ea43b2cd3fa947f0a3f5a5bf18467f95455ce40f7da6f171`; 2,194 `.tsv` files found, 1,043
  used.

## Label set
| Label | System | Layer run | Gloss (repository schema) |
|---|---|---|---|
| affect | Attitude | attitude | emotion or feeling |
| judgement | Attitude | attitude | evaluation of human behaviour against social norms |
| appreciation | Attitude | attitude | evaluation of things, products and processes |
| force | Graduation | graduation | grading of intensity, quantity or extent |
| focus | Graduation | graduation | sharpening or softening of category boundaries |
| contract, expand | Engagement | not annotated in SOCC | never occur |

SOCC polarity (positive/negative/neutral; up/down for Graduation) is dropped by the converter.

## Conversion (`scripts/prepare_socc.py`)
Annotations are WebAnno TSV files (curated annotations), one per comment. Spans are rebuilt as
character offsets, multi-word spans are the union of tokens sharing a `Label[n]` tag.
In SOCC Graduation is stacked inside Attitude spans, and the repository requires flat spans, so the
converter is run **per layer** (`--layer attitude|graduation`). Within a layer, overlapping spans are
resolved by keeping the longer one (then the leftmost). Counts [`results/<layer>/data/conversion_report.json`]:

| | Before flattening | Dropped within layer | Retained |
|---|---|---|---|
| Attitude | 6,634 | 666 (10.0%): appreciation/judgement 286 + 53, appreciation/appreciation 170, judgement/judgement 120, affect 36, other 1 | 5,968 |
| Graduation | 772 | 54 (7.0%): force/focus overlaps | 718 |

A default joint conversion (`--layer both`, Attitude priority) would drop all Graduation spans;
this is why it is not used. The Attitude run reported in `results/attitude` was produced with that
joint conversion (an earlier notebook revision); its retained Attitude spans are those of an
Attitude-only conversion (see `docs/analysis_report.md`, Section 3).

## Distribution (retained spans) [`results/analysis/tables/31_dataset_splits.csv`]
| Layer | Split | Documents | with spans | affect | appreciation | judgement | focus | force |
|---|---|---|---|---|---|---|---|---|
| Attitude | train | 834 | 832 | 156 | 2,512 | 2,108 | | |
| | validation | 104 | 104 | 13 | 297 | 261 | | |
| | test | 105 | 104 | 21 | 319 | 281 | | |
| Graduation | train | 834 | 314 | | | | 89 | 461 |
| | validation | 104 | 43 | | | | 4 | 81 |
| | test | 105 | 42 | | | | 16 | 67 |

Span length: Attitude spans are phrase- or clause-sized (median 3 words for appreciation, 5 for
judgement, 1 for affect), Graduation spans are mostly single words (77% of `force`, 84% of `focus`).
Median comment length is 241 characters over all documents (maximum 4,560). All 718 retained
Graduation spans lie inside exactly one retained Attitude span (685 strictly inside, 33 identical).

## Annotation process (from the corpus paper)
- Two annotators (a research assistant and a supervisor/author) annotated in WebAnno, with a
  curated version used here; guidelines: `guidelines/Appraisal_annotation_guidelines.pdf` in the
  SOCC repository. Graduation is only annotated on material that carries Attitude.
- **Agreement** (two studies of 50 comments each): Cohen's kappa for identical Attitude-type spans
  0.69 and 0.71 (0.72 and 0.71 counting overlapping spans); raw agreement on Attitude category 81%
  and 81%; **Graduation raw agreement 41% and 45%** (no kappa reported).
- The paper's text and its Table 5 disagree on the Graduation totals; the repository uses the
  converted files.

## Known limitations and risks
- Graduation annotation is of low reliability, rare (`focus`: 109 spans in total) and 62% of comments
  have none; `affect` is 3% of Attitude spans.
- Flattening discards 7 to 10% of the spans of each layer.
- Single news-comment genre and source; the commenters are not a representative population and
  comments may contain offensive or political content.
- Spans carry no target or source annotation.
- Annotation is interpretive: scores are bounded by annotator agreement.

## Licensing and ethics
Comments are public news-site comments distributed by the SOCC authors. Derived files in this
repository (offsets, labels, metrics) follow `results/NOTICE.md`. Do not commit the SOCC text.
Non-commercial use only; attribute SOCC and share derived text under the same licence.
