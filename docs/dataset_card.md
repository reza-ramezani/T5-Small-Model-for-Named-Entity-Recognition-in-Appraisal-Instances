# Dataset card: Appraisal span annotations

> Fill in every `TODO` before publishing. Delete this note afterwards.
> Do **not** commit raw social-media or copyrighted text you do not have the right to
> redistribute; publish IDs/URLs or derived statistics instead.

## Overview
- **Task:** flat span extraction of Appraisal Theory categories (Martin & White, 2005).
- **Language(s):** TODO
- **Domain / genre:** TODO (e.g. political speeches, news posts)
- **Size:** TODO documents / TODO spans / TODO tokens
- **Splits:** TODO (produced with `appraisal-ner split --seed 13`)

## Label set
| Label | System | Definition used by annotators |
|---|---|---|
| affect | Attitude | TODO |
| judgement | Attitude | TODO |
| appreciation | Attitude | TODO |
| contract | Engagement | TODO |
| expand | Engagement | TODO |
| force | Graduation | TODO |
| focus | Graduation | TODO |

Remove or rename rows to match your scheme; the code derives the label set from the data.

## Annotation process
- **Guidelines:** TODO (link or summarise; state how inscribed vs. invoked appraisal,
  polarity, targets/sources and nested or overlapping items were handled).
- **Annotators:** TODO (number, expertise, training).
- **Flat spans:** overlapping or nested annotations are not supported by this package.
  State how overlaps in your scheme were resolved.
- **Agreement:** TODO (e.g. span-level F1 between annotators, Cohen's kappa on labels of
  matched spans, how many documents were double-annotated).

## Distribution
TODO: label counts per split (`appraisal-ner validate --data ...` prints totals).

## Known limitations and risks
TODO: domain specificity, annotator subjectivity (appraisal is interpretive), class imbalance,
any political or demographic skew in the source material.

## Licensing and ethics
TODO: source licence, consent/terms of service, anonymisation.
