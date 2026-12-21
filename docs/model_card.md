# Model card: appraisal-ner (T5 span extractor)

> Fill in after training. Report only numbers produced by `appraisal-ner evaluate`.

- **Base model:** `t5-small` (60M parameters) fine-tuned for text-to-text span extraction.
- **Intended use:** research on computational analysis of evaluative language. Not intended
  for automated judgement of individuals or for moderation decisions.
- **Training data:** see `dataset_card.md`. Train/validation/test sizes: TODO.
- **Training procedure:** config in `configs/t5_small.yaml`; seed TODO; hardware TODO;
  wall-clock time TODO. Best epoch selected by validation loss.
- **Evaluation:** span-level exact, partial (IoU >= 0.5) and boundary-only micro/macro F1 with
  95% document-level bootstrap intervals; baselines under identical splits.
- **Results:** TODO (link to `outputs/eval/report.md`).
- **Failure modes observed:** TODO (summarise `error_analysis.md`).
- **Limitations:** generated spans must be string-aligned to the source; unalignable
  generations are discarded and counted. Outputs inherit the annotators' interpretive choices.
