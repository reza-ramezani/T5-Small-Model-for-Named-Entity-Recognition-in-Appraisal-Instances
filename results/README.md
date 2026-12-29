# results/

Stored outputs of the two SOCC runs (one per Appraisal layer) and the aggregated analysis.
Original run files are preserved byte for byte, with the exceptions listed under *Modifications*.
`MANIFEST.csv` lists the size and SHA-256 of every file in this folder (regenerate with
`python scripts/hf_release.py manifest`; a test fails if it is out of date. `.gitattributes` pins LF line endings so that hashes are
stable across platforms).

```
results/
  MANIFEST.csv                 size and SHA-256 of every file below (except itself)
  PROVENANCE_hashes.csv        SHA-256 of the original run files (incl. those not delivered)
  NOTICE.md                    licence of derived data
  attitude/   graduation/      one folder per layer, identical structure
    README_RESULTS.md          the notebook's own description of the run
    ORIGINAL_MANIFEST.csv      the notebook's manifest of the original zip (lists files not kept here)
    results_summary.csv        one row per system: exact/partial/boundary-only P, R, F1, TP/FP/FN, CIs
    per_label_scores.csv       per-label scores for every system and match type
    configs/                   the three YAML configs actually used
    metadata/                  run_metadata.json, dataset_stats.json, training_summary.json, pip_freeze.txt
    data/                      conversion_report.json, split_ids.csv (document id per split)
    run_logs/run.log           alignment / parsing counts of the run
    notebook/                  the executed Colab notebook of the run
    systems/{t5-small,bert-base,llm-fewshot}/
      predictions_test.jsonl   predicted spans per test document (ids and spans only)
      eval/                    metrics.json, report.md, confusion.csv, error_analysis.md
      train/                   train_log.csv/json, trainer_state.json (t5-small and bert-base)
  hf_release/                  Hub release metadata and its analysis (see hf_release/README.md)
  analysis/                    produced by scripts/cross_layer_analysis.py
    summary.json               seeds, resamples, reproduction status, figure list
    tables/01_...32_*.csv      see below
    figures/fig1_...fig8_*.png
```

## Analysis tables (`analysis/tables/`)

| No. | File | Content | Status |
|---|---|---|---|
| 01-02 | integrity_checks, stored_metrics_reproduction | cross-run checks; recomputation of all stored metrics (max abs. diff 0) | confirmatory |
| 03-05 | main_results, macro_f1_five_labels, per_label_results | P/R/F1 + bootstrap CIs per layer, pooled two-pass, per label | confirmatory |
| 06 | paired_system_comparisons | paired bootstrap F1 differences, raw and Holm p | confirmatory |
| 07-09 | error_taxonomy, prediction_volume, label_confusions_within_system | error types, predicted/gold ratios, label confusions | descriptive |
| 10-12 | recall_by_span_length, span_length_statistics, recall_by_start_offset | length and position effects | descriptive |
| 13-18 | graduation_attitude_relations, host_labels, rate_by_host_label, independence_tests, per_comment_associations, comment_level_counts | gold Attitude-Graduation structure | descriptive / exploratory tests |
| 19-22 | prediction_consistency_orphans, consistency_filter_effect, document_difficulty_correlation, empty_document_firing | cross-layer prediction consistency | exploratory |
| 23-24 | system_complementarity, majority_vote_ensemble | oracle coverage and vote ensemble | exploratory |
| 25-28, 32 | lexicon baseline, validation grid, top strings, string coverage, lexicon vs. neural | lexical reference baseline | exploratory |
| 29-30 | training_summary, training_curves | per-epoch losses | descriptive |
| 31 | dataset_splits | split sizes and label counts | descriptive |

Figures: 1 main results, 2 per-label F1, 3 error taxonomy, 4 training curves, 5 recall by span
length, 6 Graduation hosts, 7 prediction volume, 8 complementarity.

## Modifications to the original run files

1. `predictions_test.jsonl`: the `text` field was removed (licence); ids, order and spans are
   unchanged. SHA-256 of original and delivered files: `PROVENANCE_hashes.csv`.
2. `MANIFEST.csv` of each run was renamed `ORIGINAL_MANIFEST.csv`, `data/raw/appraisal.report.json`
   became `data/conversion_report.json`, notebooks were renamed without spaces/parentheses.
   Contents unchanged.
3. Not delivered: converted text data (`data/raw`, `data/processed`), `training_args.bin` (pickle),
   model weights, and the duplicate `run.log` at the root of the Attitude zip. Their hashes are
   in `PROVENANCE_hashes.csv` or `ORIGINAL_MANIFEST.csv`.

`attitude/` was produced with an earlier notebook revision than `graduation/` (joint conversion,
equivalent Attitude spans) and BERT was trained twice in the graduation run; see
`docs/analysis_report.md`, Section 3.

To regenerate `analysis/`: see the README, section *Re-running the study*.
