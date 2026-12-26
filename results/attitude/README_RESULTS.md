# appraisal_ner_run_20261223_225135

- `results_summary.csv` – one row per system: exact / partial / boundary-only micro and macro P, R, F1, TP/FP/FN, bootstrap CIs
- `per_label_scores.csv` – per-label P, R, F1, TP/FP/FN for every match type and system
- `systems/<system>/eval/` – metrics.json, report.md, confusion.csv, error_analysis.md (repository output)
- `systems/<system>/predictions_test.jsonl` – predicted spans for every test document
- `systems/<system>/train/` – per-epoch training and validation loss (train_log.csv/json, trainer_state.json), training_args.bin
- `metadata/` – run_metadata.json (settings, versions, GPU, repo commit, input file hash, configs), dataset_stats.json (conversion report, split counts, representation ceilings, truncation), training_summary.json, pip_freeze.txt
- `data/` – converted dataset and the exact train/validation/test split; `configs/` – the YAML configs used
- `run_logs/run.log` – log lines from the run (alignment, dropped-label and unparseable-answer counts)
- `models/` – final fine-tuned weights (Drive copy only; not in the small zip)
- `MANIFEST.csv` – every saved file with size and SHA-256

Not recorded by the repository code: the raw text the few-shot LLM generated for each comment (only the parsed spans are kept), and the Trainer's console progress bars (the loss history is in train_log.csv).