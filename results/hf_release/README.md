# results/hf_release/

Metadata of the four models released on the Hugging Face Hub (`reza-ramezani/appraisal-{t5-small,bert-base}-{attitude,graduation}`),
mirrored here without the weights, plus the analysis that compares the re-run with the published runs.
Overview and findings: [`docs/huggingface.md`](../../docs/huggingface.md).

```
hf_release/
  ingest_report.json           the two metadata archives that were unpacked (sha256, size) and what was verified
  layers/<layer>/              one per Appraisal layer
    logs/                      <layer>_pipeline.log (every command and its output), <layer>_events.jsonl (timeline of the notebook run)
    provenance/                environment.json (incl. pip freeze), layer_summary.json, checks.json, data statistics and conversion report,
                               config_as_run_*.yaml, roundtrip_*.yaml
  models/<hub repo>/           exactly the files of the Hub repository, except weights, tokenizer files and the card (see below)
    appraisal_ner_config.yaml  the published configuration, verbatim
    config.json, generation_config.json, tokenizer_config.json, ...
    eval/{test,validation}/    metrics.json (all views, per label, bootstrap CIs), confusion.csv, report.md
    predictions/               predicted spans per document (ids and offsets only, no comment text)
    training/                  train_log.csv, trainer_state.json, training_curves.png, training_summary.json, gpu_monitor.csv
    provenance/                environment, config diff, data provenance and statistics, replication report, error taxonomy,
                               inference timing, log findings, checks, package round trip, event log
    examples/predict_spans.py  command-line prediction with the repository's backend
    MANIFEST.json              SHA-256 and size of every file of the Hub repository as first uploaded (revision 1)
  analysis/
    tables/H01 ... H08         integrity, replication scores, run agreement, validation loss by epoch, error taxonomy,
                               truncation and alignment, resource profile, notebook attempts
    figures/figH1 ... figH6    replication, training dynamics, resource profile, GPU utilisation, run agreement, error taxonomy
    summary.json               bootstrap settings and the per-run values recovered from the logs
```

Not mirrored (they stay on the Hub, their hashes are in each `MANIFEST.json`): `model.safetensors`, `tokenizer.json`, `spiece.model`,
`vocab.txt`, and the model card. The current card is generated into [`hub/`](../../hub) and supersedes revision 1.

## Regenerate

```bash
python scripts/hf_release.py ingest --zip attitude_metadata.zip --zip graduation_metadata.zip   # only with the original archives
python scripts/hf_release.py verify                      # mirrored files vs MANIFEST.json
python scripts/hf_release.py analyze --data-root data/processed   # needs the converted SOCC data (see README, Level 2)
```

## Line endings

The csv files in `models/` were written by the notebook with CRLF endings and are stored here with LF (git normalisation). The
hashes in each `MANIFEST.json` are those of the original CRLF files, so `hf_release.py verify` accepts a text file if converting
its LF endings back to CRLF reproduces the hash. `results/MANIFEST.csv` hashes the files exactly as stored here.

## Provenance notes

- The Attitude notebook cell was run to completion twice in one Colab session; two earlier attempts failed at the data stage
  (`ModuleNotFoundError: appraisal_ner`) before any training. The released Attitude weights are from the **second** complete run. The
  first complete run's scores are recovered from `layers/attitude/logs/attitude_pipeline.log` (rounded to three decimals).
- Resource numbers come from `nvidia-smi` sampling (2 s) and Python timers inside that notebook; definitions in `docs/huggingface.md`.
- Prediction files contain no comment text (licence of the source corpus). The notebook's `error_analysis.md` files, which quote
  comment excerpts, were deliberately not packaged.
