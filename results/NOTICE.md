# Notice: licence of derived data

The comment texts of the SFU Opinion and Comments Corpus (SOCC; Kolhatkar et al., 2020,
<https://github.com/sfu-discourse-lab/SOCC>) are licensed under **CC BY-NC-SA 4.0**. The code of this
repository is MIT-licensed; that licence does not extend to SOCC material.

Files under `results/` derived from SOCC:

- Span offsets, labels, comment ids, metrics and statistics contain no comment text
  (`predictions_test.jsonl` holds ids and spans only; the original files with text are identified
  by SHA-256 in `PROVENANCE_hashes.csv`).
- `systems/*/eval/error_analysis.md` quotes short excerpts of test comments as context for error
  examples. These excerpts are SOCC text and are shared under CC BY-NC-SA 4.0 (attribution to
  Kolhatkar et al., 2020; non-commercial; share-alike). Delete these files if you do not want to
  redistribute any corpus text; no other file or script depends on them.
- The executed notebooks (`results/*/notebook/`) contain no comment text in their outputs.
