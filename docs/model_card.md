# Model card: appraisal-ner systems (T5-small, BERT-base, few-shot LLM)

The repository evaluates three systems under one span-level protocol. The four fine-tuned models (T5-small and
BERT-base, per Appraisal layer) are released on the Hugging Face Hub as a faithful re-run of the published runs (the original
checkpoints were lost); see [`huggingface.md`](huggingface.md) and the Hub model cards. The few-shot LLM has no weights of its own.

| System | Base model | Training |
|---|---|---|
| T5 span extractor | `t5-small` (60M parameters) | fine-tuned, text-to-text (`label = span ; ...`), prefix `extract appraisal: ` |
| BERT tagger | `bert-base-uncased` | fine-tuned BIO token classification |
| Few-shot LLM | `Qwen/Qwen2.5-3B-Instruct` | none; k = 8 TF-IDF-nearest training comments as demonstrations |

- **Intended use:** research on computational analysis of evaluative language. Not intended for
  automated judgement of individuals, for moderation decisions, or for use on genres other than
  English news comments without re-evaluation.
- **Training data:** SOCC Appraisal layer, one model per layer (Attitude: affect, appreciation,
  judgement; Graduation: focus, force); 834 / 104 / 105 comments for train / validation / test
  (`docs/dataset_card.md`).
- **Procedure** (configs in `results/<layer>/configs/`): seed 13; T5 lr 3e-4, batch 16, up to 15
  epochs, weight decay 0.01, warmup 0.06, 4 beams, max source/target 256 tokens, fp32; BERT lr 5e-5,
  batch 16, up to 15 epochs, max 256 tokens; early stopping patience 3 on validation loss and
  best-checkpoint reload for both. One Tesla T4 (15.6 GB), transformers 4.57.6, repository commit
  `775aecc7f79b8b0ebcee50653bc7ab68e06b0d40`. Stopped epochs (best epoch): T5 Attitude 9 (6), T5
  Graduation 6 (3), BERT Attitude 5 (2), BERT Graduation 6 (3). BERT was trained twice in the
  Graduation run (the second overwrote the first); see `docs/analysis_report.md`, Section 3.
- **Evaluation:** exact, partial (IoU >= 0.5) and boundary-only micro/macro F1 with 95%
  document-level bootstrap CIs; identical splits for all systems; test n = 105.
- **Results (exact micro-F1 on test):**

| Layer | T5-small | BERT-base | LLM few-shot (k=8) |
|---|---|---|---|
| Attitude | 0.247 [0.208, 0.289] | 0.151 [0.126, 0.175] | 0.080 [0.057, 0.105] |
| Graduation | 0.207 [0.130, 0.297] | 0.320 [0.223, 0.413] | 0.075 [0.000, 0.149] |

  Full tables: `results/analysis/tables/`; report: `docs/analysis_report.md`.
- **Failure modes observed:** `affect` and `focus` are never predicted by T5 or BERT;
  *judgement* is frequently read as *appreciation*; BERT over-generates Attitude spans (1.67
  predictions per gold span); the LLM finds approximate regions but misses exact boundaries;
  T5 produced 172 unalignable strings on Graduation (62 aligned spans).
- **Limitations:** one seed and one split (CIs do not include training variance); T5 and BERT
  truncate inputs at 256 tokens (4 test comments exceed 1,000 characters); the LLM uses a single
  prompt and no tuning and is not an upper bound for in-context learning; generated spans must be
  string-aligned to the source and unalignable generations are discarded and counted; outputs inherit
  the annotators' interpretive choices and the low reliability of Graduation annotation.
