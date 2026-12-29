# Appraisal span extraction on SOCC: Attitude and Graduation results

Analysis report for `appraisal-ner` (T5-small vs. BERT-base vs. retrieval-augmented few-shot LLM).
All numbers below are produced by `scripts/cross_layer_analysis.py` from the stored predictions
and can be found in `results/analysis/tables/` (table numbers are given in square brackets, e.g.
[T03]). Findings are labelled **established** (direct recomputation or a pre-specified
comparison on the test set) or **exploratory** (post-hoc, descriptive or hypothesis-generating).

## 1. Summary

**Established**

1. All 396 numbers stored in the six `metrics.json` files, and their bootstrap intervals, are
   reproduced exactly (maximum absolute difference 0) from the stored predictions [T02].
2. On **Attitude** (affect / appreciation / judgement), T5-small is best (exact micro-F1 0.247,
   95% CI 0.208 to 0.289), ahead of BERT-base (0.151) and the few-shot LLM (0.080). All three
   pairwise differences are significant after Holm correction (adjusted p <= 0.002) [T03, T06].
3. On **Graduation** (force / focus), BERT-base has the highest point estimate (0.320, CI 0.223
   to 0.413) ahead of T5-small (0.207, CI 0.130 to 0.297) and the LLM (0.075, CI 0.000 to 0.149).
   Only BERT > LLM is significant after Holm correction (adjusted p = 0.002); BERT vs. T5 and
   T5 vs. LLM have raw p = 0.040 and 0.031 and adjusted p = 0.062 each [T06]. The Graduation
   ranking of T5 and BERT is therefore **not** established.
4. Absolute performance is low on both layers. The low scores are not an artefact of the output
   format: the representation ceilings (exact micro-F1 obtainable by encoding and decoding the
   gold annotation) are 0.9995 (T5) and 0.973 (BERT) for Attitude, and 0.981 and 0.974 for
   Graduation.
5. T5 and BERT **never predict** the two rarest labels, `affect` (21 gold test spans) and `focus`
   (16). The few-shot LLM predicts both but with no correct `focus` and two correct `affect`
   spans [T05, T08].
6. In the gold data Graduation is strictly nested in Attitude: each of the 718 retained Graduation
   spans overlaps exactly one retained Attitude span, either lying strictly inside it (685) or
   coinciding with it (33); there are no partial overlaps and no Graduation span without an
   Attitude host [T13].
7. The pooled "two-pass" score (Attitude and Graduation predictions scored together) is
   dominated by Attitude (621 of 704 gold test spans, 88%): T5 0.242
   (CI 0.206 to 0.280), BERT 0.167, LLM 0.079 [T03].

**Exploratory**

- BERT over-generates on Attitude (1,037 predicted vs. 621 gold spans; 734 vs. 319 for
  `appreciation`), T5 and the LLM under-generate (0.80 and 0.53 of gold) [T08].
- Most label errors are *judgement* vs. *appreciation*: 89 of T5's 96 and 70 of BERT's 78
  within-system confusions are of this pair (in either direction) [T09].
- A validation-tuned string-lookup baseline reaches exact micro-F1 0.288 (CI 0.176 to 0.415) on
  Graduation, statistically indistinguishable from T5 and BERT, and 0.100 on Attitude, where it is
  clearly worse than T5 and BERT [T25, T32].
- Graduation-hosting rates differ by Attitude label (affect 14.2%, appreciation 12.4%,
  judgement 9.1% of spans; permutation p <= 0.0005), a small effect [T15, T16].
- Imposing cross-layer consistency on predictions (discarding Graduation predictions that sit
  outside predicted Attitude spans) does not help, even with gold Attitude as an oracle
  (best case about +0.03 F1) [T19, T20].

## 2. Data and design

**Corpus.** SFU Opinion and Comments Corpus (SOCC), Appraisal layer (Kolhatkar, Wu, Cavasso,
Francis, Shukla & Taboada, 2020; CC BY-NC-SA 4.0): 1,043 de-duplicated English news comments,
annotated by two annotators with curation for Attitude (affect, judgement, appreciation) and
Graduation (force, focus) according to Martin & White (2005). **Engagement is not annotated.**

**Why two runs.** The repository requires flat, non-overlapping character spans. In SOCC every
Graduation span is stacked inside an Attitude span, so a single flat conversion with Attitude
priority silently removes all 772 Graduation spans. The annotation was therefore converted and
modelled once per layer (`scripts/prepare_socc.py --layer attitude|graduation`), using the same
1,043 documents, the same seed (13) and the same ratios (0.8/0.1/0.1). The splits are identical
across layers (834 / 104 / 105 documents; ids, order and texts checked [T01]) and are reproduced
byte-for-byte by `appraisal-ner split`. Each layer has its own three models (6 trained or prompted
systems in total). The two layers are never mixed inside one model.

| Layer | Spans before flattening | Dropped inside layer | Retained | Documents without spans |
|---|---|---|---|---|
| Attitude | 6,634 | 666 (10.0%) | 5,968 | 3 |
| Graduation | 772 | 54 (7.0%) | 718 | 644 (61.7%) |

(Attitude before-flattening count = 7,406 recorded in the Attitude run minus the 772 Graduation
spans; see Section 3.) Dropped spans are overlaps within a layer: for Attitude mostly
appreciation/judgement overlaps (286 appreciation spans lost to an overlapping
judgement span, 170 appreciation/appreciation, 120 judgement/judgement, 53 judgement lost to
appreciation, 36 affect, 1 appreciation lost to affect), for Graduation force/focus overlaps. Test-set composition [T31]:

| Layer | Train spans | Validation | Test | Test documents with spans |
|---|---|---|---|---|
| Attitude | 4,776 (affect 156, appreciation 2,512, judgement 2,108) | 571 | 621 (21 / 319 / 281) | 104 of 105 |
| Graduation | 550 (focus 89, force 461) | 85 | 83 (16 / 67) | 42 of 105 |

**Systems** (all with the repository code at commit `775aecc7`, one seed, one split, Tesla T4):
T5-small (lr 3e-4, batch 16, <= 15 epochs, early stopping patience 3, 4 beams, 256 source/target
tokens); BERT-base-uncased BIO tagging (lr 5e-5, otherwise as T5); Qwen2.5-3B-Instruct, k = 8
TF-IDF-retrieved demonstrations, no training.

**Metrics.** Exact (boundaries and label), partial (label equal and character IoU >= 0.5) and
boundary-only (exact boundaries, label ignored) precision / recall / F1, one-to-one greedy
matching, micro-averaged unless stated. Confidence intervals are 95% percentile intervals from a
document-level bootstrap (1,000 resamples, seed 13). Pairwise system comparisons use a *paired*
document-level bootstrap on the F1 difference (10,000 resamples, two-sided add-one p-value) with
Holm correction over the nine comparisons of each metric family (3 system pairs x Attitude,
Graduation, pooled). The **pooled two-pass score** adds the TP/FP/FN counts of the Attitude and
Graduation runs per document (the same 105 documents) before computing F1 and resampling documents
jointly. It describes a two-pass pipeline of independently trained models, not one multi-label
model.

## 3. Verification and provenance

- **Reproduction.** Every precision, recall, F1, TP/FP/FN (exact, partial, boundary-only; micro,
  macro, per label) and both stored CIs were recomputed from `predictions_test.jsonl` and the gold
  test files: 396 numbers, maximum absolute difference 0 [T02]. Stored predictions are in the same
  order as gold; all spans are in bounds, flat and carry valid labels [T01].
- **Attitude run used the earlier notebook revision.** The Attitude notebook converted both
  layers jointly with priority `["attitude", "graduation"]`; its conversion report has no `layer`
  key and records the 772 Graduation spans as dropped. Because Attitude spans are resolved first,
  the retained Attitude spans are the same as with an Attitude-only conversion (arithmetic check:
  7,406 - 772 = 6,634 raw Attitude spans; 6,634 - 666 within-Attitude drops = 5,968 retained, and
  the label counts contain only Attitude labels). The Graduation run used the final notebook with
  the `LAYER` switch. The executed notebooks are preserved unchanged in `results/<layer>/notebook/`.
  `scripts/prepare_socc.py --layer attitude` reproduces the single-layer conversion (unit-tested
  to be equivalent to the notebook's filter).
- **BERT was trained twice in the Graduation run.** The run log contains two "saved fine-tuned
  model" lines (21:05:00 and 21:15:15) and the BERT cell has execution counts 9 then 11. Both
  trainings use the same seed and configuration and the second overwrote the first. The files do
  not show which model produced the stored predictions, but the stored metrics reproduce exactly
  from the stored predictions. Training is not bit-wise deterministic on GPU, so the two trainings
  may differ slightly; the reported BERT Graduation figures should be read with that in mind.
- **Alignment losses.** T5 produced 23 (Attitude) and 172 (Graduation) generated strings that could
  not be mapped to character spans (the string does not occur in the comment or all its occurrences
  are already taken by earlier spans) [run logs]. For Graduation this exceeds the 62 spans T5
  finally predicted; repeated short words (e.g. a repeated intensifier) are a plausible cause but
  were not investigated. The LLM returned 4 (Attitude) and 12 (Graduation) unparseable answers and
  32 / 2 unalignable spans.
- **Truncation.** In the full dataset 54 T5 source texts and 43 BERT documents exceed 256 tokens
  (longest T5 source 1,060 tokens); 22 T5 targets were truncated for Attitude, none for Graduation.
  Four test documents are longer than 1,000 characters [T31].

## 4. Results by layer

### 4.1 Main results [T03]

Exact micro-F1 on the test set (n = 105 documents), with 95% bootstrap CI; precision / recall in
brackets. Partial and boundary-only scores are in the table.

| Layer | System | Exact F1 [CI] | (P / R) | Partial F1 [CI] | Boundary-only F1 |
|---|---|---|---|---|---|
| Attitude | T5-small | **0.247** [0.208, 0.289] | (0.277 / 0.222) | **0.357** [0.311, 0.403] | 0.347 |
| | BERT-base | 0.151 [0.126, 0.175] | (0.121 / 0.201) | 0.273 [0.234, 0.313] | 0.183 |
| | LLM few-shot | 0.080 [0.057, 0.105] | (0.116 / 0.061) | 0.238 [0.201, 0.278] | 0.120 |
| Graduation | T5-small | 0.207 [0.130, 0.297] | (0.242 / 0.181) | 0.262 [0.174, 0.361] | 0.276 |
| | BERT-base | **0.320** [0.223, 0.413] | (0.296 / 0.349) | **0.365** [0.275, 0.451] | 0.387 |
| | LLM few-shot | 0.075 [0.000, 0.149] | (0.098 / 0.060) | 0.075 [0.000, 0.149] | 0.090 |
| Pooled two-pass | T5-small | **0.242** [0.206, 0.280] | (0.273 / 0.217) | **0.347** [0.304, 0.388] | n/a |
| | BERT-base | 0.167 [0.143, 0.192] | (0.136 / 0.219) | 0.282 [0.247, 0.318] | n/a |
| | LLM few-shot | 0.079 [0.057, 0.104] | (0.113 / 0.061) | 0.218 [0.182, 0.256] | n/a |

Macro-F1 over the five labels (affect, appreciation, judgement, focus, force; exact): T5 0.147,
BERT 0.127, LLM 0.072 [T04]. Because two labels are never predicted by T5 and BERT, macro-F1
mainly measures label coverage.

Reading the three views together (descriptive):

- *Labelling given a located span.* Among predictions whose boundaries match gold exactly, the
  share with the correct label is 138/194 = 71% (T5), 125/152 = 82% (BERT) and 38/57 = 67% (LLM)
  for Attitude, and 15/20, 29/35 and 5/6 for Graduation (exact TP / boundary-only TP, [T03]). For
  Graduation, 81% of test spans are `force`, so labelling accuracy near 80% is what predicting
  `force` throughout would give.
- *Boundaries.* The LLM's gap between exact and partial F1 is the largest (Attitude 0.080 vs.
  0.238; its error taxonomy has 75 boundary errors against 38 correct spans, [T07]): it often
  locates the right region and label but not the annotated extent. For T5 and BERT the gap is
  about 0.11 and 0.12.
- *Over- and under-generation.* Predicted/gold span ratios (Attitude): T5 0.80, BERT 1.67,
  LLM 0.53; (Graduation): T5 0.75, BERT 1.18, LLM 0.61 [T08, Figure 7]. BERT's low Attitude
  precision (0.121) is due to many false positives (912) rather than missing spans (recall 0.201
  is similar to T5's 0.222).

### 4.2 Paired comparisons [T06]

Exact micro-F1 difference (A - B), paired bootstrap 95% CI, Holm-adjusted p:

| Layer | A vs. B | Difference | 95% CI | Holm p |
|---|---|---|---|---|
| Attitude | T5 - BERT | +0.096 | [0.056, 0.138] | 0.002 |
| | T5 - LLM | +0.167 | [0.123, 0.212] | 0.002 |
| | BERT - LLM | +0.071 | [0.036, 0.105] | 0.002 |
| Graduation | T5 - BERT | -0.114 | [-0.222, -0.004] | 0.062 |
| | T5 - LLM | +0.132 | [0.013, 0.243] | 0.062 |
| | BERT - LLM | +0.246 | [0.106, 0.372] | 0.002 |
| Pooled | T5 - BERT | +0.075 | [0.040, 0.111] | 0.002 |
| | T5 - LLM | +0.163 | [0.122, 0.205] | 0.002 |
| | BERT - LLM | +0.088 | [0.054, 0.120] | 0.002 |

For partial F1 the picture is the same except that Attitude BERT vs. LLM is not significant
(difference 0.035, CI -0.020 to 0.090, p = 0.22) and Graduation T5 vs. LLM reaches Holm p = 0.025
(Graduation T5 vs. BERT, p = 0.148). The intervals reflect test-sample variability only (one seed,
one split, see Section 8). With 83 Graduation test spans in 42 documents the Graduation
comparisons have little power.

### 4.3 Per-label results [T05]

Exact F1 (95% CI) and number of gold test spans:

| Label (n gold) | T5-small | BERT-base | LLM few-shot |
|---|---|---|---|
| affect (21) | 0.000 | 0.000 | 0.098 [0.000, 0.250] |
| appreciation (319) | 0.244 [0.198, 0.292] | 0.179 [0.147, 0.208] | 0.068 [0.036, 0.099] |
| judgement (281) | 0.261 [0.187, 0.336] | 0.106 [0.070, 0.146] | 0.089 [0.051, 0.135] |
| focus (16) | 0.000 | 0.000 | 0.000 |
| force (67) | 0.233 [0.145, 0.330] | 0.352 [0.250, 0.449] | 0.105 [0.000, 0.202] |

T5 and BERT emit no `affect` or `focus` spans at all, although `focus` makes up 16% of Graduation
training spans (89 of 550). The LLM emits 20 `affect` spans (2 correct) and 23 `focus` spans (none
correct). `affect` (3.3% of Attitude training spans) and `focus` are therefore **not learned**;
no conclusion about per-label differences involving them is possible beyond that. Per-label CIs for
the other labels overlap widely between T5 and BERT on `appreciation` (0.244 vs. 0.179) but not on
`judgement` (0.261 vs. 0.106).

### 4.4 Error structure [T07, T09; Figure 3]

Counts under IoU >= 0.5 matching (Attitude): T5 138 correct / 62 boundary / 96 within-system label
confusions / 325 missed / 202 spurious; BERT 125 / 101 / 78 / 317 / 733; LLM 38 / 75 / 56 / 452 /
160. Graduation: T5 15 / 4 / 5 / 59 / 38; BERT 29 / 4 / 8 / 42 / 57; LLM 5 / 0 / 1 / 77 / 45.
There are no cross-system label confusions, because each run has labels of one Appraisal system.

- *Attitude label confusion is concentrated in judgement vs. appreciation.* T5: judgement read as
  appreciation 59, appreciation read as judgement 30, affect read as appreciation/judgement 7.
  BERT: judgement as appreciation 61, appreciation as judgement 9, affect 8. The LLM shows the
  opposite asymmetry: appreciation as judgement 29, judgement as appreciation 19, plus 8 confusions
  involving affect. The fine-tuned models therefore drift towards the majority class (appreciation:
  53% of training spans) while the prompted model drifts towards judgement. The distinction depends
  on whether the target is a person's behaviour or a thing (Martin & White, 2005), which a
  span-only extractor with no target information has to infer.
- *Graduation errors are mainly missed and spurious spans*, not boundary or label errors. The
  only label confusion is `focus` predicted as `force` (T5 5, BERT 8, LLM 1 of 16 gold `focus`).

### 4.5 Span length and position [T10 to T12; Figures 5]

Gold Attitude spans are phrase- or clause-sized (median words: affect 1, appreciation 3
[IQR 1 to 6], judgement 5 [2 to 9]), Graduation spans are almost always one word (77% of `force`
and 84% of `focus`) [T11].

- BERT's exact recall on Attitude falls with span length (0.30 for one-word spans, 0.27 / 0.16 /
  0.09 for 2-3, 4-6, 7+ words); T5's does not (0.18 / 0.23 / 0.21 / 0.26); the LLM stays below 0.10.
  On Graduation, BERT finds half of the one-word spans (28/56) but 1 of 25 two- to three-word spans
  [T10]. This is a descriptive pattern; the length bins are not independent of label.
- Gold Attitude spans starting beyond character 1,000 (22 spans; only 4 test documents exceed 1,000 characters) are never
  recovered by T5 (0/22) but occasionally by BERT (4/22) [T12]. T5 truncates sources at 256 tokens,
  which makes truncation a plausible cause; with four documents the evidence is weak and the effect
  on the overall score is small (22 of 621 gold spans).

## 5. Relations between Attitude and Graduation

### 5.1 Structure of the gold annotation [T13 to T18; Figure 6]

All 1,043 documents (retained spans). Of 718 Graduation spans, each overlaps exactly one Attitude
span: 685 lie strictly inside (576 `force`, 109 `focus`) and 33 `force` spans coincide with their
host. No Graduation span partially overlaps, contains, or lacks a host Attitude span, and no
comment has Graduation spans without Attitude spans (399 comments have Graduation, 1,040 have
Attitude). This matches the SOCC annotation scheme, in which Graduation is only applied to
material that already carries Attitude (Kolhatkar et al., 2020), and it is the structural reason a
flat, single-run model cannot represent both layers. The statement is about *retained* spans; the
54 Graduation and 666 Attitude spans dropped by the within-layer flattening are not included.

Host distribution of Graduation spans [T14]: `force` sits in appreciation 357, judgement 229,
affect 23 spans; `focus` in appreciation 58, judgement 47, affect 4. The share of Attitude spans
that host at least one Graduation span is affect 14.2% (27/190; Wilson 95% CI 10.0 to 19.9),
appreciation 12.4% (387/3,128; 11.3 to 13.6) and judgement 9.1% (241/2,650; 8.1 to 10.2) [T15].
The host label is associated with hosting (chi-square 17.9; permutation p = 0.0001 with labels
shuffled over all spans and p = 0.0005 with labels shuffled within comments), but the effect is a
few percentage points, and the Wilson interval for `affect` overlaps both others. The tests treat
spans as exchangeable (within-comment shuffling removes comment-level confounding); they do not
model annotator effects.

At comment level the number of Graduation spans correlates with the number of Attitude spans
(Spearman 0.455), but also with comment length (0.447), and Attitude count tracks length even
more strongly (0.893) [T17]. Controlling for length, the partial rank correlation between the two
counts is small, 0.139 (bootstrap 95% CI 0.079 to 0.200). Most of the raw association is therefore
explained by longer comments containing more of everything.

### 5.2 Do the models respect the nesting? [T19 to T22]

- *Orphan predictions.* Predicted Graduation spans that overlap no predicted Attitude span of the
  same system: T5 6 of 62 (9.7%), BERT 16 of 98 (16.3%), LLM 15 of 51 (29.4%); in the gold data
  there are none. Among exactly correct predictions only 1, 2 and 1 were orphans.
- *Consistency filter (exploratory).* Dropping orphan Graduation predictions changes exact F1 from
  0.207 to 0.201 (T5), 0.320 to 0.327 (BERT) and 0.075 to 0.067 (LLM). Using the gold Attitude
  spans (an oracle) gives 0.227, 0.352 and 0.079. Even perfect knowledge of where Attitude occurs
  would raise Graduation F1 by only about 0.03 at most (0.004 to 0.031), so the Graduation errors are not mainly
  "outside-Attitude" errors, and a hierarchical model that conditions Graduation on Attitude spans
  is not supported as a priority by these results.
- *Document-level difficulty.* Across the 42 test documents with gold in both layers, per-document
  exact recall in the two layers is not significantly correlated (Spearman -0.19 T5, -0.17 BERT,
  +0.22 LLM; permutation p 0.22 to 0.27). No shared "difficult comment" effect is detected, with
  low power.
- *Empty documents.* 63 of 105 test comments have no gold Graduation span; each system predicts at
  least one Graduation span in 15 to 16 of them (T5 16, BERT 15, LLM 15; 24 to 25%) [T22]. That
  they are counted as false positives depends on the annotation being complete; the reported
  Graduation agreement was low (Section 8), so some of these may be missed annotations. This
  cannot be decided from the data.

## 6. Further exploratory analyses

**Complementarity [T23, T24; Figure 8].** The union of the three systems finds exactly 237 of 621
gold Attitude spans (38.2%) and 37 of 83 Graduation spans (44.6%); all three agree on 3 Attitude
spans and none for Graduation. A majority vote (>= 2 of 3 systems predict the same span and label)
has precision 0.473 and recall 0.098 on Attitude (F1 0.163) and precision 0.375, recall 0.145 on
Graduation (F1 0.209): higher precision than any single system, but not a better F1.

**Lexicon baseline [T25, T26, T32].** A deliberately simple reference: strings (<= 5 words,
lower-cased) that appear as annotated spans in the training split, matched as whole words, kept if
their span precision in training (annotated / all occurrences) and count pass thresholds chosen on
the *validation* split only (grid in [T26]), overlaps resolved by precision then length. Exact
micro-F1 on the test set: Graduation 0.288 (CI 0.176 to 0.415; P 0.357, R 0.241; `focus` F1 0.357,
`force` 0.270), Attitude 0.100 (CI 0.071 to 0.134). Paired with the neural systems (exploratory,
uncorrected): on Graduation the lexicon is not distinguishable from T5 (+0.081, CI -0.061 to
0.232) or BERT (-0.033, CI -0.170 to 0.107) and exceeds the LLM (+0.213, CI 0.060 to 0.365); on
Attitude it is below T5 (-0.146) and BERT (-0.050) and not different from the LLM. 47 of the 83
test Graduation spans (57%) have a string that occurs as Graduation in training [T28], which
bounds the lexicon's recall. The most frequent training strings are *very* (36), *more* (26), *so*
(18), *better* (15), *never* (11), *less* (10), *most* (10) [T27]. Interpretation: Graduation, as
annotated in SOCC, is largely lexical, and the two fine-tuned models do not demonstrably exceed a
string lookup. The lexicon is the only system that recovers `focus` spans (5 of 16, 12 predicted),
which supports the view that `focus` cues (*real*, *certainly*, *absolutely*, *quite*) are lexical
but too rare for the neural models to pick up from 89 examples. All of this rests on 83 test spans.

**Training dynamics [T29, T30; Figure 4].** Best validation-loss epoch / last epoch: T5 Attitude
6 / 9 (loss 0.632 at best); BERT Attitude 2 / 5 (0.859 rising to 1.076, train loss about 0.30);
T5 Graduation 3 / 6 (0.935); BERT Graduation 3 / 6 (0.054; final training loss 0.008). Early
stopping selected the best checkpoint by validation loss in all four runs, and BERT overfits after
about two to three epochs. Losses of the T5 and BERT objectives are not comparable with each other,
nor across layers (the Graduation BERT loss is low because most tokens are outside any span).

## 7. Interpretation

1. **Span extraction of Appraisal is hard with this amount of data.** The best exact scores
   (0.25 Attitude, 0.32 Graduation) leave most gold spans unfound by every system; only 38% (Attitude)
   and 45% (Graduation) of gold spans are recovered exactly by at least one of the three systems.
2. **Locating is easier than agreeing on extent.** Partial scores are 0.11 (T5) to 0.16 (LLM)
   higher than exact scores. How much of this reflects model error and how much arbitrary boundary
   conventions in the annotation cannot be separated without span-level agreement figures.
3. **No system is best everywhere, but the data support only part of the apparent reversal.**
   T5-small is clearly best on Attitude; on Graduation BERT's advantage is within the uncertainty
   (Holm p = 0.062), and the lexicon baseline cannot be distinguished from either.
4. **The label hierarchy shows up in the errors in a theoretically expected way.** Within-Attitude
   confusion is almost entirely judgement vs. appreciation, the distinction that depends on the
   evaluated target; this is a descriptive result from the error counts, not an analysis of targets
   (SOCC spans carry no target annotation).
5. **Graduation depends on Attitude but gains little from it computationally.** The nesting is
   absolute in the gold data, yet constraining predictions to it changes F1 by 0.03 at most.

## 8. Limitations

- **Single seed and split; CIs cover test-sample variability only.** Training variance is not
  estimated. The test set has 105 comments; the Graduation test set has 83 spans (16 `focus`) in
  42 comments, `affect` 21 spans. Differences of a few points on these labels are not interpretable.
- **Flat-span design.** Each layer loses 7 to 10% of its gold spans to within-layer overlap
  (appreciation/judgement for Attitude). Models cannot output stacked Attitude+Graduation items;
  pooled scores come from two independent models. Engagement is absent from SOCC.
- **Annotation reliability.** The SOCC authors report, for two 50-comment studies, Cohen's kappa
  for identical Attitude spans (type) of 0.69 and 0.71 and raw agreement on Attitude category of
  81%; for **Graduation only raw agreement is reported, 41% and 45%**. These figures are not
  comparable to F1 and no human span-level F1 ceiling is available. The paper's text and tables
  also disagree on Graduation counts (771 vs. 839 instances; 85% vs. 71.5% `force`), and the
  retained counts in this repository (718, 85% `force`) follow the converted files. Graduation
  results should be read with this uncertainty in mind.
- **Provenance irregularities** (Section 3): different notebook revisions for the two runs
  (equivalent conversions), BERT trained twice for Graduation, 172 unalignable T5 strings on
  Graduation.
- **Systems are small and lightly tuned**: T5-small and BERT-base with one configuration, no
  hyper-parameter search; a 3B open LLM with one prompt and k = 8 retrieved demonstrations. The
  LLM result is not an upper bound for in-context learning. T5 truncates inputs at 256 tokens.
- **Exploratory analyses** (Sections 5.2, 6, parts of 4.5) were chosen after inspecting the data and
  carry no multiplicity control beyond what is stated; treat them as hypotheses.
- **Domain.** Canadian news-comment threads (Globe and Mail); results do not transfer to other
  genres without re-evaluation.

## 9. Directions suggested by the results

- Multiple seeds and cross-validation over documents to estimate training variance and to
  separate T5 from BERT on Graduation.
- A joint or hierarchical formulation (Attitude spans, then Graduation as an attribute or a nested
  span), evaluated against the two-pass pipeline reported here.
- Class-balanced training or label-specific decoding to get `affect` and `focus` predicted at all.
- Span-level inter-annotator agreement on the SOCC curation files, to give the scores a ceiling.
- Adding target information to separate judgement from appreciation.

## 10. Reproducing this report

```bash
# per layer: SOCC Appraisal zip -> flat JSONL -> split (needs the SOCC data; not redistributed here)
python scripts/prepare_socc.py --input Appraisal.zip --layer attitude   --output data/raw/attitude/appraisal.jsonl
python scripts/prepare_socc.py --input Appraisal.zip --layer graduation --output data/raw/graduation/appraisal.jsonl
appraisal-ner split --input data/raw/attitude/appraisal.jsonl   --out-dir data/processed/attitude   --seed 13
appraisal-ner split --input data/raw/graduation/appraisal.jsonl --out-dir data/processed/graduation --seed 13

# all tables, statistics and figures in results/analysis/
pip install -e ".[analysis,dev]"
python scripts/cross_layer_analysis.py --data-root data/processed --results-root results
```

The script first re-verifies the stored metrics and exits with an error if anything differs.
Tables and figures are deterministic (a repeated run is byte-identical). Retraining the models
(see the README, Level 3; GPU) will not reproduce the stored predictions exactly.

## Addendum: replication of the stored runs (Hugging Face release)

After this report was written the four fine-tuned models were re-trained with the same code, configuration, seed and split in order to
publish their weights (the original checkpoints were lost). The re-runs reproduce the conclusions above: exact micro-F1 changes by at
most 0.016, always inside the confidence intervals, and BERT on Graduation is reproduced exactly (105 of 105 test predictions
identical). They also show that identical seeds do not give identical models on a GPU: only 27 to 84 of 105 test comments keep identical
predictions for the other three models. Tables, figures and the resource profile are in
[`huggingface.md`](huggingface.md) and `results/hf_release/analysis/`. The numbers in Sections 4 to 7 of this report are those of the
original runs and are not replaced.

## References

- Kolhatkar, V., Wu, H., Cavasso, L., Francis, E., Shukla, K., & Taboada, M. (2020). The SFU
  Opinion and Comments Corpus: A corpus for the analysis of online news comments. *Corpus
  Pragmatics*, 4(2). <https://pmc.ncbi.nlm.nih.gov/articles/PMC7357677>
- Martin, J. R., & White, P. R. R. (2005). *The Language of Evaluation: Appraisal in English.*
  Palgrave Macmillan.
