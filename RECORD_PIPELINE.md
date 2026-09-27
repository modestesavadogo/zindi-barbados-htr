# Record Pipeline

Competition: Zindi "R.O.A.D. Barbados Historic Handwriting Challenge" (closes 2026-10-05).

Public metric (verified against the leaderboard):

```
score = 0.5 * (1 - word_edits_per_line / 12) + 0.5 * (1 - char_edits_per_line / 55)
```

---

## 0. CURRENT BEST (2026-09-27): `submissions/ens_B_top5_majority.csv`, public LB **0.919850410**

Sections 1-10 below describe the v43 pipeline (0.915446) as originally documented; it is kept for the architecture/compliance/data-format background,
which is still accurate. Everything past v43 is an ADDITIVE evolution of the same two-stage reranker; nothing in sections 1-6 was replaced, only extended
(a PP-OCRv6 fine-tune added as a 9th CTC voice + text candidate, hyperparameters retuned by CV, more candidates ablated). Read this section first, then
sections 1-6 for the parts that did not change.

### 0.1 What ens_B actually is

`ens_B` is a word-level majority vote of 5 already-scored submission files, all built from the SAME reranker pipeline with different candidate/voice pools:

```
F2 (0.919602) + F5 (0.919433) + NPT (0.919035) + F7 (0.918783) + F1 (0.918717)
        -> consensus_vote_words(..., weights=[1.01, 1, 1, 1, 1])  (src/tta.py)
        -> submissions/ens_B_top5_majority.csv     (scripts/build_submission_ensembles.py)
```

`F2` is both the best single variant and the anchor/tie-break of the vote. Rebuilding `ens_B` needs F1, F2, F5, F7, NPT to already exist as files
(they are all in `submissions/`, gitignored; rebuild each one first if starting from a clean checkout).

### 0.2 What changed since v43 (line reranker: `scripts/rerank_lib10.py` -> still current) and what F2 is

- **9th CTC voice added**: PP-OCRv6 medium (kraken 7.1, Apache-2.0), both zero-shot (`ppmed_zs`, logits from `notebooks/kaggle_output_ppmed_zs`)
  and fine-tuned on the 3621 train lines (`ppocr_ft_r1`, logits + text decode from `notebooks/kaggle_output_ppocr_ft_r1`). Adds real independent
  CTC evidence to the line reranker's candidate-selection features (see section 5 for the feature list; the new voice's per-candidate NLL slots
  in exactly like the 6 CRNN voices).
- **`mc` (multicentury run 1) dropped**: weights were never saved (see section 10), so `--nomc` removes it from the candidate pool; 7 candidates remain.
- **Hyperparameters retuned by CV** (`--tuned` flag): line `GradientBoostingRegressor` 100 trees / lr 0.08 / subsample 1.0 / min_samples_leaf 5 /
  max_features 0.5 (was 150 trees / lr 0.03 / subsample 0.8); word `GradientBoostingClassifier` 200 trees / depth 2 / lr 0.1 / subsample 0.6 /
  min_samples_leaf 10 (was 80 trees / lr 0.05 / subsample 0.8); word-apply margin `{"sub": 0.0, "ins": 0.1}` (was a single margin 0.05).
- **F2 exact recipe**: 7 candidates (no mc) + PP-OCRv6 zero-shot voice + PP-OCRv6 fine-tuned voice + tuned hyperparameters. Built with
  `scripts/run_variant.py`, which patches `rerank_lib10.py` / `word_reranker_lib.py` in place (drops/adds candidates and voices, swaps in the tuned
  hyperparameters) rather than duplicating the reranker scripts per variant:
  ```bash
  PYTHONHASHSEED=0 python scripts/run_variant.py line --nomc --pp --ppft --tuned --out submissions/var_F2_line.csv
  PYTHONHASHSEED=0 python scripts/run_variant.py word --nomc --pp --ppft --tuned --out submissions/cand_F2_nomc_pp_ppft_tuned.csv --base submissions/var_F2_line.csv
  ```
  F1/F5/F7/NPT/F3/F6/PT are the same recipe with one part varied (extra fine-tune round, padding, text candidate, or the v43-style pool/hyperparameters);
  see `SUBMISSIONS.md` for the exact `run_variant.py` flags and scores of every variant, and `STRATEGY.md` for the reasoning behind each one.

### 0.3 Ensembling stage (new, on top of everything above): `scripts/build_submission_ensembles.py`

Word-level majority vote (`consensus_vote_words`, progressive Needleman-Wunsch alignment across files) over ALREADY-SCORED submission CSVs: no new
model, no additional compute, pure post-hoc combination. Adding more GOOD, independent variants helps (+0.0004 LB going from 3 to 5 members); adding
weak or redundant ones hurts (-0.0007 to -0.0009). Confirmed negative result: variants built by dropping a single candidate/voice from F2 to manufacture
a "diverse" voter (G1/G2) made every ensemble they joined worse -- that component was a real contributor, not redundant. Real diversity has to come from
a genuinely different reader (Florence-2 LoRA fine-tune, in progress on Kaggle GPU as of 2026-09-27), not from ablating the existing one.

### 0.4 Reproducibility status of ens_B (2026-09-27)

- F2 line+word rebuild bit-for-bit determinism: RE-VERIFIED 2026-09-27. `PYTHONHASHSEED=0 python scripts/run_variant.py line --nomc --pp --ppft --tuned ...` then
  `... word ...` from a clean rebuild matches `submissions/cand_F2_nomc_pp_ppft_tuned.csv` on **0 of 1374 lines differing**. Confirmed reproducible.
- `ens_B` itself is a pure, deterministic function of its 5 input files (`consensus_vote_words` has no randomness): reproducible as long as F1/F2/F5/F7/NPT
  are reproduced first. The remaining reproducibility risk is entirely in reproducing those 5 files (retraining the rerankers + PP-OCRv6 fine-tune +
  the VLM candidates from section 4), not in the ensembling step.
- Registry of every file -> exact build command -> LB score: `SUBMISSIONS.md`. Weight inventory with hashes: `WEIGHTS_INVENTORY.md` / `WEIGHTS_SHA256.txt`.

---

## 1. Architecture at a glance

```
                 ┌──────────── READERS (independent) ────────────┐
 line image ───► │ 3 CRNN (CTC, from scratch) + char 6-gram LM     │──► 3 texts
                 │ 3 more CRNN (v9, v8, xheight), CTC logits only  │──► logits
                 │ 8 VLM/OCR candidates (fine-tuned, compliant)    │──► 8 texts
                 └─────────────────────────────────────────────────┘
                                       │
   Stage 1  LINE RERANKER  (GradientBoostingRegressor, predicts per-candidate loss)
            picks 1 of 8 candidates per line
                                       │
   Stage 2  VOTE   consensus_vote(3 CRNN texts + chosen candidate, weights [1,1,1,2.5])
                                       │  = "v41" base text (LB 0.9117)
   Stage 3  WORD RERANKER v2 (2 GradientBoostingClassifiers: substitution + insertion)
            word-by-word correction, gated by a margin
                                       │
                               v43  (LB 0.915446)
```

All readers are Zindi-compliant: commercially licensed base weights, fine-tuned only on competition data.

---

## 2. Compliance rules that shaped the pipeline

- Only competition data may be used for training, fine-tuning or pseudo-labeling.
- Pretrained base models are allowed only if their license permits commercial use by the host.
- Weights and inference code must be provided and reproducible.

Consequence: Qwen2.5-VL-3B (Qwen Research license), everything built on it (v30 = 0.9117, v33 = 0.9121) and CHURRO-3B are **not** used. InternVL3-2B was rejected (license unclear).

| Model | License | Role |
|---|---|---|
| Qwen2.5-VL-7B-Instruct | Apache 2.0 | fine-tuned candidates `qwen7b`, `qwen7b_r2` |
| Qwen3-VL-4B-Instruct | Apache 2.0 | candidates `q3vl` (2 epochs), `q3full` (full run) |
| TrOCR-large (handwritten) | MIT | candidate `trocr` |
| TRIDIS | MIT | candidate `tridis` |
| Kansallisarkisto multicentury-htr-model (TrOCR fine-tune) | Apache 2.0 | candidates `mc`, `mc2` (strongest single reader) |
| CRNN x6 | own code, trained from scratch | text voters and CTC scorers |

---

## 3. Data

- Train file: `data/raw/Train.csv`. Bad IDs removed: `79tMUVyfIdy3GzkG`, `F8DYDDp2AvW9Dytw`.
- Frozen validation: 475 lines (`data/frozen_val_ids.csv`), split by `src/split.py::split_train_val`.
- **292 "clean" lines** (`data/clean_eval_ids.csv`): the subset where all 6 CRNN have unbiased validation logits.
  - stackmix, h128, v9 and v8 were trained on an older split, so their `val_logits.npz` hold 512 entries and only 292 overlap the frozen val.
  - v13 and xheight have clean logits for all 475 lines.
  - Both rerankers are trained on these 292 lines. This is why CV numbers are on 292 lines.
- Test: 1374 lines, output in `data/raw/SampleSubmission.csv` order.
- Caches the rerankers need at train time: `scratchpad_cache_val_crnn.pkl` (CRNN val texts, 292 lines), `scratchpad_cache_val_crnn_extra.pkl` (v9, v8, xheight), and `notebooks/kaggle_output_{stackmix,h128,v13,v9,v8,xheight}/{val,test}_logits.npz` plus `vocab.json`.

---

## 4. Readers

### 4.1 CRNN (CTC), trained from scratch

Six models: `stackmix` (h=96, StackMix augmentation), `h128`, `v13`, `v9`, `v8`, `xheight`. The first three (`stackmix`, `h128`, `v13`) provide decoded text; all six provide CTC log-probabilities for scoring.

Decoding of the 3 text voters: CTC prefix beam search fused with a character 6-gram LM trained on the train targets (bad IDs removed).

| Parameter | Value |
|---|---|
| beam width | 24 |
| top-k per frame | 8 |
| LM order / backoff | 6 / 0.7 |
| alpha / beta, stackmix | 0.8 / 0.5 |
| alpha / beta, h128 | 0.8 / 0.5 |
| alpha / beta, v13 | 0.8 / 0.0 |

Source: `scripts/decode_test_vote_qwen_arbitrated_nway.py` (`MODELS`, `BEAM`, `TOP_K`, `ORDER`, `BACKOFF`).

### 4.2 The 8 candidates (`NAMES` in `rerank_lib10.py`)

`qwen7b, qwen7b_r2, trocr, tridis, q3vl, q3full, mc, mc2`. Raw validation score = 0.5*CER + 0.5*WER, lower is better.

| Candidate | Raw val | Recipe (script) |
|---|---|---|
| `mc` (multicentury run 1) | 0.1133 | fine-tuned TrOCR, real data only (weights not saved) |
| `mc2` (multicentury run 2, seed 11) | 0.1134 | `scripts/build_multicentury_finetune.py`, kernel `barbados-multicentury-ft2` |
| `trocr` | 0.1351 | `scripts/build_trocr_finetune_notebook.py` |
| `tridis` | 0.1381 | TRIDIS fine-tune |
| `qwen7b` (round 1) | 0.1411 | `scripts/build_qwen7b_finetune_notebook.py` |
| `qwen7b_r2` | 0.1439 | same, second round (resumed adapter) |
| `q3full` | 0.1568 | `scripts/build_qwen3vl_test.py`, session 4, best epoch = 3 |
| `q3vl` | 0.1658 | same script, 2 epochs |

Training details:

- **multicentury (mc2)**: fp32, gradient checkpointing, LR 3e-5, batch 4 x accumulation 2, warmup 60 steps then cosine, 10 epochs, `interpolate_pos_encoding=True` (native input 192x1024). Best epoch chosen by quick-val on val[0:150]; decode parameters (explicit grid, since the hidden `no_repeat_ngram_size=3` and `length_penalty=2` in `generation_config` hurt) chosen on val[150:350]. Saves `mc2_best_fp16.pt`.
- **Qwen2.5-VL-7B**: 4-bit QLoRA (r=16), LR 1e-4 with 50 optimizer warmup steps, LR decay of 0.7 per prior epoch on resumed rounds, `MAX_PIXELS = 1024*768`, 4 beams at inference, duration guard that projects hours/epoch before committing.
- **TrOCR-large**: AdamW, LR 4e-5, weight decay 0.01, ~10% linear warmup, batch 4 x accumulation 2 (effective 8), up to 15 epochs, best checkpoint by validation CER.
- **Qwen3-VL-4B**: images capped at 640x640 px, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, 4 epochs, StackMix 1500, single cosine schedule, best-epoch selection.
- T4 GPU (no bf16 hardware): always fp16. `pip uninstall -y torchao` is required with peft. See `CHECKLIST_AVANT_LANCEMENT.md`.

---

## 5. Stage 1: line reranker (`scripts/rerank_lib10.py`)

Goal: pick the best of the 8 candidate texts per line.

- Model: `GradientBoostingRegressor`, target = per-candidate loss `words/12 + chars/55` (the two terms of the metric), pick = argmin predicted loss.
- Hyperparameters: 150 trees, depth 2, learning rate 0.03, subsample 0.8, averaged over 5 seeds.
- Training data: the 292 clean validation lines (all candidates x lines).
- Features per (line, candidate):
  - normalized char and word edit distance to the CRNN consensus;
  - distances to the other candidates (mean, min, median, word mean, word min);
  - agreement counts (distance < 0.05 and < 0.15);
  - length ratios;
  - distance to each of the 3 CRNN texts;
  - one-hot of the candidate source;
  - local CTC negative log-likelihood of the candidate text under the 6 CRNN (mean, min, max, relative-to-min).
- CV control: 0.9165 on 292 lines. Test score of the line stage: v41 = 0.9117 (v40, the same stage with fewer trees and CTC features, 0.9121).

Final line text (the "v41 base"): `consensus_vote([crnn_stackmix, crnn_h128, crnn_v13, chosen_candidate], weights=[1, 1, 1, 2.5])` (`src/tta.py`).

---

## 6. Stage 2: word reranker v2 (`scripts/word_reranker_lib.py`)

Corrects individual words of the stage-1 output.

### 6.1 Slots

1. The base line is aligned word by word (Needleman-Wunsch, `_nd`/`_nw_align`) against 11 sources: 8 candidates + 3 CRNN texts.
2. Every alignment column where a source disagrees with the base is a slot of a kind: `sub` (substitute a word), `del` (drop a word), `ins` (insert a word).
3. Each slot has options = {base word, i.e. no-op} plus every proposed word.

### 6.2 Features (`featurize`)

- vote fractions (VLM sources and CRNN sources separately), number of distinct proposals, number of sources;
- character distance of the option to the base word;
- in-vocabulary flag (train vocabulary), log frequency, length delta;
- **for substitutions: local CTC likelihood by forced alignment** (`src/forced_align.py::ctc_forced_align`). The window is the aligned frame span of the base word, padded by `PAD_FRAMES = 2`, scored under the 6 CRNN in fixed order (`CTC_ORDER = CRALL`); a missing source is imputed with 10.0.

### 6.3 Labels (the v2 fix)

The reference is aligned the same way. v1 gave the "keep base word" option label 0 even when the base already matched the reference, because the alignment emits no event for matches. v2 records matches explicitly (`truth["sub"][pos]`, `truth["del"]` set, `truth["ins"]` dict of sets) and `_correct_option` labels the right option 1. Fixing this together with adding insertions and 6-CRNN CTC took LB from 0.913540 (v42) to 0.915446 (v43).

### 6.4 Models and decision rule

- One `GradientBoostingClassifier` per kind (`sub`, `ins`): 80 trees, depth 2, learning rate 0.05, subsample 0.8.
- **Deletions are dropped**: only ~197 examples, no measurable effect.
- A word is changed only if `P(best option) > P(no-op) + margin`, with **margin = 0.05** (chosen by CV: 0.0 to 0.3 grid).
- Insertions are applied from the highest word index to the lowest so positions stay valid.
- Trained on the 292 clean validation lines, applied to the test lines: 201 of 1374 lines change vs v41.

CV (292 lines, 8-fold x 3 seeds): base 0.91831 -> 0.92200 (+0.0037). Oracle ceiling with sub+del+ins is +0.042, so only about 9% of the achievable gain is captured.

---

## 7. Score progression (public LB, compliant lineage)

| Version | LB | What changed |
|---|---|---|
| v34 | 0.903464 | 3 CRNN + 7B r1, r2 + TRIDIS + TrOCR, distance rule |
| v35 | 0.904680 | + Qwen3-VL 2 epochs |
| v36 | 0.904510 | q3full instead of q3vl |
| v37 | 0.908134 | learned line reranker, 6 candidates |
| v38 | 0.911138 | + multicentury run 1 (7 candidates) |
| v39 | 0.911232 | + CTC features in line reranker |
| v40 | 0.912109 | + multicentury run 2 (8 candidates) |
| v41 | 0.911660 | reranker retrained with 150 trees: worse |
| v42 | 0.913540 | word reranker v1 (sub only, buggy labels, 3 CRNN CTC, margin 0.4) |
| **v43** | **0.915446** | word reranker v2 (sub+ins, fixed labels, 6 CRNN CTC, margin 0.05) |

Observed: the public LB captures about 40-50% of a CV gain.

---

## 8. Reproduction

Environment used: Python 3.13.3, scikit-learn 1.7.2, numpy 2.2.6, pandas 2.2.3.

```bash
# 1. Base line text (v41) : line reranker + vote on the test set
python scripts/decode_test_vote_compliant_rerank10.py --out submissions/vote4_compliant_rerank_ctc8_v41.csv

# 2. Word reranker on top of v41 (this produces v43)
python scripts/decode_test_word_reranker.py --out submissions/vote4_word_reranker_v43.csv
```

`decode_test_word_reranker.py` retrains both rerankers on the 292 clean val lines, re-decodes the 3 CRNN on the test set with the production parameters, reads the 8 candidate predictions registered in `ALL_CANDIDATES`, attaches the CTC features (6 CRNN test logits), applies the margin rule, and writes the CSV in SampleSubmission order.

Reproducibility check (2026-09-23): a rebuild with the current code (`scratchpad_v43_repro.csv`) is **not bit-identical** to the submitted file. It differs on 26 of 1374 lines (1.9%) and modifies 193 lines vs v41, against 201 for the submitted v43. Likely cause: the word reranker code or training state changed slightly after v43 was produced (for example, the 475-line and LM experiments touched `word_reranker_lib.py`); this has not been confirmed. The submitted CSV `submissions/vote4_word_reranker_v43.csv` remains the reference for the 0.915446 score. 

Root cause found (2026-09-23): the option lists were built from Python sets of strings, so their order depended on `PYTHONHASHSEED` and changed the training-row order of the gradient-boosting classifiers. `_options` now returns sorted lists. Two rebuilds under different hash seeds are identical, and the deterministic build (**v43d**) scored **0.915273264** on the public LB, -0.000173 vs v43 (0.915446247), i.e. within noise (20 of 1374 lines differ). `submissions/vote4_word_reranker_v43d.csv` is the reproducible reference; v43 is the historical best. Git tag: `v43d-deterministic`.

Registry of file -> script -> score: `SUBMISSIONS.md`. Experiment journal: `STRATEGY.md`.

---

## 9. What did not help (all measured)

- 7B NLL judge: worse than the best single candidate.
- Extra CRNN as line-reranker candidates: worse. Extra CRNN distance arbiters: +0.0014 CV only.
- More epochs on the same data: worse. Pseudo-labels (166 lines) on the 3B: 0.1128 -> 0.1165.
- Extra validation lines for the line reranker: about +0.001.
- Word bigram LM feature: +0.0037 vs +0.0038 without, no gain. Training the word reranker on 475 lines: +0.0038, same as 292.
- Deletion model: inert. InternVL3: license unclear. SmolVLM2-2.2B: too slow and CER 0.34, abandoned.

---

## 10. Known gaps and honest limits

- Weights for `mc` (multicentury run 1) were not saved; only `mc2` weights exist. Zindi requires reproducible weights and inference code.
- The 292-line rerankers depend on the pickled caches and `val_logits.npz` files listed in section 3; keep them with the submission package.
- The v43 test base is the v41 CSV, so v43 is reproducible only through v41 first.
- Selection and voting are saturated (line-level CV plateau about 0.910, oracle 0.921). The word reranker plateaus at about +0.004 CV with vote, CTC, vocabulary and bigram-LM signals.
- Realistic next lever: a new independent compliant reader (needs GPU). Reaching 0.93 is estimated at about 10-15%, a top-3 finish lower.
- Compliance to-do: confirm the exact Zindi rule on sharing data with collaborators, and add attribution notices for Qwen-derived weights when distributing.
