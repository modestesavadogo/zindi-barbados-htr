# Scripts index

~150 scripts accumulated over the project. This file maps them so you don't have to open each one. For *why*
each exploratory branch was tried or dropped, see `../STRATEGY.md`; for the exact commands behind the final
submission, see `../RECORD_PIPELINE.md`.

## Core pipeline (what actually produced the final submission)

| Script | Role |
|---|---|
| `run_variant.py` | Entry point for every submission variant this session. Patches `rerank_lib10.py` / `word_reranker_lib.py` module globals in place (adds/drops candidates, swaps hyperparameters) rather than duplicating the decode scripts. |
| `rerank_lib10.py` (+ `_lib.py`/`7`/`8`/`9` predecessors, kept for history) | Line-stage reranker: candidate registry, GBR feature construction. |
| `word_reranker_lib.py` | Word-stage reranker: per-word substitution/insertion GBC classifiers. |
| `decode_test_vote_compliant_rerank10.py` | Line-stage decode script (`run_variant.py line`) — its own `ALL_CANDIDATES` registry gets source-patched by `run_variant.py`. |
| `decode_test_word_reranker.py` | Word-stage decode script (`run_variant.py word`). |
| `decode_test_vote_qwen_arbitrated_nway.py` | Shared candidate-loading registry imported by both stages. |
| `florence_fold.py` | The line-folding trick (squash a 17:1 line into a square at higher effective resolution) — reused verbatim across every VLM candidate this project. |
| `frozen_val_ids.py` | The 475-line validation split, fixed once at the start and never regenerated. |
| `sanitize_degenerate_preds.py` | Post-hoc cleanup for degenerate repeated-token/phrase VLM decodes (see README "Project journey" #5). |
| `build_weights_inventory.py` | Regenerates `../WEIGHTS_INVENTORY.md` / `../WEIGHTS_SHA256.txt` from the checkpoints actually present. |

## Model builders used in the final candidate pool

Each generates a self-contained Kaggle notebook (installs its own deps, trains or decodes, writes
`val_preds.csv`/`test_preds.csv`).

- `build_florence2_finetune_notebook.py`, `build_florence2_tta_notebook.py` — Florence-2, the project's main lever (4 candidates in the final submission: one fine-tune + resumed run + 2 inference-only alt-fold decodes).
- `build_qwen7b_finetune_notebook.py`, `build_qwen_lineage_notebooks.py` — Qwen2.5-VL-7B and Qwen3-VL-4B LoRA fine-tunes.
- `build_trocr_finetune_notebook.py`, `build_tridis_recover_notebook.py`, `build_multicentury_finetune.py` — the other fine-tuned VLM/encoder-decoder candidates.
- `build_ppocr_finetune_notebook.py` — PP-OCRv6 medium, used both as a fine-tuned CTC voice and a zero-shot one.
- `build_notebook.py`, `build_notebook_h96_stackmix_best.py`, `build_crnn_fulldata_notebook.py` — the 3 from-scratch CRNNs (stackmix, h128, v13).

## Explored candidates that were tested and NOT shipped

Each was zero-shot-probed (and sometimes fully fine-tuned) before a decision. Full reasoning in `STRATEGY.md`.

- `build_gotocr2_finetune_notebook.py`, `build_kosmos25_zeroshot_notebook.py` — OCR-specialized models; **rejected**, hallucinated fluent modern English on historical cursive.
- `build_moondream2_zeroshot_notebook.py` — promising zero-shot (0.55 normalized distance), not pursued to fine-tune before `phi35vision`/`internvl35` were.
- `build_phi35vision_zeroshot_notebook.py`, `_finetune_notebook.py`, `_infer_notebook.py` — fully fine-tuned, **added to the ensemble and made it worse** in every tested configuration.
- `build_internvl35_zeroshot_notebook.py`, `_finetune_notebook.py`, `_infer_notebook.py` — best *standalone* candidate of the whole project, **still made the ensemble worse** when added — the key late-stage finding (see README).
- `build_churro_zeroshot.py`, `build_htrvt_notebook.py`, `build_kraken_notebook.py`, `build_smolvlm2_finetune.py`, `build_multicentury_zeroshot.py`, `build_trocr_tridis_zeroshot_notebook.py`, `build_qwen3vl_test.py`, `build_qwen_vision_ab.py` — earlier screening probes, superseded or inconclusive.

## Qwen lineage exploration (pre-Florence-2 era)

A large family of `build_qwen_*_notebook.py` scripts (`grpo`, `soup`, `stackmix_native`, `pseudolabel`,
`smooth`, `fulldata`, `colab`, `judge`, `word_judge`, `tta_temp`) and their matching
`decode_test_vote4_qwen_*.py` / `decode_test_vote5_*.py` decode scripts. These were the main lever before
Florence-2 was discovered; kept for history and because some of their outputs (`qwen7b`, `qwen7b_r2`) are still
candidates in the final pool. Not relevant to reproducing the final submission beyond those two.

## Superseded decode/vote scripts

`decode_test_vote4*.py`, `decode_test_vote5*.py`, `decode_test_ensemble3.py`, `decode_test_lm.py`,
`decode_test_mbr.py`, `decode_test_tta.py`, `decode_test_vote_compliant_rerank.py` (and `7`/`8`/`9`),
`decode_test_vote_qwen_arbitrated.py`/`_word.py` — earlier iterations of the voting/reranking mechanism,
each superseded by the next `rerank_libN.py` generation. `run_variant.py` + `rerank_lib10.py` is the current
and final version.

## Analysis & validation

`analyze_*.py`, `validate_*.py`, `check_error_correlation.py`, `eval_val_lm.py`, `explore_votes_all.py`,
`bootstrap_best_vote.py`, `simulate_pseudo_labeling.py`, `inspect_augmentation.py`,
`scan_train_labels_zeroshot.py` — offline diagnostics used to decide whether a candidate, a pool composition,
or a reranker setting was worth keeping. Each one's conclusion is recorded in `STRATEGY.md` at the point it
was run, not in the script itself.

## Data / label preparation

`extract_pseudo_labels.py`, `extract_ppocr_logits.py`, `extract_vgsl_logits.py`, `build_extended_val.py`,
`build_pseudo_labels_full.py`, `build_char_error_model.py`, `build_word_judge_inputs.py`,
`stackmix_generate.py`/`_native.py`, `build_stackmix_bank.py`/`_native.py`, `finalize_multicentury2.py`,
`merge_lora_soup.py`.

## One-off tuning, testing, and operational scripts

`tune_lm_decode.py`, `tune_vote4_lm_weight.py`, the various `test_*.py` ablation scripts, `watch_and_finalize.py`,
`watch_kernels.py` (Kaggle kernel polling helpers used during long unattended runs), `build_submission_ensembles.py`.
