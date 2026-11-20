# R.O.A.D. Barbados Historic Handwriting Challenge

A handwritten text recognition (HTR) pipeline for 17th-century English secretary-hand manuscripts, built for Zindi's
["R.O.A.D. Barbados Historic Handwriting Challenge"](https://zindi.africa/) (closed 2026-10-05).

**Final public leaderboard score: `0.923644138`** — submission [`submissions/cand_F15_f13_plus_tta2.csv`](submissions/cand_F15_f13_plus_tta2.csv).

```
score = 0.5 * (1 - word_edits_per_line / 12) + 0.5 * (1 - char_edits_per_line / 55)
```

This repository is the full, working history of that effort: every script that produced a submission, every
model that was fine-tuned, every negative result, and the reasoning behind each decision — not a cleaned-up
retrospective. See [Project journey](#project-journey) for the honest version of how the score moved.

## Result at a glance

| Milestone | Score | What changed |
|---|---|---|
| 7-candidate ensemble + PP-OCRv6 voice (`F2`) | 0.919602 | Baseline: 3 CRNNs (from scratch) + 7 VLM/LM text candidates, two-stage reranker |
| + Florence-2, fine-tuned, as an independent candidate (`F8`) | 0.922289 | First Florence-2 win |
| + a second Florence-2 training run as another candidate (`F10`) | 0.922709 | Confirms: *more independent candidates*, not *one better candidate*, is the lever |
| + a third Florence-2 candidate (same weights, alt-fold decode only, no retraining) (`F13`) | 0.923630 | Cheapest possible win: a different image fold of an *already-trained* model |
| + a fourth Florence-2 candidate (`F15`, **final**) | **0.923644** | Marginal (+0.0000143) — the mechanism visibly plateaus here |

Every further attempt to push past this point — a 5th/6th/7th candidate from the same Florence-2 lineage, three
different new VLMs (Moondream2, Phi-3.5-vision, InternVL3.5) fine-tuned and added to the ensemble — **scored
worse** than `F15`. That is itself the main finding of the second half of this project; see
[Project journey](#project-journey).

## How it works

Two-stage, per-line reranker over outputs from multiple independently-trained models — never a single
end-to-end model, and never a plain majority vote of finished files (both were tried and both underperform
this design, see `STRATEGY.md`).

```
                    ┌─────────────────────────────────────────────────────────┐
                    │                     INPUT: one line image                │
                    └─────────────────────────────────────────────────────────┘
                                              │
                ┌─────────────────────────────┼─────────────────────────────┐
                ▼                             ▼                             ▼
      3x CRNN (from scratch)        CTC voices (PP-OCRv6,         11 text candidates:
      CNN+BiLSTM+CTC,               zero-shot + fine-tuned)        Qwen2.5-VL-7B, Qwen3-VL-4B,
      beam search + char LM                                        TrOCR, TRIDIS, Multicentury,
                                                                     Florence-2 x4 (LoRA, one
                                                                     fine-tune + 3 alt-fold decodes
                                                                     of the SAME weights)
                └─────────────────────────────┼─────────────────────────────┘
                                              ▼
                          ┌───────────────────────────────────────┐
                          │  STAGE 1 — line reranker (GBR)          │
                          │  picks the single best WHOLE-LINE text  │
                          │  candidate per line, using CTC-voice    │
                          │  agreement + text-agreement features    │
                          └───────────────────────────────────────┘
                                              ▼
                          ┌───────────────────────────────────────┐
                          │  STAGE 2 — word reranker (2x GBC)       │
                          │  per-word substitution/insertion fix-   │
                          │  ups against the CTC voices, margin-    │
                          │  gated so it only overrides on signal   │
                          └───────────────────────────────────────┘
                                              ▼
                                      final submission line
```

**The single biggest lever discovered in this project**: giving the line reranker *multiple independent decodes*
of Florence-2 (fine-tuned on this dataset, with a line-folding trick that squashes a 17:1 aspect-ratio line into
a square image at ~2.3x the effective resolution of a naive resize — `scripts/florence_fold.py`) as *separate
named candidates* consistently helped, even when one of those candidates was objectively weaker on its own.
What did **not** work: picking the single best model and shipping it alone, or majority-voting separately-built
submission files after the fact. The reranker needs multiple *genuinely different* opinions per line to arbitrate
between, and the ones that worked here all came from the same model family with inference-time decorrelation
(different crop/fold jitter), not from switching model families.

## Repository layout

```
README.md              this file
LICENSE                MIT (this repo's own code only — see LICENSES.md for third-party model weights)
RECORD_PIPELINE.md      the technical deep-dive: exact architecture, every lever, exact reproduction commands
SUBMISSIONS.md          registry of every submission ever made: file -> build command -> public score -> what it tested
STRATEGY.md             full chronological journal (large) -- every decision, measurement, failure and fix, as it happened
WEIGHTS_INVENTORY.md    every fine-tuned checkpoint actually used, with sha256 hashes
WEIGHTS_SHA256.txt      the hashes referenced above, in plain sha256sum format
LICENSES.md             license of every third-party base model used or fine-tuned
REFERENCES.md           verified bibliography for every model/technique cited
docs/archive/           point-in-time planning docs (pre-launch checklist, an early status report), kept for history

src/                    reusable building blocks: data split, character LM, LM-guided beam search,
                         positional vote, forced CTC alignment, the official metric
scripts/                ~150 scripts, three kinds (see scripts/README.md for the full index):
                           build_*_notebook.py   -> generate Kaggle training/inference notebooks
                           decode_test_*.py,
                           run_variant.py         -> local CPU decoding, voting, reranking -> submissions/*.csv
                           analyze_*.py,
                           validate_*.py          -> offline validation (hold-out, bootstrap, ablations)
notebooks/              one folder per generated notebook + its kernel-metadata.json;
                         kaggle_output_*/ (downloaded run outputs) are NOT tracked in git (see .gitignore)
data/                   small reference files (frozen validation IDs, etc.); raw competition data is NOT tracked
submissions/            every submission file ever produced, see SUBMISSIONS.md for what each one is
tests/                  unit tests for src/
```

## Reproducing the final submission

**Step 0 — data.** Competition data is not redistributed here (Zindi's rules forbid it). Download `Train.csv`,
`Test.csv` and the line images from the competition page into `data/raw/` and `data/kaggle_dataset/images/`.

**Step 1 — fine-tune Florence-2 (GPU, ~2.5h on a T4, four times with slightly different settings).**
`scripts/build_florence2_finetune_notebook.py` generates the exact Kaggle notebooks used (`florence2_ft`,
`_ft_r2`) and `scripts/build_florence2_tta_notebook.py` generates the inference-only alt-fold decodes
(`florence2_tta`, `florence2_tta2`). Each training run needs the frozen 475-line validation split
(`scripts/frozen_val_ids.py`) and produces `val_preds.csv`/`test_preds.csv`/a LoRA adapter.

**Step 2 — every other candidate.** The 3 CRNNs, 2 PP-OCRv6 variants, and the Qwen/TrOCR/TRIDIS/Multicentury
candidates each have their own `build_*_notebook.py`. `WEIGHTS_INVENTORY.md` lists the exact checkpoint each
submission variant reads, with hashes to verify you have the right one.

**Step 3 — rerank (CPU, ~15-20 min):**

```bash
PYTHONHASHSEED=0 python scripts/run_variant.py line \
    --nomc --pp --ppft --florence2 --florence2both --florence2tta --florence2tta2 --tuned \
    --out submissions/var_F15_line.csv

PYTHONHASHSEED=0 python scripts/run_variant.py word \
    --nomc --pp --ppft --florence2 --florence2both --florence2tta --florence2tta2 --tuned \
    --out submissions/cand_F15_f13_plus_tta2.csv --base submissions/var_F15_line.csv
```

This exact pipeline (decode + vote + rerank) is deterministic and was verified byte-for-byte reproducible
against the submitted file multiple times during development (see `STRATEGY.md`, entries tagged
"determinism check").

## Project journey

The short version, for anyone who doesn't want to read the full journal:

1. **Baseline (0.9196)**: 3 CRNNs trained from scratch, decoded with a character-level language model via beam
   search, combined with 7 VLM/LM text candidates (Qwen2.5-VL, TrOCR, TRIDIS, a multicentury HTR model) through
   a two-stage GBR/GBC reranker.
2. **The Florence-2 discovery (0.9196 -> 0.9236)**: fine-tuning Microsoft's Florence-2 (MIT-licensed, native
   `transformers` support, line-folded input) and feeding it to the reranker as an independent candidate was a
   clear win. Adding a *second* independently-trained Florence-2, and then two more *inference-only* decodes of
   the *same* weights with different fold jitter, kept helping — up to four total Florence-2-family candidates.
   A fifth made things worse (`F16`), confirming the mechanism had a ceiling.
3. **Systematic screening of new VLM candidates**: before committing GPU time to fine-tuning anything, every
   new candidate model was probed zero-shot on 10 real lines first. This correctly rejected two
   OCR-specialized models (GOT-OCR2.0, Kosmos-2.5 — both hallucinated fluent *modern* English on 17th-century
   cursive) and correctly flagged three general-purpose VLMs as promising (Moondream2, Phi-3.5-vision,
   InternVL3.5 — in increasing order of zero-shot quality, InternVL3.5 scoring best at 0.40 normalized
   character distance).
4. **Fine-tuning those candidates and the real lesson**: Phi-3.5-vision and InternVL3.5 were both fully
   fine-tuned (LoRA, line-folded input) and added to the reranker. **Both made the ensemble worse**, including
   InternVL3.5, which was the single best standalone candidate of the entire project (val score 0.866, beating
   every Florence-2 variant). This is the project's central late-stage finding: past roughly five candidates,
   the two-stage reranker (trained on only 292 held-out lines) cannot reliably arbitrate a larger pool, and
   *a stronger new candidate does not fix this* — the bottleneck is the reranker's own training data, not
   candidate quality.
5. **A real bug, caught and fixed properly**: one fine-tuned candidate's greedy decoding occasionally produced
   degenerate repeated-token/repeated-phrase output (a known failure mode with no repetition penalty set).
   Because the scoring formula is not clamped at zero, a single such line could swing a whole submission's score
   by -0.02 even though it affected only 1-4 lines out of 1374. Two attempts to fix this at generation time
   (`no_repeat_ngram_size`, `repetition_penalty`) each triggered a CUDA assertion on the model's custom code
   path; the robust fix ended up being a small post-hoc sanitizer (`scripts/sanitize_degenerate_preds.py`) that
   detects and collapses repeating n-grams of any length before the text reaches the reranker.
6. **Where it ended**: participation closed at `F15`, 0.923644138. The stated goal was 0.93; the gap that
   remained is explained by finding #4 above, not by a lack of candidate model quality — the two-stage reranker
   architecture itself would need a redesign (more training data for it, a different selection mechanism, or
   fewer/better-chosen candidates) to go further, which is a different, larger piece of work than adding one
   more model.

For the complete, unedited account — every measurement, every dead end, every French/English mixed-language
note as it was written in real time — see `STRATEGY.md`. For the precise technical architecture and exact
reproduction commands for every submission, see `RECORD_PIPELINE.md` and `SUBMISSIONS.md`.

## Compliance

- Only competition-provided data was used for training. All base models are pretrained checkpoints released
  under licenses that permit commercial use and redistribution of fine-tuned derivatives (MIT or Apache 2.0 in
  every case used — see `LICENSES.md` for the full list with sources).
- The frozen 475-line validation split (`scripts/frozen_val_ids.py`) was fixed once, early, and never
  regenerated or peeked at during model selection beyond what each submission's `val_preds.csv` honestly
  reports.
- No external (non-competition) handwriting data was used. Synthetic data augmentation (StackMix) recombines
  pieces of the provided training images only.

## Environment

- **Local (CPU)** — Python 3.13, dependencies in `requirements.txt`. Sufficient for all decoding, voting,
  reranking and validation steps.
- **GPU (Kaggle, NVIDIA T4)** — every `build_*_notebook.py` script generates a fully self-contained notebook
  that installs its own dependencies on Kaggle. No bf16 hardware support on T4; fp16 (with fp32 weights +
  autocast where the model is small enough, fp16 weights directly where it is not) is used throughout.
