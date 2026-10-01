# R.O.A.D. Barbados Historic Handwriting Challenge — Strategy & Status

Zindi competition: https://zindi.world/competitions/road-barbados-historic-handwriting-challenge
Prize $25,000. Closes 2026-10-04. Zindi username: DataMode (le rang 343 date de la PREMIERE soumission ;
le rang actuel n'est pas releve dans ce journal).

> **ETAT ACTUEL (mis a jour le 2026-09-19)**
> - **Meilleur score public : 0.911682805** -- `submissions/vote4_qwen_arbitrated_11way_v30.csv`
>   (arbitrage par ligne entre 11 candidats VLM, arbitre = consensus de 3 CRNN, puis vote final).
> - Trajectoire : CRNN seul 0.8151 -> vote 3 CRNN 0.8852 -> + Qwen 3B 0.8983 -> entrainement
>   integral 0.9031 -> arbitrage a 2 candidats 0.9064 -> a 7 candidats 0.9088 -> a 11 candidats 0.9117.
> - En cours : lignages Qwen independants `x1` (seed 7, val tenu a l'ecart) et `y1` (seed 11, integral
>   + StackMix natif), et Qwen 7B round 2 (1 epoch) -- candidats supplementaires pour l'arbitrage.
> - **Documents** : `README.md` (vue d'ensemble, reproduction, limites connues), `SUBMISSIONS.md`
>   (fichier -> script -> score public), `REFERENCES.md` (bibliographie verifiee ; renvois `[Rn]`), ce journal
>   (decisions et mesures).
> - **Lire ce journal** : il est CHRONOLOGIQUE (on ajoute a la fin) ; une section plus tardive peut
>   corriger une plus ancienne. Les corrections sont annotees `[CORRIGE ...]` ; en cas de doute, la
>   section la plus recente et `SUBMISSIONS.md` font foi. Les sections « Modeling attempts so far » et
>   « Remaining plan » ci-dessous decrivent l'etat du 10 septembre et sont HISTORIQUES.

## Data
- 5,472 line-crop images (`data/kaggle_dataset/images/*.jpg`), split via `Train.csv` (4,098 labeled) / `Test.csv` (1,374 unlabeled ; [CORRIGE : ecrit 1,373 a l'origine, 4,098 + 1,374 = 5,472]).
- Content: 17th-18th century English secretary-hand legal/land documents (deeds, land conveyances). Archaic letterforms, ligatures, long-s, heavy cursive. Transcriptions preserve historical spelling ("publique" not "public") and paleography markup (`^ _ | ~` for abbreviations/insertions).
- 81-character vocabulary (letters, digits, punctuation, markup). Label lengths 37-120 chars, mean 62.
- Image heights are bimodal: ~75% at 34-120px, ~25% at 300-530px (different scan batches), aspect ratio ~18:1 (w:h) in both — CRNN preprocessing resizes to a fixed height so this washes out naturally.
- A handful of near-duplicate/overlapping-crop lines exist in Train.csv (same passage transcribed more than once) — handled via group-aware splitting (see Validation).

## Evaluation metric -- CORRECTED (was wrong for most of the session, see below)
**Real metric, from the official competition Info page (not a starter script):**
`final = 0.5 * CER + 0.5 * WER`, and both CER/WER are **micro-averaged**: total edit distance
summed across the whole corpus divided by total reference length -- NOT a mean of per-sample
ratios. This is what "longer reference transcriptions are weighted more heavily" means in the
rules text. Zindi's public leaderboard displays `1 - final` (higher is better).

**What went wrong:** for most of this session, decode tuning (alpha/beta grid searches, model
comparisons) used `final = 0.7*CER + 0.3*WER` with per-sample-mean (macro-average) CER/WER,
sourced from the Kraken-OCR starter kit's `eval_metrics.py` rather than the actual competition
rules page. That starter script was apparently just its own internal validation default, not
the real scoring formula.

**How this was caught and confirmed:** re-reading the official Info page directly (prompted by
a user challenge about proactively verifying assumptions rather than waiting to be corrected).
Confirmed correct by recomputing our submitted model's val score under the new formula:
0.1275, vs `1 - public_score` = `1 - 0.8732` = 0.1268 -- a 0.0007 gap. The OLD formula's val
score for the same model was 0.1030, a 0.0238 gap from the same public score. The corrected
formula's near-zero gap is what confirms it's the real one -- and retroactively explains the
"calibration gap creeping up slightly" noted earlier as a possible val-overfitting signal: it
wasn't overfitting, it was the wrong formula the whole time.

**Practical impact of the fix, checked directly:** re-tuned alpha/beta under the corrected
objective on the full val set -- best found (alpha=0.6, beta=0.0) scores 0.1272 vs the
submitted config's 0.1268 [computed against the wrong val_final of 0.1030 before, now 0.1275]
-- a ~0.2% difference, i.e. negligible. So the wrong formula did NOT meaningfully mislead any
decode-parameter decision in practice; its real cost was corrupting the calibration/trust
picture (the val-overfitting scare) and would have corrupted any future decision that assumed
CER mattered ~2.3x more than WER (e.g. architecture choices that trade WER for CER).
**All future val_final numbers in this doc use the corrected metric** (`weighted_corpus_cer_wer`
in `src/metrics.py`) -- expect them to read noticeably higher (worse-looking) than earlier
session numbers for the *same* underlying model quality; that's the formula, not regression.

## Competition rules — key implications (full rules pasted into conversation, not reproduced here)
- **Pretrained models ARE allowed** if openly available — validates fine-tuning TrOCR/Kraken.
- **Only the provided dataset may be used for training** — pretrained-model weights are fine (they were trained on external data by someone else), but we may NOT mix in an external labeled dataset (e.g. IAM) ourselves.
- No AutoML, no paid/credit-card-gated tools, no manual data manipulation (all data work must be in code — already true of everything here).
- 5 submissions/day, 200 total. Discipline: validate locally before spending a submission (already the pattern in use).
- Reproducibility matters if we place top 10 (code review). **Not yet hardened**: no `torch.backends.cudnn.deterministic`, DataLoader `num_workers>0` with custom `random`-based augmentation. Cheap fix, not yet done.
- Competition data (images + CSVs) uploaded to Kaggle as a **private** dataset for training access — verified private (returns 404 unauthenticated), compliant with the no-redistribution clause.

## Compute setup
- Local machine: CPU only, 7.75GB RAM — fine for EDA/preprocessing, not training.
- Kaggle: free GPU via `kaggle kernels push`/`kernels output` (CLI configured, account `modestesavadogomaths`). GPU quota: 30h/week, ~6.5h+ used so far.
- **Recurring Kaggle-environment gotchas hit so far** (all now worked around, worth knowing for any new notebook):
  1. Dataset can still be "processing" right after `kaggle datasets create` returns — pushing a kernel immediately can race it. Wait / verify `ready` status first.
  2. `/kaggle/input` mount path is `/kaggle/input/datasets/<owner>/<slug>/...` (three levels), not the classic `/kaggle/input/<slug>/`. Use a recursive `os.walk` search for a known filename, not a fixed path.
  3. Default-assigned GPU can be a Tesla P100 (Pascal, sm_60), and the preinstalled PyTorch on the current Kaggle image has **dropped sm_60 kernels** — any CUDA op fails with "no kernel image available". Explicitly requesting `machine_shape: GpuT4x2` in kernel-metadata.json is silently ignored by the server (reverts to generic "Gpu"). Working fix: `pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118` (still ships Pascal kernels), requires `enable_internet: true`.
  4. If a package also needs `torchvision` (e.g. kraken), reinstalling only `torch` leaves a mismatched `torchvision` build → `RuntimeError: operator torchvision::nms does not exist`. Must pin a matching `torchvision==0.19.1` alongside `torch==2.4.1`.
  5. `kaggle kernels output` (the CLI) crashes on Windows with `UnicodeEncodeError: 'charmap' codec can't encode...` whenever the log contains certain Unicode content — the CLI opens the log file with the OS default (cp1252) encoding, not UTF-8. Workaround: call `PYTHONUTF8=1 python -c "from kaggle.api.kaggle_api_extended import KaggleApi; ..."` directly instead of the `kaggle` CLI binary.
  6. Writing large numbers of files (e.g. thousands of symlinked training images) into `/kaggle/working/` makes them all count as tracked kernel *output*, which can make `kernels output` time out or hit `429 Too Many Requests` when trying to list/fetch them afterward. Use `/kaggle/temp/` for scratch data that doesn't need to be an artifact.
  7. Kaggle does not expose any log/progress output for a kernel while it is still `RUNNING` — only after it reaches a terminal state (`COMPLETE`/`ERROR`/cancelled). No way to peek at epoch-by-epoch progress mid-run via the API. Also no CLI/API method to cancel a running kernel — only possible from the Kaggle web UI.

## Modeling attempts so far

### 1. CRNN + CTC (from scratch) — **done, submitted, on leaderboard**
CNN → BiLSTM → CTC head (10.8M params), trained on Kaggle T4/P100.
- First full training run **silently failed to learn anything** (loss plateaued ~3.0-3.4, predictions collapsed to near-constant short garbage like "toe"/"aoe"). Root causes found and fixed:
  - **Real bug**: the validation-scoring loop compared predictions against references in the wrong order (predictions came from a width-bucketed `DataLoader`, references were pulled from the dataframe in original row order) — so the reported CER/WER, and therefore the LR scheduler and early-stopping decisions, were driven by meaningless noise all along.
  - **Real instability**: computing `CTCLoss` inside fp16 `autocast` is a known trigger for collapse to a degenerate output. Fixed by casting logits to fp32 before the loss.
  - Also lowered LR (1e-3 → 5e-4) with a warmup, and loosened epoch budget (40→60, patience 6→10) since the scoring signal is now trustworthy.
- After the fix: **val CER 8.11% / WER 29.03%** (best epoch 47, early-stopped at 57).
- Submitted (`crnn_baseline_v1_cer0.081.csv`) → **Zindi public score 0.8151**, rank 343.
- Beam search decoding (width 10, no LM) as a free improvement over greedy: **CER 8.15%→8.07%, WER 29.08%→29.03%** on val — small but real gain. Submitted as `crnn_beam_v2_cer0.0807.csv` (not yet confirmed on the public leaderboard at time of writing).

### 2. Kraken-OCR fine-tune (pretrained, per Zindi's own starter kit) — **in progress, several false starts**
Attempted to fine-tune a Kraken pretrained model via `ketos train --resize new`, following the starter kit's pattern but adapted to run standalone on Kaggle (the starter assumes a fixed local repo layout that doesn't exist here).
- v1-v2: failed on the `/kaggle/input` mount-path and thousands-of-output-files issues above (env issues, not modeling issues).
- v3: `ketos train -i <DOI>` failed — `-i`/`--load` needs an actual local file path, not a bare Zenodo DOI string; the starter's own `kraken get <doi>` pre-fetch step had been skipped. Fixed by calling `kraken get` first and resolving the downloaded `.mlmodel` path.
- v4: `torchvision::nms` ABI crash (see gotcha #4 above). Fixed.
- **v4 (after those fixes) actually started training — and was left running by mistake for 4h20m before being manually stopped.** Diagnosis after the fact: the starter kit's default base-model DOI (`10.5281/zenodo.10592716`) resolves to **CATMuS-Print [Large]** — confirmed via Zenodo: a *printed-text* model (wrong visual domain — we have handwriting) and explicitly the **largest** size variant in the CATMuS family. Only 3 epoch checkpoints were saved in 4+ hours (~80-90 min/epoch), consistent with a genuinely oversized model rather than a hang.
- v5 (current): switched the base model to **CATMuS Medieval** (`10.5281/zenodo.12743230`) — confirmed via Zenodo/paper title to be an actual handwritten-manuscript HTR model (Old/Middle French, Latin, Spanish, Italian — different languages than ours, but the right domain: pen strokes, not typeset glyphs). Also added hard guardrails this time: epoch cap lowered 30→15, explicit `--lag 5` early stopping, and switched the training subprocess from buffered to streamed output (previously nothing printed until the *entire* multi-hour `ketos train` call returned — a blind spot that contributed to not catching the v4 problem sooner).
- **v5 status as of this writing: still `RUNNING`, ~2.5h+ elapsed.** No result yet. Estimate given to the user: 30min-3h was the plausible range; approaching the point where it's fair to suspect Medieval may also be heavier than hoped and reconsider.

### 3. TrOCR fine-tune — not started
Planned as the third model per the original strategy; deprioritized while chasing the Kraken path. Worth reconsidering given how much wall-clock the Kraken attempts have consumed for zero result so far.

## Open questions for a deeper strategic pass
- Is continuing to chase Kraken fine-tuning worth it given the wall-clock cost so far (multiple failed attempts, ~4.5h+ of GPU time with zero completed result), versus pivoting that effort to TrOCR or to improving the CRNN further (larger model, more augmentation, longer training)?
- Is there a smaller/faster Kraken base model in a closer domain (e.g. an English-specific or early-modern-period model) worth searching for, instead of Medieval's French/Latin/Spanish/Italian focus?
- Should determinism/reproducibility hardening happen now (cheap, low priority at rank 343) or be deferred until closer to a top-10 position?
- Ensemble strategy once 2+ working models exist: simple selection by per-sample confidence, or a proper ensemble?
- Given the small (~4K line) training set and the competition's "only the provided dataset" rule, how much further can augmentation realistically buy vs. architecture/pretraining choices?

## Decoding analysis (the decisive finding)

Diagnosis: the bottleneck was **decoding, not vision**. Evidence gathered before changing anything:
- Held-out char entropy is 1.52 bits/char with a 6-gram LM (vs 4.40 unigram) — highly formulaic legal boilerplate. (An earlier 0.79 figure was measured in-sample and was optimistic.)
- 92.2% of held-out val words already appear in the train vocabulary; 76% of 7-char n-grams do.
- The model emitted **20.5% non-words** vs a 7.8% natural OOV rate — i.e. ~13% of output tokens were invented garbage (`ther`, `thes`, `tto`, `ith`, `befone`), one- to two-char errors on the corpus's most frequent words.

Result on the full val split (LM fit on train split only during tuning):

| decode | CER | WER | final (0.7·CER+0.3·WER) |
|---|---|---|---|
| greedy | 8.16% | 29.19% | 0.1447 |
| beam width 24, no LM | 8.48%* | 30.30%* | 0.1503* |
| **beam 24 + char 6-gram LM (α=0.8, β=1.5)** | **6.42%** | **20.88%** | **0.1076** |

\* measured on a 150-sample subset. Beam search *without* an LM is worth ~nothing (0.1505→0.1503) — it only reshuffles the same visual posteriors. The LM supplies information that is not in the image.

**25.6% relative improvement, decode-only — no retraining.** Non-word rate fell 20.5% → 9.0%, converging on the 7.8% natural rate. Tuned hyperparameters: order 6, backoff 0.7, α=0.8, β=1.5, beam 24, top_k 8.

Infrastructure note: per-frame logits for val+test are dumped once by the `logit-dump` kernel and decoded locally on CPU, so decoding experiments cost **zero GPU quota** and iterate in minutes.

## Resolution experiment (h=64 -> h=96) and its follow-ups

- **h=96 beats h=64 after LM decode** (0.1087 -> 0.1052 on full val at beam 16; 0.1076 -> 0.1036
  at beam 24, submission config), even though the two were roughly tied at the greedy level.
  Real gain (CER improved, the LM converts that into a bigger word-level win) but note the CNN's
  flattened feature dim scales with height (10.8M -> 12.9M params), so this is "h=96 config beats
  h=64 config," not a clean isolation of resolution alone.
- Two REAL bugs caught before they could invalidate the result: (a) `MAX_WIDTH` must scale with
  height -- the old 2048 cap silently truncated 19.2% of lines at h=96, measured before running;
  (b) activation memory was checked (~9.5GB at batch 16 on a 16GB card) before committing GPU time.
- **Longer training (55ep cap -> 85ep cap) made it WORSE, not better** (val final 0.1444 -> 0.1461
  at greedy). The initial "undertrained" diagnosis was wrong -- the 55-epoch run had actually
  plateaued around epoch 50 (val CER oscillating 0.081-0.082), it just looked noisy rather than
  converged. Early stopping correctly caught this at epoch 67 but by then it had drifted slightly
  past its own best point. Lesson: a noisy plateau and genuine undertraining look similar on a
  short window: check more epochs of history before concluding either way.
- **Frame-level logit ensembling confirmed broken, twice now** (different training runs, same
  failure: ensemble scores far worse than either model alone -- 0.1424 vs 0.1030/0.1052 alone).
  Root cause stands: independently-trained CTC models don't share frame alignment, so averaging
  softmax probabilities frame-by-frame combines misaligned distributions. Ruled out as an approach;
  proper ensembling here would need to be hypothesis-level (ROVER-style), not frame-level.
- **alpha/beta re-tuned on the correct model's logits** (the original 0.8/1.5 had been tuned on
  h=64 logits, then reused on h=96 without re-checking). New optimum: alpha=0.6, beta=1.5 --
  confirmed on the full 512-sample val set: final 0.1036 -> 0.1030. Small (0.6% relative) but real.
  One hypothesis that did NOT pan out: negative beta (word-insertion penalty) was expected to fix
  the "spurious space inserted" error pattern (the single most common error, 32 occurrences in a
  250-line audit) but positive beta=1.5 wins at every alpha tested. The LM's word-bonus apparently
  recovers more elsewhere than it costs via mis-splits.

## Error analysis on the best model (v9, h=96 + LM)
- Per-sample CER is heavily skewed: median 4.1%, p90 12.9%, p99 44.3%. **The worst 10% of lines
  account for 41% of all character errors.** 16% of lines are decoded perfectly.
- Error type mix: substitutions 55%, deletions 34%, insertions 10%.
- Top confusions: spurious space insertion (32x, worst single pattern), case confusion
  S<->s / E<->e / T<->t (~37x combined -- archaic/erratic capitalization), deleted punctuation
  including the paleography markup character `^` (~41x combined).
- Non-word rate in predictions is down to 9.5%, close to the 7.7% natural floor in real text --
  the LM has largely exhausted the "fix invented garbage words" lever. Further gains have to come
  from better visual evidence (the recognizer) or a smarter LM (proper smoothing, not stupid
  backoff), not from decoding harder against the same logits.

## Submissions so far
1. `crnn_baseline_v1_cer0.081.csv` — greedy decode CRNN. Zindi public: **0.8151** (rank 343).
2. `crnn_beam_v2_cer0.0807.csv` — beam search, no LM. Marginal; public score not confirmed.
3. `crnn_lm_v3.csv` (h=64 + LM, alpha=0.8/beta=1.5) — val final 0.1076. Zindi public: **0.8693**.
4. `crnn_h96_lm_v4.csv` (h=96 + LM, same decode params) — val final 0.1036. Zindi public: **0.8729**.
5. `crnn_h96_lm_v5_retuned.csv` (h=96 + LM, re-tuned alpha=0.6/beta=1.5) — val final 0.1030
   (old 0.7/0.3 macro metric). Zindi public: **0.8732**.
6. `crnn_stackmix_lm_v6.csv` (h=96 + StackMix synthetic data + LM, re-tuned alpha=0.8/beta=0.5)
   — val final **0.1188** (corrected 0.5/0.5 micro-avg metric). Zindi public: **0.8773**.
   StackMix alone: greedy CER 0.0791->0.0724 (8.5% relative), WER 0.2968->0.2635 (11.2%),
   measured on 100% real held-out val data. Current best submission.

**Calibration check (useful going forward):** public score tracks `(1 - val_final) - gap`. Under
the corrected metric, gap is small and stable: 0.0007 (sub 5, recomputed) -> 0.0039 (sub 6).
The earlier "gap creeping up, might be val-overfitting" worry (logged under the OLD, wrong
0.7/0.3 macro-average formula) is retired -- see the metric-correction section above. Corrected
val_final is now a reliable predictor; keep trusting it to decide what's worth a submission.

**Where this leaves us vs the leaderboard:** leader is at 0.9325 (implying val_final ~= 0.0445).
We are at 0.1030. Closing that gap needs roughly halving our error, not incremental decode tuning
-- the LM/resolution/ensembling levers explored above are each worth low-single-digit percent.
That points toward a genuinely stronger recognizer (TrOCR fine-tune) as the next real move, not
further CRNN or decode iteration.

## HTR-VT (ResNet+ViT+CTC, SAM, span masking) -- ABANDONED after 4 clean attempts
Found via literature search (Li et al. 2025, Pattern Recognition [R4] -- [CORRIGE 2026-09-19 : ecrit « Zhao » a l'origine, erreur]) as a low-risk complement to
the CRNN: same CTC paradigm (all our LM/decode/forced-alignment infra applies unchanged), small
model, no pretraining needed, purpose-built to fight overfitting on small datasets like ours.

All 4 attempts converged to the identical degenerate collapse (CER ~0.984, train_loss flat,
model predicting near-nothing):
1. Baseline config -> collapsed.
2. Disabled span masking for the first 5 epochs (hypothesis: masking 40% of tokens from a
   cold random init denies the model any clean bootstrap signal) -> collapsed identically.
   Hypothesis ruled out by clean ablation.
3. Added the LR warmup the paper's recipe specifies but my first port had dropped (1000-step
   linear ramp before cosine decay) -> collapsed identically. Ruled out.
4. Removed SAM entirely (plain AdamW) -> collapsed identically (train_loss even slightly
   *higher* without SAM, so SAM wasn't the problem either). Ruled out.

Three independent, well-evidenced hypotheses eliminated by direct ablation, each confirmed not
to be the cause. The actual bug is something more fundamental (projection layer, position
embedding scale, init, or something not yet identified) that would need real further
investigation to find -- a 4th guess would no longer be evidence-backed the way the first three
were. ~1.75h GPU spent across the 4 runs with zero working result. Decision (explicit user
call): stop here. Doesn't invalidate the underlying idea, just this specific execution attempt --
could be revisited later with fresh eyes, but not a good use of remaining GPU budget right now
given two other paths (h=128 CRNN, Qwen) are actively working.

## Remaining plan (in priority order)
- **Higher-resolution CRNN (h=128), in progress.** Deep error analysis found the large-scan
  cluster (25% of data) carries 2.35x the CER of the small-scan cluster, and h=64->96 already
  measurably shrank that gap -- direct evidence more resolution helps disproportionately where
  it's needed. Early signal from the live run: converging ~1 full epoch faster than h=96 at the
  same CER level.
- **Qwen2.5-VL LoRA**, queued. Biggest-ceiling bet; oracle-rescoring diagnostic (92% of errors
  are the model confidently preferring the wrong answer, not a search/beam-width problem)
  further validates that real recognition-quality improvement, not decode tuning, is what's
  needed to close the remaining gap to ~0.93.
- **N-best cross-model rescoring** (not yet built): once 2+ working models exist, generate
  top-N text hypotheses from one, have the other score/rerank them as complete text. Sidesteps
  the proven-broken frame-level logit averaging (tried twice, failed both times -- see above).
- **Pseudo-labeling**: parked, not abandoned. Needs a real confidence signal (beam score margin
  between top-2 hypotheses) before it's usable -- the naive max-softmax proxy tested was far
  too uniform (96.9% of test predictions looked "confident") to discriminate trustworthy from
  risky pseudo-labels.
- Kneser-Ney LM: tried, genuinely worse than stupid-backoff (val perplexity 3.39 vs 2.86).
  Abandoned, not pursuing further without a different LM architecture (e.g. neural) to justify it.
- Kraken / TrOCR: deprioritized earlier in the session -- Kraken consumed ~4.5h GPU across 5
  attempts for zero completed result; TrOCR ruled out architecturally (13x aspect-ratio squash).

---

# Session du 11-12 septembre 2026 : ensembles, TTA, et le verrou perceptif

Progression des soumissions sur cette session : **0.8773 -> 0.885189**.

| Soumission | val final | public Zindi | note |
|---|---|---|---|
| crnn_stackmix_lm_v6 | 0.1188 | 0.8773 | point de départ |
| crnn_lm_v7_badid_fixed | 0.1175 | **0.8744** | régression — voir "piège du split" |
| crnn_tta_v8 | 0.1116 | **0.880955** | TTA validé par bootstrap |
| crnn_ensemble3_v9 | 0.1049 | **0.885189** | vote 3 CRNN, aucun hyperparamètre |
| vote4_qwen5_v11 | 0.1008 | (préparée) | + Qwen round 5, poids 2.5 |

## Le piège méthodologique qui a coûté une soumission

`crnn_lm_v7` semblait meilleur en validation (0.1175 vs 0.1188) et a pourtant **régressé** en
public (0.8744 vs 0.8773). Cause : exclure 2 bad labels décale le tableau d'indices sur lequel
opère `GroupShuffleSplit`, ce qui **change tout le partitionnement**. Les deux chiffres portaient
donc sur des ensembles différents (475 vs 512 échantillons) tout en paraissant comparables.

Correctif : `data/frozen_val_ids.csv` + `split_train_val()` qui l'utilise si présent. Le split ne
peut plus dériver silencieusement. Depuis, la relation est stable et prédictive :
`public ~= 1 - val_final - 0.0065` (écarts observés 0.0039 à 0.0081).

Règle adoptée : **toute amélioration doit passer un bootstrap et, si un hyperparamètre est
choisi sur les données, une validation hold-out.**

## Ce qui a marché (avec preuve)

- **TTA + vote positionnel** (`src/tta.py`) : 0.1175 -> 0.1116. Bootstrap IC95% [+0.0009,
  +0.0090], P(pas de gain)=0.006. Recette calibrée empiriquement : les décalages type "pad" du
  papier arXiv 2509.09722 sont ici DESTRUCTEURS (0.109-0.119 contre 0.0797) car notre pipeline
  normalise la hauteur — le papier opérait à résolution native. Les rééchantillonnages légers
  sont neutres voire meilleurs (resize 0.85 -> 0.0777).
- **Vote entre 3 CRNN distincts** : 0.1137 (meilleur seul) -> 0.1049. Bootstrap IC95%
  [+0.0041, +0.0136], P=0.0000. **Aucun hyperparamètre**, donc aucun sur-ajustement possible.
  Le TTA n'ajoute plus rien par-dessus (0.1050 vs 0.1049) : la diversité ENTRE modèles rend
  redondante la diversité PAR augmentation.
- **Correctifs Qwen (round 5)** : 0.1186 -> 0.1128. Le "plateau" des rounds 3-4 était un
  artefact du LR : l'optimiseur étant recréé à chaque run chaîné, le LR remontait à 1e-4 et la
  loss REMONTAIT dans le round (0.153 -> 0.188). Avec `EFFECTIVE_LR = 1e-4 * 0.7^PREV_EPOCHS`
  (3.4e-5) + warmup 50 steps, elle redescend (0.0911 -> 0.0844). S'y ajoutent beam search
  (num_beams=4), quick_val n=150 au lieu de 60, et le correctif du fallback de scoring.
- **Vote 4 (3 CRNN + Qwen round 5, poids 2.5)** : 0.1049 -> 0.1008. Hold-out +2.6%.
  N'a été possible qu'après le round 5 : avec le Qwen du round 4 (0.1237, plus faible que les
  CRNN), l'ajouter dégradait systématiquement.

## Ce qui a échoué (et pourquoi — ne pas refaire)

- **Post-correction lexicale** : 19% seulement des corrections sont justes. Cause : 65% des mots
  erronés sont des mots VALIDES mal placés ("bond" pour "bound"), pas du charabia. Et 62% du
  vocabulaire est hapax — un dictionnaire ne couvre pas le test.
- **Fusion pondérée CRNN/Qwen (arbitrage)** : +2.4% apparents, mais +0.4% en hold-out et
  bootstrap P=0.242. Le gain venait du choix de `w` sur les données de mesure.
- **Vote à 4 à poids entier** : dégrade (0.1095 vs 0.1049). Avec un nombre PAIR de votants les
  égalités 2-2 sont tranchées arbitrairement. Il faut un poids non entier (1.5-3.0) ou un
  nombre impair de votants.
- **MBR (Minimum Bayes Risk) sur N-best** : 0.1084 contre 0.1049 pour le vote. Le raisonnement
  théorique était inversé : la capacité du vote positionnel à RECOMBINER est un avantage, pas un
  défaut. Le MBR doit choisir une hypothèse entière et hérite de ses défauts, alors que nos
  erreurs sont dispersées (31% des mots erronés n'ont qu'un caractère faux).
- **h=128** : 0.1265 contre 0.1188 pour h=96. Augmenter uniformément la résolution ne corrige
  pas l'incohérence d'échelle RELATIVE entre images (voir x-height ci-dessous).

## Le diagnostic central : le décodage est plafonné

Oracle sur les 24-best du beam : **0.0865** contre 0.1195 en top-1 (-27.6% de potentiel).
La référence exacte est présente dans le faisceau 34.9% du temps mais sélectionnée 18.5% —
donc pour 16.4% des lignes la bonne réponse est là et jetée.

MAIS : `public ~= 1 - 0.0865 - 0.0065 = 0.907`, soit **sous la cible de 0.93 même avec un
décodeur PARFAIT**. Dans 65% des cas la bonne réponse n'est dans AUCUNE hypothèse — elle n'a
jamais été perçue. Cinq approches de décodage testées, deux gains : **le verrou est en amont.**

Anomalie associée : notre CER (5.3%) bat le SOTA publié sur l'anglais historique (7.07% [NON SOURCE : chiffre introuvable, cf. REFERENCES.md section « non sourcees » ; le plus proche publie, [R21], donne 7.3% pour le meilleur LLM et 8.0% pour Transkribus sur un autre corpus, donc non comparable]), mais
notre WER (18.5%) donne un ratio WER/CER de 3.5 contre ~1.75 — nos erreurs sont maximalement
DISPERSÉES. C'est ce qui rend le vote positionnel efficace, et ce qui rend le MBR inadapté.

## Piste perception en cours : normalisation x-height

Mesuré sur 500 images : en normalisant sur la hauteur de l'IMAGE, la part occupée par le texte
va de 0.27 à 0.93. Après resize à 96px, la hauteur effective du corps de texte varie de 40px à
78px (1.95x, sigma 24.2%). Cette variabilité ne porte aucune information — elle ne reflète que
la marge de découpage — mais le réseau doit dépenser de la capacité à l'absorber. Cela explique
aussi l'échec de h=128.

Correctif (`src/xheight.py`) : recadrage sur la bande d'encre avant le resize -> 1.65x
(sigma 19.6%), largeur conservée à 94%. **Une première version (marge 1.0 x-height) réduisait la
variabilité à 1.16x mais rétrécissait le texte de moitié : les chiffres étaient bons, l'image
dégradée. Seule l'inspection visuelle l'a montré** — leçon à retenir.

## Contraintes de ressources

- Quota GPU **hebdomadaire de 30h par compte** (message explicite de l'API), pas quotidien.
  Deux comptes d'équipe -> ~60h/semaine.
- Kaggle autorise 2 sessions GPU concurrentes par compte.
- L'inférence test (1374 lignes) coûte ~96 min avec beam search : désactivée pendant les rounds
  de chaînage (`RUN_TEST_INFERENCE`), réactivée via un kernel d'inférence dédié pour produire
  une soumission.
- Le leaderboard public ne couvre que 20-30% du test (~275-412 lignes) : bruit d'environ +/-0.005,
  donc un écart de 0.003 n'y est pas interprétable.

## Session du 12 septembre (suite) : diagnostic WER et limites du vote

- **Qwen round 6** (chaînage supplémentaire, LR corrigé) : plateau REEL cette fois (val 0.1128
  inchangé, loss d'entraînement 0.0395 tres basse -> surapprentissage caractérisé). A distinguer
  du faux plateau du round 4 (qui était un probleme de LR, corrigé au round 5 : 0.1186 -> 0.1128).
  Le correctif du fallback de scoring (`CKPT_DIR` en repli) a évité de mesurer a tort le modele
  dégradé de fin de round.
- **Normalisation x-height (CRNN)** : ECHEC. 0.1226 contre 0.1175 pour v13 (-4.3%). L'hypothese
  de variabilite d'echelle etait mesuree correctement (1.95x -> 1.65x apres correction), mais le
  CNN absorbait deja cette variabilite sans difficulte ; le recadrage introduit sa propre
  imprecision sur les images abimees. Le CRNN x-height reste utile comme 4e VOTANT malgre sa
  faiblesse individuelle... mais voir point suivant.
- **Vote a 5 (4 CRNN + Qwen)** : mesure naive 0.0995 (mieux que vote4 0.1008), mais **NON
  confirme en hold-out** (0.1010 sur la moitie B, contre 0.1008 pour le vote a 4 -- ecart dans
  le bruit). Contrairement a h128 (qui apporte une vraie diversite complementaire au vote a 3),
  le CRNN x-height n'ajoute rien une fois les 3 CRNN + Qwen deja presents. **Le vote a 4
  (3 CRNN + Qwen, poids 2.5) reste la meilleure configuration confirmee.**

## Diagnostic WER : pourquoi il est disproportionne par rapport au CER

Anomalie de depart : CER 5.3% (meilleur que le SOTA publie sur l'anglais historique, 7.07% [NON SOURCE, cf. REFERENCES.md]) mais
WER 18.5%, ratio WER/CER = 3.5 contre ~1.75 typique. Analyse au niveau mot (alignement
Needleman-Wunsch, 512 lignes val) :

- 53% de TOUTES les erreurs de mots sont a distance d'edition 1, uniformement reparti par
  longueur de mot (45-75% a chaque longueur). Corriger tous ces "presque-bons" ferait passer le
  WER de 17.2% a 8.1% (-53% relatif) -- borne theorique, pas un resultat obtenu.
- Decomposition des erreurs a distance 1 (490 mots) :
    - 24.9% erreur de CASSE PURE (meme lettre, majuscule/minuscule : S<->s, A<->a, T<->t...)
    - 14.1% ponctuation/markup pure
    - 61.0% vraie confusion de lettre
  Corriger casse+ponctuation seules : WER -3.26 points absolus (~18% relatif), soit ~9% sur la
  metrique finale -- comparable en ampleur au vote a 3 (+7.8%).
- **Tente et ECHOUE** : heuristique "casse la plus frequente dans train" (33.6% de succes),
  heuristique "position en debut de ligne" (41.8%) -- la casse depend du contexte grammatical
  (conventions de documents legaux du 17e), pas d'une regle simple.
- **Tente et ECHOUE, avec la MEME cause que l'echec de fusion pondere CRNN/Qwen** : re-scorer les
  deux variantes de casse avec notre LM caractere (order 6). Le LM prefere la MAUVAISE casse
  57.4% du temps (pire que le hasard) -- circularite, ce LM sert deja au decodage (alpha=0.8),
  donc il ne fait que confirmer ce qu'il a deja produit.

**Piste non testee, a developper** : un signal INDEPENDANT du decodage actuel serait necessaire
-- soit un modele de casse dedie entraine separement sur le texte (pas re-scorer avec le meme
LM), soit un signal visuel (hauteur relative du trait, les majuscules de l'ecriture secretaire
etant souvent juste des variantes plus grandes/ornees de la meme lettre).

## Session du 12 septembre (suite) : casse — 4e échec, et préparation StackMix/Qwen

**Correction de casse : 4e tentative, 4e échec.** Après heuristique fréquence (33.6%), heuristique
position (41.8%), et re-scoring LM circulaire (57.4% se trompe), tentative d'une heuristique
COMBINÉE (table par position + repli sur table générale). Résultat : **-14.1% relatif**, pire
que rien. Diagnostic sur des exemples concrets : la casse dans ces documents légaux suit des
conventions formulaires contextuelles ("by the Grace of God" garde Grace capitalisé même si
'grace' est plus fréquent en minuscule globalement ; "In Witnes whereof" capitalise Witnes de
façon spécifique à la formule) -- une table de fréquence, même par position, ne capture pas ça.
**Verdict : la correction de casse par un signal texte-seul (fréquence/position/LM) ne marche
pas sur ce corpus.** Nécessiterait soit un modèle de casse séquentiel entraîné (au-delà d'une
heuristique), soit un signal visuel independant (hauteur relative du trait) -- non tenté.

Mesure de référence conservée (celle-ci reste valide, obtenue avec la métrique officielle) :
oracle casse-parfaite sur l'ensemble complet des prédictions v13 = **-11.3% relatif sur la
métrique finale** (0.1188 -> 0.1054). Le potentiel est réel ; aucune méthode testée ne l'atteint.

**StackMix pour Qwen : blocage technique découvert avant tout engagement GPU.** Les 3000 images
StackMix existantes font TOUTES exactement 96px de haut (extraites du pipeline CRNN resize).
Les réutiliser pour Qwen contredirait son principe de conception (voir les images en résolution
NATIVE pour exploiter l'encodeur vision a résolution dynamique) -- mélanger du synthétique flou
basse-résolution avec du réel net haute-résolution serait probablement contre-productif.
Reconstruire un banc StackMix haute-résolution est un vrai chantier (recalcul des coordonnées de
crop depuis les positions d'alignement, vérification visuelle obligatoire) -- pas engagé sans
supervision.

**Alternative préparée à la place : augmentation d'image classique sur les données réelles de
Qwen.** Reprise à l'identique de la recette déjà validée pour le CRNN (rotation+cisaillement
légers, contraste occasionnel, flou léger occasionnel) plutôt qu'une nouvelle recette non testée.
Appliquée uniquement côté entraînement (`load_rgb(image_id, train=True)` dans `encode_example`),
jamais côté validation/test (`generate_text` garde `train=False` par défaut -- vérifié
explicitement pour éviter toute fuite). Vérification visuelle faite en pleine résolution (pas de
dégradation, texte pleinement lisible). Notebook prêt (`scripts/build_qwen_lora_notebook.py`,
flag `USE_AUGMENTATION`), NON poussé -- en attente de lancement supervisé.

**Incident** : un push test du quota GPU a accidentellement relancé un round Qwen (config
inchangée, deja identifiee comme surapprenant) sur arthurawi. Annulé via l'UI web (l'API de
cancel existe au niveau SDK -- `cancel_kernel_session` -- mais renvoie 403 Forbidden via un
token API public, réservée à l'authentification web interne). État a l'arret : `CANCEL_ACKNOWLEDGED`.

Quota GPU : le champ API `totalTimeAllowed` affiche a tort 6h (contredit par un push reussi
au-dela de ce chiffre) -- la vraie limite est celle du message d'erreur observe : 30h/semaine
par compte, refresh le 19 septembre. Ne pas se fier au champ API pour estimer le quota restant.

**Augmentation qualite-consciente pour Qwen -- lancee.** Contrainte utilisateur : ne pas deformer
les scans deja difficiles a dechiffrer. Score de clarte mesure sur les 4098 images d'entrainement
(contraste = ecart-type des niveaux de gris, nettete = variance du Laplacien), calibre et VERIFIE
VISUELLEMENT (les images a score bas sont effectivement pales/tachees/floues, celles a score haut
sont nettes) avant integration. Seuil combo=1.2 protege ~28% des images (les plus degradees) de
toute augmentation ; les ~72% restantes recoivent la meme recette deja validee pour le CRNN
(rotation+cisaillement legers, contraste occasionnel, flou leger occasionnel). Verifie sur les
memes exemples que l'inspection visuelle avait deja tranches : les "bonnes" sont bien augmentees,
les "mauvaises" bien protegees. Reprend le checkpoint round 5 (val 0.1128, avant le surapprentissage
du round 6, jamais reuploade).

## Correction de casse : 5e tentative, 5e echec -- piste FORMELLEMENT CLOSE

Classifieur logistique entraine (pas une heuristique) : 7 features (position, ponctuation
precedente, frequence Title-case du mot sur train, frequence globale, longueur), 92.2% de
precision en validation croisee SUR LE TEXTE VRAI. Coefficient revelateur : "premier mot de
ligne" a un poids NEGATIF (-3.59) -- beaucoup de lignes sont des fragments de document, pas des
debuts de phrase, donc l'heuristique de position precedente (41.8%) avait le signe FAUX.

Applique aux vraies predictions (v13) : **-29.3%**, pire que toutes les tentatives precedentes.
Diagnostic chiffre : sur 578 mots modifies, 57.8% etaient DEJA corrects et ont ete CASSES par la
correction, seuls 5.2% de vraies erreurs ont ete reparees. Cause : le modele a deja raison sur
>90% des casses ; un correcteur independant avec ~8% d'erreur propre, applique EN AVEUGLE sur
tous les mots (pas seulement les suspects), degrade plus qu'il ne repare, meme si ce correcteur
est individuellement meilleur que le hasard.

**Conclusion definitive, 5 tentatives (heuristique frequence 33.6%, heuristique position 41.8%,
LM circulaire 57.4% se trompe, heuristique combinee -14.1%, classifieur entraine -29.3%)** :
remplacer en bloc la casse du modele par un signal texte-seul est structurellement perdant ici,
quelle que soit la sophistication du signal. Une methode qui marcherait devrait etre chirurgicale
(ne toucher QUE les mots ou le modele visuel est reellement incertain) et non un remplacement
uniforme -- non tente, demanderait un signal de confiance par mot qu'on n'a pas actuellement.
Piste fermee sauf nouvelle idee genuinement differente.

## Scan structurel du test set (crops multi-lignes / plans cadastraux)

Meme diagnostic que sur train applique au test (1374 lignes) : 1 ligne est en realite une
annotation de PLAN CADASTRAL (texte suivant une ligne de bornage diagonale, pas une ligne
horizontale standard -- gSRiLOj8cDjjmcYn), 1 autre est un crop multi-lignes classique
(Ry5cShMNVLhX06VB). Taux ~0.15%, coherent avec le train. **Impact marginal confirme, pas un
levier** -- pas d'investissement justifie pour 2 lignes sur 1374.

## Round 7 Qwen (augmentation qualite-consciente) : NO-OP, run perdu

Le run a rendu `COMPLETE` et un `qwen_val_preds.csv` **byte-identique** a celui du round 6
(md5 `efb225d2...`), donc un score val inchange (0.1128). Ce n'etait pas un resultat scientifique
mais une **panne silencieuse**.

Cause racine : `import cv2` etait **local a `load_rgb()`**, alors que `is_clear_enough()` et
`augment()` sont des fonctions de module qui referencent `cv2` globalement. Tant que
`USE_AUGMENTATION` etait faux, seul `load_rgb` touchait cv2 et son import local suffisait ;
brancher `is_clear_enough(img)` a fait lever `NameError` sur chaque image.

Chaine de defaillances qui a rendu la panne invisible pendant une heure :
1. `encode_example` leve -> le `except ... continue` avale l'erreur, 3621/3621 images skippees.
2. Le warmup n'atteint jamais `done >= WARMUP_STEPS`, donc jamais `break` : il parcourt les 3621
   images. `sec_per_step = temps_total / max(done,1) = temps_total` -> projection absurde
   **40.62h/epoch**, qui a ecrase EPOCHS a 1 (symptome visible, pas interprete a temps).
3. L'epoch se deroule avec **`avg_loss 0.0000`** : zero pas d'optimisation.
4. `quick_val_CER 0.0526` = exactement `best_cer` d'entree (poids inchanges), donc pas mieux que
   le best -> `qwen_lora_best` non ecrit -> le fallback de scoring retombe sur `CKPT_DIR`, soit
   les poids d'ENTREE. D'ou des predictions identiques. Le fallback a fonctionne comme prevu,
   mais il a masque la panne au lieu de la reveler.

Correctifs appliques (`scripts/build_qwen_lora_notebook.py`) :
- `import cv2` remonte au niveau module, import local redondant supprime.
- **Garde-fou warmup** : si les 20 premiers encodages echouent tous, `RuntimeError` immediat
  plutot que de bruler un run GPU.
- **Garde-fou epoch** : si moins de 50% des echantillons ont ete encodes, `RuntimeError` et
  aucun checkpoint ecrit -- `total_epochs_trained` ne doit pas gonfler sans apprentissage.
- Le code d'augmentation est desormais **execute localement sur les 4098 vraies images** avant
  tout lancement (`scratchpad/test_aug.py`), avec planche de controle visuel augmentee/protegee.

Lecon generale : `avg_loss 0.0000` et une projection de duree aberrante sont des signaux d'arret,
pas du bruit. Un `except: continue` sur le chemin de donnees doit toujours etre borne par un
compteur d'echecs qui fait echouer le run.

## Vote elargi (v8/v9/v10) : piste fermee, gain non significatif

v8/v9/v10 sont des CRNN entraines mais jamais inclus dans un vote. Recherche systematique sur
354 combinaisons (3/5/7 votants parmi 7 CRNN + Qwen, poids Qwen 1.0-3.5), poids choisi sur une
moitie du hold-out, mesure sur l'autre (protocole deja utilise pour eviter le piege de
comparaisons multiples) :

    vote4 production (3 CRNN + Qwen w=2.5)         : 0.1008
    meilleure combinaison (stackmix+v13+xheight+v8+v9, qwen w=2.5) : 0.1005  (+0.3% apparent)

Bootstrap (n=2000, statistiques par ID mises en cache -- la premiere version recalculait les
distances d'edition depuis les chaines completes a CHAQUE tirage, des heures pour rien) :

    gain observe : +0.0003
    IC95% : [-0.0049, +0.0057]
    P(pas de gain ou pire) : 0.472  (piece de monnaie)
    >>> NON significatif

Meme diagnostic que le vote pondere par confiance : chercher le meilleur parmi des dizaines de
combinaisons sur un hold-out de taille modeste (146 ids) produit systematiquement un "meilleur"
apparent de l'ordre de +0.3%, qui ne survit jamais au bootstrap. **vote4_qwen5_v11.csv
(public 0.898340) reste la reference ; v8/v9/v10 n'apportent rien, piste fermee.**

## TTA Qwen par echantillonnage a temperature : mesure de cout OK, qualite NEGATIVE

Verification empirique (pas seulement par analogie) : `num_return_sequences=K` PARTAGE bien
l'encodage vision (micro-benchmark 8 images : 1 appel groupe = 0.40x le cout de 4 appels
separes). Mais mesure fiable sur 150 lignes reelles de validation (le micro-benchmark, sur les
8 premieres lignes de Train.csv -- non representatives -- avait suggere a tort un gain plus
grand) : **beam 4.12s/ligne, sampling k=4 4.07s/ligne -- cout quasi identique**, pas de surcout
notable pour generer 4 hypotheses supplementaires.

Cote qualite, resultat NEGATIF net (pas besoin de bootstrap, effet large et coherent a deux
niveaux de mesure) :

    beam seul                              : CER 0.0526  WER 0.1707  final 0.1117
    self-consensus (beam + 4 ech., T=0.7)  : CER 0.0571  WER 0.1875  final 0.1223  (+9.5% pire)
    oracle (meilleure hyp/ligne, CER seul) : 0.0449  (vs 0.0526 pour le beam seul)

Integre dans le vote complet (3 CRNN + Qwen), sur 89 ids communs : beam seul 0.1012 (coherent
avec la reference production 0.1008) vs self-consensus 0.1126 (+11.3% pire).

Diagnostic : 58.5% des echantillons sont IDENTIQUES au beam (T=0.7 ne perturbe quasi rien sur
les lignes faciles), et sur les lignes difficiles ou le sampling *diverge* reellement, il
hallucine plutot qu'il ne diversifie utilement (ex. mesure sur `9QqpCXY8tJQW63PU` : "Gods
Comission" / "Gods lascissio" / "Gods Permission" -- aucune credible, bruit pas diversite).
L'oracle montre un potentiel reel (0.0449 vs 0.0526, ~15% de marge) mais **le vote a poids
egaux ne peut pas l'extraire** -- meme diagnostic que le vote a 5 avec x-height et que la
restauration de casse : une correction non-selective appliquee a un modele deja globalement bon
degrade plus qu'elle ne repare.

**Piste fermee en l'etat.** Une variante qui marcherait devrait ponderer tres fortement le beam
(ex. 3-4x le poids d'un echantillon) plutot que des poids egaux, ou n'utiliser le sampling QUE
sur les lignes ou une confiance basse est detectee (signal de confiance par mot/ligne qu'on n'a
pas actuellement -- meme limite deja identifiee pour la restauration de casse chirurgicale).
Pas re-teste : le gain plafond mesure (~15% CER oracle) ne justifie pas un nouveau cycle GPU
sans ce signal de confiance.

## Round 7 Qwen CORRIGE (augmentation qualite-consciente) : le bug cv2 est bien resolu, resultat NEGATIF

Le correctif cv2 (import remonte au niveau module) a fonctionne : 3621/3621 echantillons
encodes cette fois, aucun skip, perte reellement calculee (0.1569 -> ~0.13, plateau autour de
0.13-0.135, PAS l'effondrement vers 0.0395 observe au round 6 -- signe que l'augmentation
regularise bien comme prevu). Cout : 1 epoch, 11365s (~3h09) sur les 3621 images, augmentation
appliquee sur 71.7% d'entre elles (score de nettete >= seuil), 28.3% protegees intactes.

Mais la validation rapide (150 echantillons) donne **quick_val_CER 0.0606, PIRE que le best
actuel 0.0526**. Le fallback de scoring a fonctionne comme prevu (pas un bug cette fois) : comme
`qwen_lora_best` n'a pas ete ecrit (l'epoch n'ameliore pas le best), le scoring est retombe sur
`CKPT_DIR` = les poids d'ENTREE (round 6, inchanges) -- d'ou un `qwen_val_preds.csv` a nouveau
byte-identique (meme md5 `efb225d2...`), mais cette fois PARCE QUE le resultat est reellement
moins bon, pas parce que l'entrainement a echoue.

Interpretation : resultat honnete mais AMBIGU sur une seule epoch -- la perte moins basse
qu'au round 6 suggere moins de surapprentissage (l'effet recherche), mais la validation ne
s'ameliore pas pour autant apres seulement 1 epoch a LR reduit (2.4e-5). Impossible de trancher
avec un seul point : soit la recette d'augmentation est structurellement inadaptee a ce corpus
(deformations qui genent plus qu'elles n'aident sur de l'ecriture secretaire du 17e s.), soit
1 epoch ne suffit pas pour que le modele s'adapte a la distribution augmentee.

**Checkpoint de production NON mis a jour** (poids round 6 inchanges restent la reference) --
decision correcte etant donne que ce round est pire, pas meilleur.

Cout d'opportunite a noter : ~3h09 de quota GPU consommees pour un resultat negatif sur UNE
epoch. Continuer sur cette piste demanderait un nouveau round de cout comparable sans certitude
que le signal s'inverse. Etant donne le calendrier (cloture 2026-10-04) et les autres pistes
encore non tentees (StackMix native, second VLM, GRPO), **decision a prendre avec l'utilisateur**
plutot qu'un nouveau cycle automatique : arreter cette piste d'augmentation, ou lui donner un
round supplementaire avant de conclure.

## Decision utilisateur : augmentation Qwen fermee definitivement

Suite au resultat negatif du round 7 corrige (quick_val_CER 0.0606 vs best 0.0526), decision
prise de ne PAS investir un round supplementaire (~3h GPU, resultat incertain). Piste CLOSE.
Checkpoint de production inchange (round 6, 4 epochs, best_cer 0.0526).

## GRPO concu et valide localement (pas encore lance sur GPU)

Levier theorique le plus fort identifie cette session pour le probleme de WER : la cross-entropy
du SFT penalise une lettre confondue et un mot entier casse de la MEME facon token par token, la
metrique reelle (et donc GRPO) non. Verifie concretement (tests/test_grpo.py) : "helo"/"hello"
ne coute que 1/11 en CER mais casse 1 mot sur 2 en WER -- recompense -0.295, pas -0.05 comme une
intuition CER-seule le suggererait.

**Simplification cle vs RLHF classique** : la verite-terrain existe pour l'entrainement, donc la
recompense est CALCULEE directement (-(0.5*CER+0.5*WER)), pas apprise via un modele de recompense
bruite.

**Architecture** (`src/grpo.py`, `scripts/build_qwen_grpo_notebook.py`) :
- Avantage groupe-relatif (coeur de GRPO), pas de fonction de valeur -- economie memoire cruciale
  sur P100 16 Go.
- Groupe de G=4 completions par exemple via `num_return_sequences=4` -- MEME mecanisme deja
  MESURE cette session (notebooks/qwen_tta_temp) : encodage vision partage, cout ~4s/exemple.
- Terme KL via DEUX adaptateurs LoRA nommes sur le MEME modele de base ("reference" gele au
  round-6, "policy" entrainable) plutot qu'une copie complete du modele -- verifie EMPIRIQUEMENT
  avec un modele-jouet local que peft bascule bien le comportement via `set_adapter()` sans
  dupliquer les poids de base, et que le gradient n'atteint jamais l'adaptateur gele.
- Pas de ratio d'importance/clipping PPO dans cette premiere version (un seul pas de gradient
  par lot frais, ratio=1 par construction).

**28 tests unitaires locaux (CPU, `tests/test_grpo.py`), tous OK** : recompense, avantage
groupe-relatif (cas degeneres G=1 et recompenses identiques geres), masquage des sequences
generees (y compris le cas piege pad_token_id==eos_token_id), gradient de bout en bout, KL
toujours >= 0, protection contre un oubli de .detach() sur la reference.

**4 bugs reels trouves et corriges AVANT tout lancement GPU**, par relecture + verification
empirique plutot que par confiance dans le code ecrit du premier coup :
1. `gradient_checkpointing_enable()` incompatible avec le changement d'adaptateur en cours de
   pas -- le recalcul de checkpointing aurait relu l'adaptateur "reference" pendant le backward
   du forward "policy", corrompant SILENCIEUSEMENT le gradient sans qu'aucun test CPU ne puisse
   le detecter. Desactive, cout accepte (plus de VRAM, pas de recalcul).
2. `attention_mask` calcule via `gen_ids != PAD_ID` aurait exclu a tort le vrai token EOS de
   l'attention quand pad_token_id==eos_token_id. Corrige : derive de `labels` (deja teste).
3. Le marqueur de reprise chainee (`grpo_policy_meta.json`) etait ecrit un niveau au-dessus
   d'`adapter_config.json` (verifie empiriquement : `save_pretrained(..., selected_adapters=...)`
   ecrit dans un sous-dossier nomme par l'adaptateur) -- la reprise aurait cherche au mauvais
   endroit et echoue. Corrige.
4. Ambiguite de resolution : une fois une "policy" chainee attachee, DEUX adapter_config.json
   coexistent parmi les datasets -- `find_dir_with` seul aurait pu resoudre l'un ou l'autre selon
   l'ordre de parcours d'os.walk. Corrige via un helper exigeant un marqueur distinctif
   (training_meta.json pour la reference, grpo_policy_meta.json pour la policy).
5. `rewards`/`advantages` crees sans `.to(DEVICE)`, alors que policy_logp est sur CUDA --
   RuntimeError de device mismatch des le premier appel reel (invisible dans les tests CPU purs,
   qui ne melangent jamais deux devices). Corrige.

**Ce qui reste GENUINEMENT non verifiable sans GPU** (le notebook inclut un smoke-test sur 3
exemples avant la boucle complete, precisement pour cette raison) : la forme exacte de
pixel_values/image_grid_thw sous repetition manuelle pour le forward de reevaluation
teacher-force (par opposition a l'expansion interne de generate(), deja prouvee correcte par le
beam=4 de production).

**Cout estime** : ~4-6s/exemple (generation dominante), donc ~2000 exemples/round sous le
plafond de 3h deja etabli -- environ une demi-epoch par round chaine, plusieurs rounds
necessaires. **Pas encore lance** -- decision de lancement (cout GPU reel, premiere execution
de ce code) a prendre explicitement, pas automatique.

## GRPO : verification systematique supplementaire (suite a une question directe)

Une relecture "j'ai tout verifie" affirmee sans methode systematique etait prematuree. Passe
supplementaire avec verification automatisee plutot que relecture seule :
- kernel-metadata.json etait ABSENT (aurait bloque tout `kaggle kernels push`) -- cree, titre/id
  alignes exactement pour eviter le conflit 409 deja rencontre cette session.
- Assertion mask==mask_ref manquante dans l'assemblage inline de la perte (presente dans
  src/grpo.py::grpo_loss(), teste) -- ajoutee pour ne pas s'ecarter du code teste.
- Equivalence fonctionnelle CONFIRMEE (pas supposee) : fonctions extraites du notebook executees
  contre la meme suite de tests que src/grpo.py -- identiques.
- Verification statique automatisee (AST) : aucun nom utilise avant sa definition/import a
  travers les 12 cellules, dans l'ordre d'execution reel du notebook.
- Les deux datasets Kaggle references (barbados-htr-data, checkpoint-mirror) confirmes `ready`.

## GRPO v1 : premier lancement reel, OOM immediat -- corrige

v1 a plante en ~10s (t=253.6s a t=263.1s), sur le TOUT PREMIER exemple du smoke-test, avant
qu'aucune ligne de succes ne s'affiche : `OutOfMemoryError: Tried to allocate 42.00 MiB. GPU 0
has ... 47.12 MiB free` (15.84/15.89 Go deja utilises). Confirme empiriquement le risque memoire
que j'avais accepte en desactivant le gradient-checkpointing par prudence (crainte de
corruption silencieuse du gradient si l'adaptateur actif changeait entre le forward et le
recalcul du backward) : sans checkpointing, un forward batch=G=4 en pleine resolution ne tient
pas dans 16 Go.

**Correction genuine (pas un reglage a l'aveugle des hyperparametres)** : reordonne `grpo_step`
pour evaluer "reference" EN PREMIER et "policy" EN DERNIER, sans plus aucune bascule
d'adaptateur ensuite -- au moment ou `loss.backward()` declenche le recalcul de checkpointing,
l'adaptateur actif est encore "policy", exactement comme lors du forward original. Le risque de
corruption qui avait motive la desactivation est ainsi ecarte PAR CONSTRUCTION plutot qu'evite.
`gradient_checkpointing_enable()` reactive. GROUP_SIZE/MAX_PIXELS laisses inchanges : reduire ces
hyperparametres sans preuve aurait ete une supposition, pas une correction -- le smoke-test
(cout ~10s pour echouer si le probleme persiste, deja demontre) tranche empiriquement.

## GRPO v2 : smoke-test reussi, boucle principale OOM sur les images grande resolution

Le smoke-test (3 exemples) a reussi : reward_mean pres de 0 pour des transcriptions
quasi-parfaites, KL faible et positif (0.012-0.025), grad_norm non-nul (3e4 a 4.7e4). Temps par
exemple : 13.4s / 8.0s / 5.5s (plus lent que les 4s isoles du micro-benchmark TTA, car ce chiffre
inclut desormais le recalcul de gradient-checkpointing ET le forward reference supplementaire).

La boucle principale a ensuite enchaine 5 OOM consecutifs sur des exemples tires au hasard.
Diagnostic par les donnees (pas suppose) : les 5 images en echec font 1.3-1.9 Mpx natifs
(343x4260 a 422x4423), contre 43-149 Kpx pour les 3 exemples du smoke-test initial -- alors que
la longueur du texte cible est comparable entre les deux groupes (ecarte l'hypothese "generation
plus longue"). Meme apres le plafond MAX_PIXELS=1024*768 existant, le batch G=4 + gradient +
recalcul de checkpointing consomme plus que prevu sur ces images -- un regime plus lourd que le
batch=1 du SFT ou l'inference pure (sans grad) du TTA-temperature, tous deux valides a cette
meme valeur mais dans un contexte moins gourmand.

Corrections (v3) :
- MAX_PIXELS reduit de moitie (1024*768 -> 768*512) : la memoire d'attention (backend MATH sur
  Pascal, pas de Flash-Attention) croit au carre de la longueur de sequence, donc diviser le
  budget de pixels par 2 divise la memoire d'attention dominante par ~4.
- Smoke-test renforce : teste desormais EXPLICITEMENT les 3 images les plus lourdes du corpus
  (proxy : taille fichier sur disque) en plus des 3 premieres lignes du CSV -- le smoke-test v2
  n'avait teste que des images legeres et n'avait donc rien pu detecter.
- Diagnostic OOM enrichi : le handler affiche desormais la taille native de l'image ET le
  message CUDA complet, pas seulement l'ID (le v2 a du etre diagnostique a-posteriori en dehors
  du kernel, en recuperant les tailles d'image manuellement).

v3 lancee. v2 stoppee (nouveau push) plutot que d'attendre son propre arret par le garde-fou a
10 echecs consecutifs -- rien a apprendre de plus d'echecs deja diagnostiques.

## Bascule P100 -> T4 pour GRPO

Question directe de l'utilisateur ("est-ce que Pascal est le meilleur GPU ?") pendant le
diagnostic OOM. Reponse verifiee (pas devinee) via le SDK kaggle installe (`machine_shape`
accepte "NvidiaTeslaT4" ou "NvidiaTeslaP100", cf. kagglesdk/kernels/types/kernels_api_service.py) :
Pascal (P100, 2016) est le PLUS FAIBLE des choix disponibles pour ce travail -- pas de
Flash-Attention ni de backend d'attention memoire-efficace (coince sur le backend MATH, cout
quadratique en longueur de sequence), source directe de l'OOM diagnostique plus haut. T4
(Turing, 2018) a la meme VRAM (16 Go) mais une architecture recente supportant les backends
SDPA memoire-efficaces -- gain attendu sans changement de code (SDPA choisit son backend
automatiquement selon le materiel detecte). TPU v5e-8 ecarte : architecture XLA totalement
differente, tout notre pipeline est specifiquement CUDA (le contournement Pascal, peft
multi-adaptateurs, les boucles de generation) -- migrer serait une reecriture quasi complete,
a haut risque, pour un gain incertain (Qwen2.5-VL pas nativement optimise TPU), incompatible
avec les ~3 semaines restantes.

**Changement applique** : `"machine_shape": "NvidiaTeslaT4"` ajoute a kernel-metadata.json (champ
officiel de l'API, verifie dans le SDK plutot que suppose). AUCUN changement de code Python --
le contournement torch==2.4.1+cu118 (specifique a Pascal) est laisse INCHANGE pour ce test :
inutile sur T4 mais pas nuisible (cu118 supporte sm_75 normalement), et le retirer aurait
confondu deux changements a la fois (nouveau GPU + nouvelle pile logicielle) alors qu'un seul
suffit a repondre a la question posee. Simplification a reconsiderer separement une fois T4
confirme stable.

v4 lancee sur T4 (v3, sur P100, arretee manuellement par l'utilisateur via l'UI web -- l'API
publique ne permet pas d'annuler un kernel, deja etabli cette session).

## GRPO : plafond releve a 5.5h + sauvegarde periodique

Question directe de l'utilisateur ("peut-on lancer GRPO 5-6h ?"). Verifie plutot que suppose :
le plafond de 3h n'etait PAS une limite Kaggle mais un garde-fou de prudence herite du SFT.
Quota reel verifie (`kaggle quota`) : 25.73h/30h restantes cette semaine -- large marge. Le CLI
kaggle accepte des sessions bien plus longues (borne seulement par le maximum global de la
plateforme, non atteint a 5.5h).

**Contrepartie ajoutee avant de lancer** : la sauvegarde ne se faisait qu'en toute fin de
boucle -- acceptable sur 3h, un pari trop couteux a perdre sur 5.5h (une exception non
capturee en fin de run aurait fait perdre tout le progres). Factorise `save_policy_checkpoint()`
et appelee toutes les 30 min (`CHECKPOINT_EVERY_SEC`) en plus de la sauvegarde finale.

MAX_PROJECTED_HOURS : 3.0 -> 5.5.

## Bug critique trouve : le plafond de duree ne s'est JAMAIS applique correctement

v4 (3h) ET v5 (5.5h) se sont TOUTES DEUX arretees a exactement 40 exemples -- pas une
coincidence, un bug de logique identique dans les deux runs. La condition d'arret comparait
le temps PROJETE POUR FINIR TOUT LE CORPUS (3621 exemples) au plafond, pas le temps REELLEMENT
ECOULE. Or finir le corpus entier prend ~8.8h au rythme mesure, quel que soit le plafond choisi
(3h, 5.5h, peu importe) -- la boucle s'arretait donc systematiquement des la premiere
verification (n=40), le plafond n'ayant jamais eu la moindre chance de jouer son role reel.
**Consequence : on n'a jamais fait tourner un vrai test GRPO a grande echelle jusqu'ici.**

Corrige : la condition est desormais `time.time() - t_start > MAX_PROJECTED_HOURS * 3600`
(temps ecoule reel), pas une extrapolation du temps necessaire pour tout le corpus. La
projection "epoch complete a ce rythme" reste affichee a titre informatif seulement.

Resultat de la validation complete (475 ech., pas les 150 bruites de QUICK_VAL_N) du checkpoint
round-1 (40 exemples, 5 pas d'optimiseur) : CER 0.0549 WER 0.1733 final 0.1141, soit +1.2% PIRE
que la reference round-6 (0.1128) -- pas -3.8% comme le suggerait a tort la mesure a 150
echantillons pendant l'entrainement. Confirme exactement la reserve deja soulevee par
l'utilisateur : un mini-entrainement de 5 pas ne produit aucun signal interpretable, seulement
du bruit qui peut aller dans un sens ou l'autre. Aucune conclusion sur GRPO a tirer de ce
checkpoint -- le vrai test necessite le round complet, desormais possible avec le bug corrige.

## v6 : le correctif du garde-fou fonctionne -- premiere vraie progression

Confirme : la boucle depasse desormais largement 40 exemples (680+ a 88 min ecoulees), les
checkpoints intermediaires se sauvegardent correctement (225, 465, 699 exemples). Premiere fois
que ce test tourne reellement a l'echelle prevue.

**OOM residuels recurrents (pas critiques, mais a corriger pour le prochain round)** : ~8 pertes
sur 680 exemples (~1.2%), toujours sur des images lourdes (0.7-2.3 Mpx), MEME apres la reduction
de MAX_PIXELS a 768*512. Diagnostic par les chiffres du message CUDA lui-meme : la memoire
utilisee OSCILLE entre 13.3 et 14.17 Go (sur 14.56 Go disponibles) au fil du run, pas une
progression monotone -- signature de FRAGMENTATION de l'allocateur CUDA (des blocs de taille
fixe alloues/liberes ne se reutilisent pas bien face a des images de tailles tres variables),
pas d'un manque de memoire pur. Le message d'erreur CUDA le suggere lui-meme :
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Pas applique a chaud (impossible sur un
kernel deja lance) -- recommande pour le prochain round.

Run laisse continuer sans interruption : le taux de perte (~1.2%) ne fait pas deraper le
garde-fou anti-echecs-consecutifs, et les checkpoints periodiques protegent deja la progression.

## GRPO round-2 (vrai test, 2557 exemples, 319 pas) : resultat NEGATIF confirme

Validation complete (475 ech.) : CER 0.0544 WER 0.1733 final 0.1138, soit +0.9% PIRE que la
reference round-6 (0.1128) -- quasi identique au round-1 (+1.2% pire, apres seulement 5 pas).
**Deux checkpoints independants, entrainement 64x plus important (319 vs 5 pas), MEME verdict.**
Ce n'est plus imputable a un sous-entrainement -- c'est un resultat qui se reproduit.

Le signal interne "prometteur" a 150 echantillons (-4.3% pour round-2, -3.8% pour round-1)
utilise `val_df.sample(..., random_state=0)` -- LE MEME sous-ensemble fixe a chaque fois, pas
un tirage aleatoire different par round. Ce n'est donc pas du bruit d'echantillonnage classique
mais un BIAIS SYSTEMATIQUE de ce sous-ensemble precis, qui avantage artificiellement ce
checkpoint deux fois de suite. Le mecanisme exact de ce biais n'est pas investigue plus avant
(secondaire face au resultat principal) mais confirme : ne plus jamais decider sur QUICK_VAL_N
pour cette lignee de checkpoints, toujours attendre la validation complete.

**Hypothese principale pour le resultat negatif** : decalage entrainement/inference. GRPO
entraine sur des completions ECHANTILLONNEES (temperature=1.0, do_sample=True), mais
l'evaluation utilise le beam search DETERMINISTE (num_beams=4). Le mecanisme deplace la
distribution d'echantillonnage vers de meilleures recompenses relatives, sans garantie que ce
deplacement se traduise en gain sous decodage beam -- particulierement avec un LR prudent
(2e-6) qui limite l'ampleur du deplacement de la politique.

**Piste GRPO : resultat negatif honnete apres investissement reel (~6h GPU cumulees sur les
deux rounds + evaluations).** Pas de raison de croire qu'un round supplementaire dans la MEME
configuration inverserait la tendance -- le signal est constant, pas bruite. Options avant
fermeture definitive : (1) diagnostiquer si le deplacement de policy est visible en evaluant
via ECHANTILLONNAGE plutot que beam (confirmerait/infirmerait l'hypothese de decalage sans
nouveau cycle d'entrainement) ; (2) fermer la piste et reallouer le temps GPU restant vers
d'autres leviers (second VLM, etc.).

## Diagnostic sampling : ni hypothese A ni B -- aucun effet mesurable

Reference (round-6) et policy (round-2, 2557 ex./319 pas) evaluees TOUTES LES DEUX sous
echantillonnage (temperature=1.0, meme regime que l'entrainement), 475 ech., k=4 par exemple :

    recompense moyenne reference : -0.1387
    recompense moyenne policy    : -0.1388
    delta : -0.0001 -- IC95% (bootstrap n=2000) [-0.0041, +0.0037] -- P(pas mieux) = 0.544

Statistiquement indiscernables. Ni l'hypothese A (le deplacement de policy est reel mais ne
profite pas au beam) ni l'hypothese B (le deplacement est mauvais) ne se confirme -- **le
constat le plus honnete est qu'il n'y a EU AUCUN deplacement mesurable**, dans un sens ou
l'autre, meme dans le regime d'entrainement natif. Interpretation la plus probable : LR=2e-6
(choisi deliberement prudent pour ne pas destabiliser un SFT convergent) combine a 319 pas
n'a simplement pas suffi a deplacer la politique de facon detectable. Le leger +0.9% pire
observe sous beam est vraisemblablement du bruit autour d'un effet quasi nul, pas un vrai
dommage.

**Conclusion sur GRPO cette session** : ni preuve que ca marche, ni preuve que ca casse le
modele -- preuve que CETTE configuration (LR tres prudent, ~70% d'une epoch) est trop timide
pour produire un effet. Reprendre necessiterait soit un LR plus eleve, soit beaucoup plus de
pas -- les deux avec un risque de derive plus grand, a rediscuter avant tout nouveau round.

## Soumission Qwen-GRPO round-2 sur demande explicite

`submissions/qwen_grpo_round2_v12.csv` : decodage complet de Test.csv (1374 lignes, beam=4)
avec le checkpoint round-2, malgre l'absence de gain interne -- demande explicitement par
l'utilisateur pour voir ce que dit le leaderboard public sur un echantillon different. Fichier
valide (1374 lignes, IDs alignes, aucune valeur vide). PAS encore soumis sur Zindi -- decision
a prendre par l'utilisateur.

## Confirmation leaderboard public : GRPO round-2 solo = 0.877729

Score reel Zindi pour `qwen_grpo_round2_v12.csv` (Qwen-GRPO seul, sans vote CRNN) :
**0.877729**, tres en dessous du meilleur score confirme (vote4, 0.898340). Coherent avec le
diagnostic interne (aucun gain mesurable, cf. section precedente) -- pas de surprise positive
du leaderboard public qui aurait pu contredire la validation locale.

**vote4_qwen5_v11.csv (0.898340) reste la meilleure soumission.** Piste GRPO fermee dans sa
configuration actuelle (LR=2e-6, ~70% d'une epoch) : aucun signal exploitable pour l'instant.
Reprise eventuelle necessiterait un changement de configuration (LR plus eleve ou beaucoup
plus de pas), pas une simple repetition -- a rediscuter si le temps restant le justifie.

## Second avis externe : verification factuelle et lancement du test zero-shot TrOCR vs TRIDIS

Un second LLM a propose TRIDIS v2 (magistermilitum/tridis_v2_HTR_historical_manuscripts) comme
candidat superieur a TrOCR-large-handwritten simple, plus plusieurs autres pistes
(pseudo-labeling transductif, hard-example training, GRPO reconfigure G=8/LR=1e-5/KL=0.02,
fusion par confiance, adaptation scribe).

**Verifications faites (pas acceptees sur parole)** :
- TRIDIS existe bien (fiche HF confirmee), MIT, base TrOCR-large-handwritten + 245k lignes
  historiques + 400k synthetiques, CER 5-10%/WER 13-24% -- MAIS entraine sur **latin medieval,
  ancien francais, ancien espagnol** (scripts Textualis/Cursiva, 11e-16e s.), PAS sur de
  l'anglais du 17e-18e siecle. Decalage de langue ET de periode sous-estime par l'analyse
  externe -- aucun des deux modeles (TrOCR IAM anglais mais periode differente, TRIDIS periode
  historique mais mauvaise langue) n'est un match evident, d'ou le test empirique plutot que
  trancher sur intuition.
- Regles Zindi verifiees par recherche independante : pseudo-labeling transductif CONFIRME
  autorise si entierement automatise ; CHURRO-3B CONFIRME refuse (licence Qwen Research non
  commerciale). Les deux affirmations de l'analyse externe sont exactes sur le fond (date
  exacte legerement differente : ~fin juillet/mi-aout plutot que "11 septembre").
- Diagnostic GRPO "echantillons quasi-identiques -> avantage nul" **REFUTE par nos propres
  donnees** (grpo_sampling_diagnostic.csv) : seulement 18% des exemples ont les 4 echantillons
  a recompense exactement identique, spread median de 0.031 -- la diversite intra-groupe existe
  reellement dans ~82% des cas. Mecanisme specifique non retenu.
- Description de la recompense comme "discrete" (0/-1/-1) **fausse** pour notre implementation :
  426 valeurs distinctes sur 475 exemples (quantite continue basee sur distance d'edition).

**Lancee** : comparaison zero-shot (aucun fine-tuning) TrOCR-large-handwritten vs TRIDIS v2 sur
les 475 ech. de validation figee, chaque modele avec sa config documentee propre. Chargement de
TRIDIS suit exactement le code de sa fiche (remplacement vocab/projection + poids charges par
dessus l'architecture TrOCR-large de base). Objectif : savoir lequel transfere le mieux AVANT
d'investir en fine-tuning.

## Bug zero-shot corrige : contournement Pascal herite a tort sur un notebook T4

Le premier lancement a plante des le chargement de trocr-large-handwritten : ses poids sont
distribues en .bin (pickle), que `transformers` recent refuse de charger tant que torch < 2.6
(CVE-2025-32434). Cause : j'avais copie-colle le contournement Pascal (torch==2.4.1+cu118) des
notebooks Qwen sans reflechir a sa necessite ici -- ce notebook tourne exclusivement sur T4
(sm_75), qui n'a jamais eu besoin de ce downgrade. Retire, assertion explicite torch>=2.6
ajoutee. Relance en v2.

## Verification de la question de licence TRIDIS -- resultat : GENUINEMENT NON RESOLU

Un second avis externe s'est auto-corrige sur la question TRIDIS, evoquant une clarification
Zindi du 11 septembre restreignant les datasets externes. Verifie a la source (pas sur la
paraphrase du LLM) :

- **Texte exact confirme** (meganomaly, organisateurs, 11 sept 2026 11:09, discussion 34734) :
  "Competition data only may be used for training or fine-tuning. Additional external datasets
  may not be used to train, fine-tune, pseudo-label or otherwise adapt your model." + "Publicly
  available pretrained models are permitted if their licenses allow commercial deployment."
- **Le pseudo-labeling sur le TEST SET de la competition reste autorise** (clarification
  anterieure du 17 aout, non contredite par celle du 11 septembre qui vise les datasets
  EXTERNES, pas les propres donnees de la competition) -- pas de contradiction entre les deux,
  contrairement a une premiere lecture confuse.
- **La question specifique de TRIDIS (un modele pre-entraine par un tiers sur des CORPUS
  EXTERNES) reste ouverte et sans reponse** : une discussion Zindi (34712, "Pretrained model
  licensing: does training-data provenance matter, or only the weights licence?", posee le
  8 sept 2026) pose EXACTEMENT cette question (a propos de TrOCR d'ailleurs) et n'a recu
  AUCUNE reponse des organisateurs a la date de verification (13 sept). **Genuinement non
  tranche**, pas juste une prudence excessive du second avis.

**Decision** : ne pas construire de strategie competitive sur TRIDIS avant clarification
explicite de Zindi (poser la question ou attendre une reponse a la discussion existante).
TrOCR-large-handwritten (premier partie, Microsoft, usage etabli) porte un risque bien moindre
et reste le candidat sur lequel investir en priorite. Le test zero-shot compare neanmoins les
deux (cout marginal), car meme si TRIDIS s'avere finalement inadmissible, savoir s'il transfere
mieux informe sur la valeur generale de la piste "famille TrOCR pour manuscrits historiques".

## v2 : TrOCR reussi, TRIDIS a plante sur une API deprecated -- corrige

Le correctif torch a fonctionne : TrOCR-large-handwritten zero-shot (aucun fine-tuning) tourne
et donne **CER 0.3860, WER 0.6671, final 0.5266**, en 0.4s/exemple. Un score zero-shot mediocre
est attendu (jamais vu notre domaine/periode), mais rapide et pas incoherent -- une base
plausible pour un fine-tuning, comme Qwen avant son propre fine-tuning.

TRIDIS a ensuite plante : le code de sa fiche modele configure la generation via
`model.config.X` (ancien style HF), mais la version de `transformers` installee ici l'interdit
desormais et exige `model.generation_config.X`. Pas une erreur de transcription du code de la
fiche (suivi fidelement) -- une evolution de l'API HF entre la publication de TRIDIS et la
version de transformers utilisee ici. Corrige (memes valeurs, nouvel emplacement). Relance v3.

## Comparaison zero-shot terminee : TRIDIS bat nettement TrOCR

TRIDIS v2 (zero-shot) : CER 0.2489 WER 0.5677 final 0.4083
TrOCR-large-handwritten (zero-shot) : CER 0.3860 WER 0.6671 final 0.5266

TRIDIS ~22% meilleur en relatif. Confirme par inspection visuelle (pas juste l'agregat) : sur
les lignes "faciles", TRIDIS transcrit quasi mot pour mot ; sur les lignes difficiles, les deux
hallucinent mais TRIDIS garde mieux la structure/le rythme du texte -- coherent avec un vrai
transfert perceptif des manuscrits historiques degrades, meme au travers d'un decalage de
langue. Licence TRIDIS toujours non tranchee (cf. section precedente) -- on avance sur TrOCR
(sur, admissible) en parallele de la question posee a Zindi sur TRIDIS.

## Fine-tuning TrOCR lance -- hyperparametres verifies, pas devines

Avant lancement : max_target_length mesure localement (p99=28, max=35 tokens sous le tokenizer
TrOCR, pas repris des 160 de Qwen) ; ratio largeur/hauteur de nos images mesure (mediane 16.4,
jusqu'a 30) -- utilise pour justifier de GARDER le pretraitement par defaut (ecrasement 384x384)
plutot que d'adopter un redimensionnement preservant le ratio + padding suggere par un second
avis externe : le calcul montre qu'a un ratio pareil, cette alternative laisserait une hauteur
de texte effective d'environ 23px noyee dans du vide, gaspillant la majorite des patches du ViT
-- pas evidemment meilleur que l'ecrasement, donc pas de raison de changer deux variables
(pretraitement + fine-tuning) a la fois pour ce premier essai.

Fine-tuning COMPLET (pas de LoRA, modele assez petit ~558M) : LR=4e-5, AdamW wd=0.01, warmup
lineaire 10%, batch=8 (images uniformes 384x384, pas de complexite de padding variable comme
Qwen), jusqu'a 15 epochs avec meilleur checkpoint sur CER de validation COMPLETE (475 ech., pas
de sous-echantillon -- cout mesure faible pour ce modele, evite le piege QUICK_VAL_N deja
rencontre avec GRPO), arret anticipe apres 3 epochs sans amelioration.

## Fine-tuning TrOCR v1 : OOM apres le smoke-test -- angle mort du smoke-test identifie et corrige

Premier lancement : OOM en pleine boucle reelle, APRES un smoke-test "reussi". Cause : le
smoke-test evitait volontairement `optimizer.step()` (meme discipline que pour GRPO, ne pas
gaspiller un pas sur des donnees factices) -- mais AdamW n'alloue son etat persistant (moments
m et v, 2x la taille du modele, soit ~4.9 Go pour 609.7M parametres reels mesures) qu'au tout
PREMIER appel reel a `.step()`. Le smoke-test passait donc a cote du veritable pic memoire,
exactement le meme angle mort deja rencontre et corrige pour GRPO.

Egalement identifie : le fine-tuning tournait en fp32 complet (609.7M parametres x 16 octets
pour poids+gradients+etat Adam ~9.7 Go de base), sans mixed-precision -- oubli, malgre avoir
annonce fp16 a l'utilisateur.

Corrections : (1) mixed-precision reelle (torch.amp autocast+GradScaler, poids maitres fp32,
calcul fp16 -- signatures verifiees localement avant usage, pas devinees) ; (2) batch_size 8->4
+ accumulation de gradient sur 2 micro-batches (meme batch effectif 8, moins de memoire
d'activation par pas) ; (3) smoke-test appelle desormais reellement `.step()` (cout accepte :
un pas jete sur un batch reel) pour verifier le pic memoire AVANT de s'engager dans la boucle
complete. Relance en v2.

## v2 : mon propre smoke-test a rate une fausse alarme -- assertion trop stricte, corrigee

v2 a plante des le smoke-test : `assert grad_norm > 0` a echoue au tout premier pas. Diagnostic :
ce n'etait PAS forcement une vraie panne -- GradScaler demarre avec une echelle elevee (65536
par defaut) et PEUT legitimement sauter les tout premiers pas le temps de se calibrer (protocole
documente de PyTorch AMP), sans que ce soit une erreur. Mon assertion, en testant un seul pas
sans distinguer "saute par le scaler" de "aucun gradient", confondait les deux -- et le message
d'erreur generique ("gradient nul") ne montrait meme pas la valeur reelle (aurait pu etre NaN,
pas 0, les deux echouant `> 0` de la meme facon).

Corrige : le smoke-test tente desormais jusqu'a 3 pas, affiche loss/grad_norm/echelle du scaler
a chaque pas, et ne s'arrete en erreur que si AUCUN des 3 n'a produit une mise a jour saine et
appliquee (pas seulement sautee par le scaler). Relance v3.

## v3 : NaN de gradient persistant en fp16 -- AMP abandonne, retour au fp32

Le smoke-test corrige a revele un vrai probleme cette fois (pas une fausse alarme) : grad_norm
= NaN sur les 3 pas testes, avec l'echelle du GradScaler redescendant en continu
(65536->32768->16384->8192) sans jamais se stabiliser -- signature d'une instabilite numerique
persistante du calcul BACKWARD en fp16, pas de la calibration normale de debut d'AMP (qui se
stabilise typiquement en 1-2 pas). Le forward restait pourtant sain (loss finie et raisonnable
a chaque pas), isolant le probleme au backward specifiquement.

Ajuster l'echelle initiale du scaler n'aurait pas corrige une instabilite structurelle (la
magnitude de l'echelle de perte n'affecte pas la precision fp16 de chaque activation interne).
Decision : abandon d'AMP, retour a un calcul fp32 complet -- plus lent/gourmand mais
numeriquement sur. BATCH_SIZE=4 + GRAD_ACCUM=2 (deja reduits) conserves pour absorber le cout
memoire. Risque OOM residuel juge plus faible qu'avec Qwen : toutes les images font 384x384
FIXE ici (pas de tailles variables), donc pas de fragmentation d'allocateur attendue. Relance v4.

## Fine-tuning TRIDIS lance en parallele de TrOCR

Decision utilisateur explicite malgre la question de licence non tranchee (deja signalee et
verifiee -- discussion Zindi 34712 toujours sans reponse) : fine-tuner reste une experience
low-stakes (rien n'est soumis sans clarification prealable). Toutes les lecons du fine-tuning
TrOCR reprises directement (meme architecture de base, memes pieges attendus) : pas d'AMP (NaN
persistant deja observe sur cette base), fp32 complet, batch=4+accum=2, smoke-test a 3 pas reels.

Seule difference substantielle : MAX_TARGET_LENGTH=64 (mesure specifiquement sous le tokenizer
TRIDIS, vocab_size=8000 contre ~50265 pour TrOCR -- p99=40/max=52 tokens, pas les 48 de TrOCR).
Chargement du modele identique au code deja verifie dans le notebook de comparaison zero-shot.

Lance en vrai parallele du fine-tuning TrOCR (toujours en cours), 2 sessions GPU concurrentes,
quota large (16.15h/30h restantes).

## RESOLU : TRIDIS confirme admissible -- texte complet de la clarification Zindi obtenu

L'utilisateur a fourni le texte integral de la clarification Zindi du 11 sept 2026 (discussion
34734), incluant une phrase absente de ma verification precedente (qui n'avait recupere qu'un
extrait partiel) :

"Participants are not required to independently verify the licences of every dataset used
upstream by the original model author, unless the model licence or documentation explicitly
carries those restrictions through to downstream use."

Ca tranche EXACTEMENT la question ouverte trouvee dans la discussion 34712 ("est-ce que la
provenance des donnees d'entrainement compte, ou seulement la licence des poids ?") : la
provenance NE COMPTE PAS, sauf si le modele lui-meme reporte explicitement une restriction.
Verifie specifiquement pour TRIDIS (nouvelle recherche ciblee) : licence MIT confirmee, AUCUNE
clause de report de restriction dans la documentation malgre les corpus sources externes listes
(Alcar-HOME, e-NDP, Himanis, etc.).

**TRIDIS est donc CONFIRME ADMISSIBLE.** Le fine-tuning en cours (notebooks/tridis_finetune)
n'est plus une simple experience low-stakes -- c'est une piste pleinement soumissible si les
resultats sont bons. Meme raisonnement s'applique a TrOCR-large-handwritten (deja considere sur
et jamais remis en question).

## Repartition du quota : TRIDIS deplace vers le compte Arthur

Suite au risque identifie (deux runs concurrents sur le meme compte, quota principal serre a
15.18h restantes, pire cas theorique ~20h necessaires pour les deux) : TRIDIS annule sur le
compte principal (CANCEL_ACKNOWLEDGED) et relance sur le compte Arthur (18.94h de marge, aucun
kernel actif). Plafond de duree de securite (MAX_WALL_HOURS=10, absent du premier lancement)
ajoute a cette occasion -- le meilleur checkpoint est deja sauvegarde a chaque amelioration
pendant la boucle, donc un arret sur ce plafond ne perd pas le progres deja fait.

Etat : TrOCR continue sur le compte principal (quota desormais dedie a lui seul). TRIDIS
redemarre a zero sur le compte Arthur (aucune reprise de l'epoch 1 deja calculee sur le compte
principal, perdue avec l'annulation).

## TrOCR et TRIDIS fine-tunes : resultats finaux, PISTE FERMEE

Les deux fine-tunings complets ont reussi techniquement (15 epochs chacun, aucun probleme de
convergence), mais **aucune des trois configurations testees n'apporte de gain significatif** au
vote de production (protocole hold-out+bootstrap habituel, IC95% + P(pas mieux)) :

| Configuration | Score individuel (final) | Gain apparent (vote) | IC95% | Verdict |
|---|---|---|---|---|
| TrOCR seul (+vote5) | 0.1351 | -0.89% | -- | P=0.587, rejete |
| TRIDIS seul (+vote5) | 0.1381 | +2.78% | [-0.0058,+0.0118] | P=0.273, non significatif |
| TrOCR+TRIDIS (+vote6) | -- | +0.62% | [-0.0073,+0.0092] | P=0.443, non significatif |

Complementarite mutuelle TrOCR<->TRIDIS mesuree : les deux se trompent ENSEMBLE sur 88-92% de
leurs erreurs respectives -- confirme qu'ils partagent le meme biais (meme architecture de base
`trocr-large-handwritten`), donc les combiner n'ajoute presque rien. TRIDIS individuellement est
le signal le plus prometteur des trois (P(TRIDIS correct|Qwen faux)=10.3% contre 6.9% pour TrOCR)
mais reste sous le seuil de significativite.

**Conclusion : ~20h de GPU cumulees entre les deux fine-tunings n'ont produit aucun gain
defendable. Piste fermee**, sauf signal radicalement different a l'avenir (pas juste refaire un
run identique -- diagnostique deja fait : les deux modeles ont converge proprement, pas un
probleme de chance sur un seed).

## Modele de restauration de casse (BERT truecasing) : 5e tentative, 5e echec

Recherche menee sur l'etat de l'art avant construction (voir conversation) : BERT + classification
de tokens est l'architecture dominante pour le truecasing (NeMo, AssemblyAI, litterature
academique convergent). Choix motive par le diagnostic deja etabli (oracle casse-parfaite sur
v13 : -11.3% relatif sur la metrique finale) et la volonte d'un signal CONTEXTUEL INDEPENDANT du
LM caractere de decodage (contrairement a la tentative #3, circulaire).

**Construit et valide avant lancement** (alignement mot->sous-mots teste sur mot archaique reel
"publique", forward/backward pass verifie, loss initiale coherente ~ln(3)). Entraine sur Kaggle
T4 (bert-base-cased, 110M params, texte seul, ~quelques dizaines de minutes) : **91.86%
d'accuracy per-mot** (epoch 5, early stopping epoch 9) contre 77.6% de baseline (toujours LOWER)
-- signal contextuel clairement appris, en apparence tres prometteur.

**Test reel sur le vote4 (hold-out+bootstrap, val fige, protocole standard) : ECHEC NET, pas
juste non-significatif.**
- vote4 brut sur B (146) : 0.1028
- vote4 + correction casse sur B : 0.1271 (**-23.64%, degradation**)
- IC95% [-0.0307, -0.0177] -- entierement negatif, ne traverse PAS zero. P(pas pire)=1.000.

Cause identifiee sur les exemples concrets : le modele **ecrase des mots deja corrects** avec la
mauvaise casse (ex. "appointed" -> "Appointed" alors que la cible garde la minuscule) --
exactement le risque de "sur-correction sur input deja propre" identifie dans le papier ICDAR
2026 HIPE-OCRepair (post-correction OCR de documents historiques par LLM), anticipe avant
construction mais confirme quand meme a l'usage.

**Defaut methodologique identifie a posteriori** : le split interne sub-train/sub-val utilise
pour l'early stopping du BERT etait un simple split ALEATOIRE, pas le split GROUP-AWARE de
`split.py` (qui existe specifiquement parce que ce corpus contient des passages quasi-dupliques).
Le 91.86% d'accuracy pendant l'entrainement etait donc probablement gonfle par fuite de formules
template entre sub-train et sub-val -- mais cela n'invalide PAS la conclusion : le vrai test
(val fige, jamais touche par ce modele, correctement isole) est sans ambiguite negatif.

**Verdict : 5e tentative de correction de casse qui echoue sur ce corpus** (4 heuristiques +
ce modele BERT entraine), toutes convergeant vers la meme conclusion : les conventions de casse
de ces documents legaux du 17e resistent a toute approche texte-seul, apprise ou non. Piste
FERMEE sans signal radicalement different (le seul candidat restant : un signal visuel
independant du texte -- hauteur relative du trait -- chantier bien plus lourd, non tente).

Levier restant non teste : **pseudo-labeling** sur le vrai test set (calibration deja faite,
voir plus haut : accord-exact+confiance>=p70 -> 100% precision a <=2 caracteres, 11% couverture).

## Lecture leaderboard reelle : vote4+Qwen-pseudolabel bat la production (contredit le hold-out)

Soumis pour lecture leaderboard reelle malgre le test hold-out non-significatif/legerement
defavorable : **vote4_qwen_pseudolabel_v13.csv -> public 0.899632**, contre 0.898340 pour la
production (vote4_qwen5_v11). **Gain reel confirme**, alors que notre hold-out interne (146
lignes) penchait du mauvais cote (P=0.858). Rappel utile : le hold-out interne est bruite sur un
si petit echantillon, le leaderboard public (echantillon plus large du vrai test) est la lecture
la plus proche de la verite qu'on ait. **vote4_qwen_pseudolabel_v13 devient la nouvelle
reference confirmee (meilleur score de tout le projet).**

**vote5_tridis_v14 -> public 0.894796** -- confirme NEGATIF, et nettement (-0.0035 vs
production, -0.0048 vs v13). Contrairement au cas Qwen-pseudolabel, ici le leaderboard confirme
le sens du signal interne (P=0.273, deja cote "pas confiant") plutot que de le contredire --
**TRIDIS est desormais ferme avec certitude reelle**, pas seulement suspecte sur hold-out.

Bilan des 3 soumissions de la soiree :

| Soumission | Public Zindi | vs production |
|---|---|---|
| vote4_qwen5_v11 (production, avant ce soir) | 0.898340 | reference |
| **vote4_qwen_pseudolabel_v13** | **0.899632** | **+0.0013, MEILLEUR SCORE DU PROJET** |
| vote5_tridis_v14 | 0.894796 | -0.0035, confirme pire |

## Pivot strategique : le "verrou perceptif" et le pari Qwen2.5-VL-7B

Apres 7 echecs consecutifs cote decodage/ensemble/donnees marginales, relecture complete de
STRATEGY.md (au-dela de cette session) pour comprendre la cause commune. Diagnostic deja
etabli, mais pas remis au centre : **oracle sur le 24-best du beam CRNN = 0.0865 CER (vs 0.1195
top-1)** -> `public~=0.907` **MEME AVEC UN DECODEUR PARFAIT**, sous la cible de 0.93. Dans 65%
des erreurs, la bonne reponse n'est dans AUCUNE hypothese -- jamais percue, pas juste mal
choisie. Qwen avait ete choisi a l'origine comme "biggest-ceiling bet" precisement pour cette
raison (oracle-rescoring : 92% des erreurs CRNN = le modele confiant dans la mauvaise reponse,
pas un probleme de recherche). **Les 7 echecs de cette session partagent tous le meme defaut** :
ils ajustent le decodage/l'ensemble d'un perceur DEJA plafonne, au lieu de deplacer le plafond.

**Decision : passer a Qwen2.5-VL-7B-Instruct** (au lieu de 3B), en LoRA quantifie 4-bit NF4 +
double quantification (recette QLoRA standard). Contrainte historique reexaminee : la
retrogradation torch==2.4.1+cu118 (contournement Pascal/P100) est inutile et CONTRE-PRODUCTIVE
sur T4 (cible explicite de tous les runs recents) -- casse `set_submodule` requis par la
quantification bitsandbytes moderne. 3 tentatives de smoke-test :
1. 8-bit + torch retrograde 2.4.1 -> `AttributeError: set_submodule` (bug de version, corrige
   en gardant le torch preinstalle Kaggle >=2.6).
2. 8-bit + torch Kaggle -> OOM de justesse (manque ~2 Go sur 14.56 Go, echoue a l'etape
   `prepare_model_for_kbit_training` qui remonte les LayerNorm en fp32).
3. **4-bit NF4 + double quant + PYTORCH_ALLOC_CONF=expandable_segments -> SUCCES.** VRAM pic
   11.88/15.6 Go (3.75 Go de marge), 5 pas reels sains, ~1.5s/pas (vs 2.09s/pas pour le 3B fp16
   -- seulement 1.5x plus lent pour 2.2x plus de parametres, 8.33B total, 40.4M entrainables LoRA).

**Round reel lance** (`notebooks/qwen7b_finetune`) : projection 3.14h/epoch (mesuree sur
warmup reel, pas estimee), MAX_WALL_HOURS=7.5 pour rester sous la limite de session Kaggle
(12h) avec marge pour la validation complete finale -- ~3 epochs attendues dans cette session.
RUN_TEST_INFERENCE desactive (inference dediee une fois le checkpoint valide par
hold-out+bootstrap, meme discipline que le 3B).

**Resultat round 1 (2 epochs reellement completees, arret propre par MAX_WALL_HOURS a 7.66h)** :
- epoch 1 : quick_val_CER 0.0859
- epoch 2 : quick_val_CER 0.0737 (**-14% relatif, vraie amelioration continue, pas de plateau**)
- **Validation complete officielle (475 lignes) : CER 0.0754, WER 0.2068, final 0.1411**

Comparaison brute : **PIRE** que le Qwen 3B de production (final 0.1128, mature apres plusieurs
rounds cumules). Mais comparaison pas equitable en l'etat : le 3B a atteint 0.1128 apres
PLUSIEURS rounds (4 epochs initiales + corrections + pseudo-labeling), le 7B n'en est qu'a 2
epochs de son tout premier round. La tendance epoch1->epoch2 est nettement positive, aucun
signe de plafond atteint. **Verdict a ce stade : inconclusif, pas un echec confirme** -- il
faudrait continuer l'entrainement (rounds supplementaires, meme mecanisme de chainage que le
3B) pour vraiment trancher si le pari "plus de capacite de perception" paie.

**Bloque par l'epuisement du quota GPU** (voir section suivante) avant de pouvoir lancer un
round 2. Checkpoint (2 epochs) sauvegarde et pret a reprendre des que le quota est disponible.

### Test leaderboard reel : Qwen7B seul, puis vote5+Qwen7B

**Qwen7B seul soumis directement (avant meme le vote)** : public **0.865437** -- coherent avec
l'estimation interne (final=0.1411, formule `1-final-0.0065` donne ~0.852, dans le bruit connu
du LB public). Confirme que le checkpoint seul est bien plus faible que le Qwen 3B production.

**Vote5 (3 CRNN + Qwen3B + Qwen7B, poids w_qwen3b=1.5/w_qwen7b=2.0 calibres sur hold-out)** :
complementarite Qwen7B<->Qwen3B mesuree FAIBLE (P(Qwen7B correct|Qwen3B faux)=4.7%, plus bas
que TRIDIS 10.3% et TrOCR 6.9%), vote5 NEGATIF sur hold-out interne (-3.45%, IC95%
[-0.0113,+0.0042], P=0.820). **Soumis quand meme pour lecture reelle** (meme logique que
d'habitude) : **public 0.897210** -- confirme legerement PIRE que vote4 production (0.898340)
et nettement PIRE que le record actuel (v13, 0.899632), mais moins mauvais que TRIDIS (0.894796).

**Cette fois le signal interne etait directionnellement correct** (contrairement au cas
Qwen-pseudolabel ou le hold-out avait tort) -- pas une regle generale a en tirer, juste un
rappel que le hold-out interne reste un indicateur bruite, ni fiable a 100% ni a rejeter
systematiquement.

## NOUVEAU RECORD : entrainement "integral" (Train.csv complet + pseudo-labels), Qwen 3B

Round supplementaire (2 epochs, cumul 7 avec le round-7) sur Qwen 3B, cette fois en incluant
les 475 lignes jusqu'ici reservees au val fige (donc plus de hold-out interne pour cette lignee,
choix methodologique assume -- voir plus haut). Lance sur le compte d'un collaborateur externe
(Ibrahim, `daniokodan`) apres epuisement du quota des deux comptes habituels -- voir section
"Incident quota GPU" pour le contexte complet (blocage reseau initial du a l'absence de
verification telephone, resolu).

Entrainement reussi proprement (loss 0.20->0.135 sur les 2 epochs, quelques fluctuations de lot
normales en fin de parcours mais pas de divergence), decodage test complet automatique en fin de
notebook. Vote a 4 (3 CRNN production + ce nouveau Qwen, poids 2.5) construit et soumis :

**public 0.903075 -- NOUVEAU RECORD, +0.0034 vs l'ancien (v13, 0.899632), premier score au-dessus
de 0.90.** Contrairement au cas TRIDIS (signal interne favorable mais reel negatif) ou au cas
Qwen7B (signal interne defavorable, confirme negatif), ici il n'y avait tout simplement AUCUN
signal interne disponible (hold-out sacrifie) -- la soumission etait un vrai saut dans l'inconnu,
qui a paye.

**vote4_qwen_fulldata_v16.csv devient la nouvelle reference confirmee (meilleur score du
projet).**

## Round 2 (2 epochs de plus, cumul 9) : LEGEREMENT PIRE -- le point optimal a ete depasse

Sur demande explicite de continuer, round supplementaire depuis le checkpoint a 7 epochs (meme
recette, memes 4262 lignes). Pattern de loss DIFFERENT et plus inquietant que le round 1 :
epoch 8 montre une VRAIE derive ascendante soutenue (0.09 -> 0.125 sur toute l'epoch, pas du
bruit de lot ponctuel comme precedemment), epoch 9 recupere partiellement (0.119 -> 0.107 ->
0.110). Signale AVANT soumission comme un signal potentiellement defavorable.

**Confirme par le leaderboard : public 0.901609**, PIRE que le record 7-epochs (0.903075,
-0.0015) mais toujours meilleur que l'ancien record v13 (0.899632). **Le pattern de loss etait
un vrai signal, pas du bruit** -- 7 epochs cumulees etait le bon point d'arret pour cette
recette, 9 epochs commence a legerement sur-ajuster. **Record inchange : vote4_qwen_fulldata_v16
(7 epochs, 0.903075) reste la meilleure soumission du projet.**

Round CRNN v13 equivalent (meme logique, Train.csv complet + pseudo-labels, lance sur le meme
compte Ibrahim) techniquement reussi -- 3 epochs, ~5 min de calcul GPU seulement, assertion de
reproduction de la baseline connue (0.0706/0.2642) validee avant integration du val fige au
train. **Mais resultat NEGATIF sur le vote** : vote4_crnn_fulldata_v17 -> **public 0.899359**,
legerement PIRE que meme l'ancien record (v13, 0.899632), et nettement pire que le nouveau
record Qwen fulldata (0.903075).

**L'entrainement integral ne se generalise PAS automatiquement d'un modele a l'autre.** Marche
tres bien pour Qwen 3B (+0.34%) mais echoue pour le CRNN v13. Hypothese : le CRNN est un tout
petit modele (12.9M parametres) deja converge apres 55 epochs originales -- 3 epochs
supplementaires rapides sur 641 lignes de plus, SANS pouvoir selectionner le meilleur epoch par
validation (val desormais dans le train), a plus de chances d'ajouter du bruit qu'un vrai gain.
Le Qwen 3B (bien plus gros, plus de marge de capacite) beneficie differemment de donnees
supplementaires. **Decision : ne PAS repeter cette recette sur h128/stackmix** -- upload en
cours annule, pas de raison d'attendre un resultat different sur le meme type de modele.

**Classement des soumissions de cette phase (record inchange : v13, 0.899632)** :

| Soumission | Public Zindi |
|---|---|
| **vote4_qwen_pseudolabel_v13 (record)** | **0.899632** |
| vote4_qwen5_v11 (production initiale) | 0.898340 |
| vote5_qwen7b_v15 | 0.897210 |
| vote5_tridis_v14 | 0.894796 |

**Verdict Qwen7B a ce stade : ni un succes ni un echec definitif.** Le checkpoint actuel
(2 epochs) n'ameliore rien, mais la tendance epoch1->epoch2 restait nettement positive avant
l'arret force par le quota. Question ouverte pour la suite : continuer l'entrainement (round 2,
memes mecanismes de chainage) une fois du GPU disponible, pour voir si la trajectoire se
poursuit jusqu'a depasser le 3B -- pas encore tranche.

## Incident quota GPU + decouverte d'un bug d'authentification Kaggle

Quota principal epuise (30/30h hebdomadaire, confirme a plusieurs reprises avec identite
revérifiée). Tentative de bascule vers le compte Arthur (KAGGLE_CONFIG_DIR) : **decouverte
qu'un token d'acces mis en cache a un chemin CODE EN DUR (`~/.kaggle/access_token`, ignore
KAGGLE_CONFIG_DIR) a fait tourner TOUTES les operations "compte Arthur" de cette session sur le
compte principal, sans le detecter**. Verifie en cachant temporairement ce fichier : Arthur
authentifie alors correctement (`arthurawi`), mais sa cle API stockee renvoie 401 sur tout
appel (meme lecture seule). Cause identifiee par recherche (pas supposee) : Kaggle a change son
mecanisme d'authentification (la bibliotheque `kaggle` 2.x n'honore plus le couple
USERNAME/KEY classique, seulement les tokens d'acces) -- confirme independamment en testant la
cle CLASSIQUE du compte PRINCIPAL en Basic Auth brut (curl) : echec identique 401, alors que ce
compte fonctionne normalement via son token en cache. Donc pas une cle Arthur revoquee, un
changement de plateforme (documente en ligne, probleme rapporte depuis ~2026-07-08). Correctif
necessaire : regenerer les identifiants via le nouveau flux OAuth (`kaggle auth login`), pas
une simple cle API classique depuis les parametres.

## Pipeline de pseudo-labeling construit et teste : 2 modeles, 2 echecs

**Extraction** (`scripts/extract_pseudo_labels.py`) : criteres calibres (accord-exact CRNN-vote
<->Qwen + confiance>=percentile70, seuil recalibre en VALEUR ABSOLUE sur le val fige pour
preserver le sens de la calibration) appliques aux 1374 vraies lignes de test. **166/1374
retenues (12.1%)**, coherent avec les 11.0% calibres sur val. Diversite confirmee (93% de
groupes uniques, prefixe normalise). **Verifie visuellement** sur 4 echantillons pris au hasard
(pas seulement les plus confiants) : les 4 correspondent exactement a l'image, y compris une
abreviation archaique ("pcell" pour "parcell") correctement transcrite.

### Round Qwen (continuation LoRA depuis le checkpoint de production, 1 epoch, LR faible)

Resultat individuel : **final 0.1128 -> 0.1165 (+3.28% relatif, REGRESSION)** sur la validation
complete officielle (475 lignes). Le quick-val bruite (150 ech.) avait deja alerte (0.0526 ->
0.0618, +17.5%) mais surestimait l'ampleur -- direction correcte, magnitude a prendre avec
prudence sur un petit echantillon.

Test de SUBSTITUTION dans le vote4 (pas ajout comme 5e votant -- remplacement direct du Qwen
production, hold-out+bootstrap standard, poids w=2.5 deja valide) :
- Sur l'ensemble complet (292 ex. communs aux 3 CRNN+Qwen) : vote4 production 0.1008 vs
  vote4+nouveau Qwen 0.1005 -- gain apparent marginal (+0.3%).
- **Sur hold-out B (146 lignes, jamais vu pour le choix de rien)** : production 0.1028 vs
  nouveau 0.1053 (**-2.47%, PIRE**). IC95% bootstrap [-0.0077, +0.0021] -- traverse zero mais
  penche nettement du cote negatif, P(substitution pas meilleure)=0.858.
- **NON significatif, et la tendance va dans le mauvais sens** -- meme schema deja vu cette
  session (v8/v9/v10, fusion ponderee) : un gain qui semble present sur l'ensemble complet
  s'evapore (voire s'inverse) sous hold-out. **Ne pas substituer.**

### Round CRNN v13 (continuation depuis checkpoint, LR 10x plus bas, early stopping patience=2)

Architecture verifiee par forensics sur le checkpoint (img_height=96, 82 classes), chargement
`strict=True` verifie localement avant envoi, vocabulaire des pseudo-labels verifie compatible
(aucun caractere manquant). Assertion de securite integree : le CER recharge doit reproduire
~0.0706 (valeur connue) avant de commencer le round -- verification passee.

**Resultat : ECHEC NET.** 2 epochs seulement (early stopping immediat, patience=2) :
- epoch 1 : val_CER 0.07143 (pire que la baseline 0.0706)
- epoch 2 : val_CER 0.07157 (encore pire)

Aucune amelioration -> le fallback du notebook a prudemment conserve le checkpoint ORIGINAL
inchange (**verifie byte-a-byte identique** entre le checkpoint pre- et post-round). Consequence
directe : les logits finaux (val/test) sont ceux du v13 original -- **aucun impact possible sur
le vote**, inutile de retester.

### Bilan pseudo-labeling (2/2 modeles testes, 2/2 echecs -- CONFIRME, pas juste individuel)

Meme volume ajoute (166 lignes, ~4.4% du train), meme effet dans les deux cas : ni Qwen ni le
CRNN v13 n'en tirent un gain -- Qwen regresse individuellement, le CRNN stagne/regresse legerement
et n'atteint jamais la baseline. Hypothese commune plausible : 166 lignes est un volume trop
faible pour apporter un signal net, quel que soit le type de modele -- le bruit d'apprentissage
(LR, ordre de melange, optimiseur reinitialise) domine sur un ajout aussi marginal. Prochaine
piste a considerer si le pseudo-labeling doit continuer : recalibrer le seuil de confiance a la
baisse (plus de volume, moins de precision garantie) plutot que reessayer a l'identique.

## Round "lisse" Qwen fulldata (test de l'hypothese redemarrage vs dilution)

Suite au round 2 fulldata (9 epochs cumulees, public 0.901609, pire que le record 7-epochs
0.903075), l'utilisateur a propose l'hypothese "dilution" (nouvelles donnees ajoutees entre
round 1 et round 2). **Correction factuelle apportee** : round 1 et round 2 utilisaient une
composition de donnees STRICTEMENT IDENTIQUE (4262 lignes, Train.csv complet + 166
pseudo-labels) -- aucune nouvelle donnee n'a ete ajoutee entre les deux, donc "dilution" n'est
pas le bon mecanisme.

**Hypothese alternative proposee et retenue** : chaque round chaine reinitialise l'optimiseur
AdamW et redemarre un warmup+cosine NEUF, dimensionne seulement pour ce round. Le schema cosine
du round precedent decroit naturellement vers ~0 a SA propre fin, mais le round suivant repart
du plancher (1e-5) -- relativement PLUS HAUT que la ou le schema precedent se dirigeait. Ce
"mini redemarrage a chaud" est une explication plus precise (fondee sur le code
EFFECTIVE_LR/CosineAnnealingLR) que celle observee : la loss du round 2 remonte de facon
soutenue en epoch 8 (0.09->0.125), contrairement a la decroissance monotone propre du round 1.

**Decision utilisateur** : accepte de retester depuis le checkpoint a 7 epochs (record), mais
avec UN SEUL round correctement planifie (pas de rechainage), et des hyperparametres
explicitement choisis pour refleter la convergence deja acquise -- LR explicitement reduit.

**Notebook construit** (`scripts/build_qwen_fulldata_smooth_notebook.py` ->
`notebooks/qwen_fulldata_smooth/`) :
- Reprend `barbados-qwen-fulldata-7ep-checkpoint` (7 epochs, record confirme).
- **UN SEUL warmup** (50 pas d'optimiseur) et **UN SEUL schema cosine**, dimensionne des le
  depart pour couvrir la totalite des 3 epochs prevues (`T_max = (4262//8)*3`) -- jamais
  recree entre epochs, contrairement au chainage precedent.
- **LR de pic reduit a 8e-6** : valeur NATURELLE de la formule deja utilisee
  (`1e-4 * 0.7^7 ~= 8.24e-6`), sans le plancher artificiel de 1e-5 qui avait ete applique au
  round 2 (le plancher est identifie comme faisant partie du probleme : il remontait le LR
  au-dessus de la trajectoire naturelle attendue a ce niveau de convergence).
- 3 epochs (pas 4, qui aurait exactement egale le total round1+round2) : contrainte de session
  Kaggle 12h -- 4 epochs (~13.2h entrainement seul) auraient depasse la limite avant meme
  l'inference. 3 epochs (~9.9h entrainement + ~1.3h inference ~= 11.2h) tient dans la marge.
  Cumul cible : 10 epochs (contre 11 pour round1+round2 chaine).
- Garde-fou de mesure reelle avant engagement (20 pas de warmup timés, projection affichee)
  plutot qu'une simple estimation a priori.
- Conception experimentale volontairement informative dans les deux sens : si ce round bat A
  LA FOIS le record 7-epochs ET le round1+2 chaine -> confirme le mecanisme de redemarrage. Si
  comparable au round1+2 (toujours pire que le record) -> suggere un sur-ajustement reel
  au-dela de 7 epochs, independant du probleme de planification.

**Lance** sur le compte d'Ibrahim (`daniokodan`, authentification confirmee via access token) :
`kaggle kernels push -p notebooks/qwen_fulldata_smooth` -> slug reel
`daniokodan/barbados-qwen-fulldata-smooth` (id et slug alignes cette fois, pas de decalage).
Statut confirme `RUNNING` peu apres le push. Sources de donnees reutilisees telles quelles
(deja partagees avec daniokodan lors du round 2) : `barbados-htr-data`,
`barbados-qwen-fulldata-7ep-checkpoint`, `barbados-pseudo-labels-round1`.

**A faire a la fin** : telecharger `qwen_fulldata_smooth_last/` + `submission.csv`, construire
le vote4 (variante de `decode_test_vote4_qwen_fulldata.py` repointee sur ce round), soumettre,
comparer aux deux points de reference (0.903075 record, 0.901609 round1+2 chaine).

## Vote epuise (8 tentatives, session complete) -- pivot vers StackMix natif pour Qwen

Suite a une demande explicite de creativite utilisateur ("je veux avoir 0.93, top 3"), 8
approches distinctes de correction/combinaison post-hoc ont ete testees sur l'ensemble de vote
existant (3 CRNN + Qwen) -- TOUTES negatives ou non significatives :
1. LM elargi aux pseudo-labels : gain 0.0000 (IC95% [0,0])
2. Retune W_QWEN (2.0-3.5) : gain 0.0000 (IC95% [0,0])
3. Correction de casse selective (signal de confiance `consensus_vote_with_confidence`, nouveau
   dans `src/tta.py`) : -0.05% meme au seuil le plus selectif, jamais positif
4. Vote au niveau mot (`consensus_vote_words`, nouveau dans `src/tta.py`) : +0.7% mais NON
   significatif (IC95% [-0.0064,+0.0076], P=0.409)
5. Correction orthographique ciblee (mots frequents, distance 1, hors abreviations `^`) :
   **-5.52%, SIGNIFICATIVEMENT NEGATIF** (IC95% [-0.0104,-0.0017])
6-8. TRIDIS, TrOCR, Qwen7B, GRPO comme votants supplementaires : deja confirmes negatifs
   (sections precedentes)

**Diagnostic explicite donne a l'utilisateur** : l'oracle (meilleur choix possible parmi les
hypotheses deja produites) plafonne a ~0.907 -- on est deja a 0.903, tres proche de ce plafond.
Le vote est mathematiquement epuise ; tout gain reel doit venir de la PERCEPTION (meilleure
reconnaissance), pas du decodage. Exemples concrets inspectes (cf. capture d'ecran utilisateur
de vote4_qwen_fulldata_v16.csv) : `County`->`Country` est un cas ou 2/3 CRNN ont le mot correct
mais le poids de Qwen (2.5) l'emporte au niveau caractere -- mecanisme reel mais dont la
correction (vote-mot, poids reduit) ne survit pas au bootstrap (#4 ci-dessus). `Codringtons`,
`accrued`, `tempest` -- mots absents de TOUTES les hypotheses (verrou perceptif, aucun LM ne
peut recuperer un mot jamais vu).

## StackMix NATIF pour Qwen : construit, valide visuellement, lance

Le plus gros levier non tente cette session, motive par le diagnostic ci-dessus. La banque
StackMix existante (`data/stackmix_bank.pkl`) est a 96px (pipeline CRNN) -- inutilisable pour
Qwen qui traite les images a resolution native (mixer du synthetique flou 96px avec du reel net
serait contre-productif).

**Banque native construite** (`scripts/build_stackmix_bank_native.py`) : reprend l'alignement
CTC force deja utilise (memes logits CRNN), mais remet les limites de crop a l'echelle vers
l'image ORIGINALE (scale = largeur_native / largeur_redimensionnee -- mapping lineaire valide
meme sous le plafond MAX_WIDTH). **4098/4098 lignes alignees, 0 echec.** Deux banques separees
(small h<200px : 8494 crops, 81/81 caracteres ; large h>=200px : 6729 crops, 74/81 caracteres)
car le jeu de donnees est bimodal en hauteur de scan -- ne jamais melanger les deux dans une
meme ligne synthetique (hauteurs de glyphe incoherentes sinon).

**Generation** (`scripts/stackmix_generate_native.py`) : hauteur d'ancrage PAR LIGNE (mediane
des crops tires, reste dans la plage native du cluster) plutot qu'une constante 96px globale.
**Inspection visuelle obligatoire (meme discipline que l'incident x-height)** a revele un
probleme reel des le premier essai : coutures de collage tres visibles a resolution native
(bandes de texture/grain differentes, un fondu de 3px etait proportionnellement invisible sur
des crops natifs bien plus larges qu'a 96px). **Corrige avant tout engagement GPU** :
normalisation de LUMINOSITE ET DE CONTRASTE (pas seulement la luminosite comme avant), fondu
proportionnel a la largeur du crop (12%) plutot qu'une constante en pixels. Deuxieme inspection
visuelle : nettement ameliore, leger grain residuel restant (limite intrinseque de coller des
fragments de scans physiquement differents, non totalement eliminable sans fusion Poisson).
3000 lignes generees, 0 echec, repartition 2246 small / 754 large (coherent avec la proportion
reelle du corpus).

**Notebook** (`scripts/build_qwen_stackmix_native_notebook.py` ->
`notebooks/qwen_stackmix_native/`) : test de signal CONSERVATEUR avant tout engagement complet --
repart du checkpoint record (7 epochs, 0.903075), ajoute seulement ~800 lignes StackMix natif
(melange ~16%, sous-echantillonne des 3000 generees) pour une SEULE epoch. Meme discipline que
le round "smooth" : LR reduit (8e-6, valeur naturelle sans plancher artificiel), un seul
warmup+cosine. Verification de chargement StackMix incluse avant tout entrainement (cellule
dediee qui charge et affiche 3 exemples StackMix avant la boucle principale).

**Contrainte de quota** : ce round tourne EN PARALLELE du round "smooth" (meme compte Ibrahim,
Kaggle autorise 2 sessions GPU concurrentes/compte). Quota verifie avant lancement : 14.44h
restantes, smooth round ~7.3h restantes estimees, ce round budgete MAX_WALL_HOURS=5.0h (+ ~1.3h
inference) -- marge ~0.8h, correcte mais serree.

**Incident technique lors de l'upload du dataset** : `kaggle datasets create` avec un chemin
RELATIF (`-p data/stackmix_synth_native`) a plante apres avoir uploade le zip d'images (513MB,
reussi) en echouant sur le petit CSV avec une erreur de chemin Windows malforme
(`.kaggle/uploads\data/stackmix_synth_native_stackmix_train.csv.json` -- melange de separateurs).
**Corrige en repetant la commande avec un chemin ABSOLU** -- reussite complete cette fois.
Nouvelle gotcha Kaggle-Windows a retenir.

**Lance** : `daniokodan/barbados-qwen-stackmix-native`, statut `RUNNING` confirme, aucune erreur
d'attache de dataset (le partage prealable du dataset avec daniokodan a propage sans delai
notable cette fois, contrairement a l'experience precedente de ~50-60min).

**A faire a la fin** : si le signal est positif (loss se comporte sainement, pas de collapse),
regarder le resultat, decoder le test, construire un vote4 variante, soumettre. Si negatif ou
ambigu sur 1 epoch, envisager un round supplementaire avec plus de lignes StackMix avant de
conclure -- pas assez de signal sur 1 seule epoch pour trancher definitivement dans un sens ou
l'autre.

## Resultats des 3 rounds paralleles : l'hypothese "redemarrage a chaud" est REFUTEE

Les deux kernels (smooth + StackMix natif) ont termine avec succes (10 et 8 epochs cumulees).
Logs verifies avant soumission :
- **Smooth** : perte moyenne par epoch DECROIT proprement (0.1244 -> 0.1122 -> 0.1023) --
  comportement sain, design reussi techniquement.
- **StackMix natif** : perte moyenne PLAFONNE bien plus haut (~0.55 contre ~0.10-0.12 habituel)
  -- signal d'alerte a l'entrainement, mais pas de collapse (pas de NaN, legere decroissance
  intra-epoch 0.60->0.55).

**Scores leaderboard reels (le seul juge qui compte)** :

| Variante | Epochs cumulees | Public | vs record (0.903075) |
|---|---|---|---|
| **Record (7 epochs, inchange)** | 7 | **0.903075** | -- |
| Round 2 chaine (rounds courts repetes) | 9 | 0.901609 | -0.0015 |
| **Smooth (1 seul warmup+cosine, LR reduit)** | 10 | **0.900419871** | **-0.0027 -- PIRE que le chaine** |
| StackMix natif (1 epoch, 16% synthetique) | 8 | 0.902799518 | -0.0003 (dans le bruit LB) |

**Conclusion majeure, qui INVALIDE l'hypothese du "mini redemarrage a chaud" proposee plus tot
cette session** : le round smooth, concu specifiquement pour eviter le probleme diagnostique
(reset d'optimiseur/LR a chaque round chaine), fait REELLEMENT PIRE que le chainage naif qu'il
etait cense corriger -- alors meme que sa courbe de perte est objectivement plus saine. La bonne
explication est donc plus simple et moins satisfaisante : **au-dela de 7 epochs, le modele
sur-apprend simplement les 4262 memes lignes vues et revues**, independamment de la qualite du
scheduling. Le nombre d'epochs cumulees (7) est la vraie limite, pas la mecanique d'optimisation.

**Le signal le plus interessant vient de StackMix natif** : SEULE variante a rester quasi au
niveau du record (ecart 0.0003, dans le bruit du leaderboard ~0.005), malgre une perte
d'entrainement 5x plus elevee et un budget d'exposition plus court (1 epoch vs 3). Hypothese la
plus probable : la diversite visuelle NOUVELLE (pas juste plus de repetitions des memes lignes)
agit comme un veritable regularisateur contre le sur-apprentissage confirme ci-dessus sur les
deux autres variantes. C'est la seule piste des trois qui n'a PAS clairement echoue -- candidate
naturelle pour un round suivant (plus de lignes StackMix, ou une exposition legerement plus
longue) si le quota GPU le permet.

**Quota restant apres ces 3 lancements** : compte principal a 0h (refresh 2026-09-19), compte
Ibrahim a 6.62h (meme date de refresh) -- fenetre de temps limitee pour un round supplementaire
avant reinitialisation.

## StackMix natif v2 : plus de diversite (2000 lignes au lieu de 800), lance

Suite au resultat prometteur (ecart 0.0003 du record malgre une perte elevee), dernier round
possible avant reinitialisation du quota (6.62h restantes sur le compte Ibrahim, refresh
2026-09-19). Design : **augmente la DIVERSITE (2000 lignes StackMix au lieu de 800, ~32% du
train), pas le nombre d'epochs** -- coherent avec la conclusion du round precedent (plus
d'epochs sur les MEMES donnees a deja confirme deux fois etre nefaste ; plus de VARIETE pourrait
au contraire continuer a aider). Toujours 1 seule epoch depuis le checkpoint record (7 epochs),
meme LR (8e-6), meme discipline (garde-fou de duree mesure avant engagement).

Projection : ~3.23h entrainement (6262 lignes, extrapole du taux mesure au round 1 :
1.855s/ligne) + ~1.3h inference = ~4.6h, marge confortable sur les 6.62h disponibles.
MAX_WALL_HOURS=5.5.

**Lance** : `daniokodan/barbados-qwen-stackmix-native-v2`, statut `RUNNING` confirme.

## LoRA soup : fusion de poids EXACTE entre les deux meilleurs checkpoints (mecanisme nouveau)

Suite a une question directe de l'utilisateur ("est-ce la meilleure facon de faire ? trouve un
meilleur mecanisme"), constat que le vote texte (vote5_qwen_dual) ne peut jamais depasser le
meilleur des deux textes deja produits -- pas de vrai potentiel de depassement.

**Mecanisme propose et implemente : fusion des POIDS ("model soup", Wortsman et al. 2022).**
Record (7ep, 0.903075) et StackMix natif v1 (8ep, 0.902799518) partagent le MEME ancetre (le
meme adaptateur LoRA a 7 epochs) et ne divergent que d'UNE etape d'entrainement -- condition
ideale pour qu'une moyenne des poids generalise mieux que chaque checkpoint isolement.

**Fusion EXACTE via identite algebrique de matrices par blocs** (`scripts/merge_lora_soup.py`),
sans jamais charger le modele de base 3B :
    delta_i = (alpha/r)*B_i@A_i = 2.0*B_i@A_i  (r=16, alpha=32 pour les deux adaptateurs)
    avg_delta = 0.5*delta_1 + 0.5*delta_2 = B_1@A_1 + B_2@A_2 = [B_1|B_2] @ [A_1;A_2]
Donc B_new=concat([B_1,B_2],dim=1), A_new=concat([A_1,A_2],dim=0), r_new=32, alpha_new=32
(scaling=1.0) reproduit EXACTEMENT la moyenne des deux deltas complets -- pas une approximation.
**Verifie numeriquement** : erreur relative 1.86e-07 sur un module teste (bruit flottant pur).

Adaptateur fusionne (284MB, rang 32) uploade comme dataset Kaggle
(`barbados-qwen-soup-record-stackmix1`), partage avec daniokodan. Notebook d'INFERENCE SEULE
(`scripts/build_qwen_soup_infer_notebook.py` -> `notebooks/qwen_soup_infer/`) -- aucun
entrainement, juste charger l'adaptateur fusionne et decoder Test.csv (~1.3-1.5h GPU, cout
minimal). Smoke-test sur 3 exemples inclus avant l'inference complete.

**Lance** : `daniokodan/barbados-qwen-soup-infer`, statut `RUNNING` confirme, en parallele du
round StackMix natif v2 encore en cours.

## Vote selectif dual-Qwen (complement, pas remplacement du soup)

En parallele du soup, construit aussi un vote a 5 (3 CRNN + les 2 memes Qwen a poids egal
1.25/1.25, `scripts/decode_test_vote5_qwen_dual.py` -> `vote5_qwen_dual_v22.csv`) -- design
selectif (pas un 5e votant faible comme les tentatives precedentes toutes echouees) : les deux
Qwen ensemble ont la meme force dominante que le Qwen seul avant (poids combine 2.5), mais aucun
des deux n'ecrase l'autre seul en cas de desaccord. **Statistique interessante** : les deux Qwen
sont TEXTUELLEMENT identiques sur 70.2% des lignes test (965/1374) -- le vote ne joue un role
que sur les 29.8% restants. 183/1374 lignes (13.3%) different du record actuel. Pret a soumettre
en parallele du soup pour comparer les deux mecanismes (fusion de poids vs vote texte) sur le
meme leaderboard.

## NOUVEAU RECORD : selection par ligne arbitree par les CRNN -- 0.906390779

Suite a une question directe de l'utilisateur ("y a-t-il une autre facon de faire ?"), 3e
mecanisme construit (apres le vote caractere et la fusion de poids) : **selection PAR LIGNE**,
pas un melange. Diagnostic de depart : le vote caractere-par-caractere peut diluer une reponse
correcte en minorite (cas 'County' deja documente). Ici, quand les deux Qwen (record 0.903075,
StackMix natif v1 0.902799518) sont en DESACCORD sur une ligne entiere (29.8% des cas), on ne
les melange PAS -- on choisit le texte COMPLET le plus proche du consensus independant des 3
CRNN (poids egaux, jamais contamine), mesure par distance d'edition globale. Vote final standard
ensuite (3 CRNN + le Qwen choisi, poids 2.5) -- decisif, pas dilue.

`scripts/decode_test_vote_qwen_arbitrated.py` -> `vote4_qwen_arbitrated_v24.csv`. Sur les 1374
lignes test : 965 (70.2%) ou les deux Qwen s'accordent deja, 218 arbitrees en faveur de record,
191 en faveur de StackMix natif v1 (assez equilibre). Differe du record precedent sur 136/1374
lignes (9.9%, contre 183/1374=13.3% pour le vote5_qwen_dual a poids fixe -- coherent avec une
selection plus decisive, moins de "bruit de melange").

**Score public : 0.906390779** -- **NOUVEAU RECORD**, +0.0033 par rapport a l'ancien
(0.903075), premier score au-dessus de 0.906. Confirme que la selection par ligne (texte entier,
arbitree par un signal independant) surpasse a la fois le simple choix d'un seul checkpoint ET
le melange caractere-par-caractere a poids fixe -- la bonne granularite de decision est la LIGNE
COMPLETE, pas le caractere individuel.

**vote4_qwen_arbitrated_v24.csv devient la reference de production.**

## Arbitrage au niveau MOT : ECHEC, confirme que la ligne entiere etait le bon grain de decision

Hypothese testee (raffinement propose apres le succes de l'arbitrage ligne) : sur les lignes
disputees, arbitrer MOT PAR MOT (via `consensus_vote_words`, 3 votants = record + stackmix + le
consensus CRNN en arbitre poids 1.5) plutot que de choisir un texte entier, pour recuperer les
mots individuellement corrects du "perdant" plutot que de le jeter en bloc.

**Resultat : 0.903045889 -- PIRE que l'arbitrage ligne (0.906390779, -0.0033) et meme
legerement pire que le record original a un seul checkpoint (0.903075).** L'hypothese est
REFUTEE : descendre au niveau mot recree le meme probleme que le vote caractere-par-caractere
deja diagnostique (melange de fragments produisant des lignes "franken-texte" incoherentes,
plutot que de vraies ameliorations cumulees). **La LIGNE ENTIERE etait le bon grain de decision,
pas un compromis trop grossier** -- descendre plus fin degrade, exactement comme monter plus
haut (vote a 5 avec un votant supplementaire) degradait deja. Piste fermee.

**vote4_qwen_arbitrated_v24.csv (0.906390779) confirme comme la reference de production.**

## NOUVEAU RECORD (2e) : arbitrage a 3 candidats avec le soup -- 0.906740461

Le modele "soup" (fusion exacte des poids LoRA record+stackmix v1) a ete integre comme 3e
candidat dans l'arbitrage par ligne (`scripts/decode_test_vote_qwen_arbitrated_nway.py` ->
`vote4_qwen_arbitrated_3way_v27.csv`). Sur 1374 lignes : 961 (69.9%) ou les 3 candidats
s'accordent, 214 arbitrees vers record, 189 vers stackmix, seulement **10 vers soup**. Le
resultat final ne differe de l'arbitrage a 2 (v24) que sur 7/1374 lignes (0.5%) -- changement
minimal, risque tres faible.

**Score public : 0.906740461** -- **NOUVEAU RECORD**, +0.00035 par rapport a v24
(0.906390779). Confirme que meme un candidat rarement choisi (10/1374) peut ajouter un signal
reel quand le mecanisme d'arbitrage est fiable -- chaque candidat supplementaire ne peut que
RESCAPER des lignes, jamais en degrader (l'arbitrage ne le choisit que s'il est reellement plus
proche du referent CRNN independant).

**vote4_qwen_arbitrated_3way_v27.csv devient la nouvelle reference de production.**

## Round StackMix natif v2 (2000 lignes, 31.9% synthetique) : termine de justesse, quota epuise

Sauve juste avant l'epuisement complet du quota (0.19h restant au moment du `COMPLETE`) --
8 epochs cumulees. Perte d'entrainement : 1.14 -> 0.92, decroissance monotone propre (plus
haute que v1 ~0.55, coherent avec la proportion synthetique plus elevee), pas de collapse.

**Score solo (vote4, StackMix v2 seul comme Qwen) : 0.902643592** -- legerement PIRE que v1 seul
(0.902799518), mais proche, dans le bruit LB.

## NOUVEAU RECORD (3e) : arbitrage a 4 candidats -- 0.906826424, et diagnostic du plafond

StackMix v2 ajoute comme 4e candidat a l'arbitrage
(`scripts/decode_test_vote_qwen_arbitrated_nway.py` -> `vote4_qwen_arbitrated_4way_v28.csv`).
Sur 1374 lignes : accord unanime tombe a 59.8% (822 lignes, contre 69.9% a 3 candidats -- plus
de candidats = plus de desaccords, attendu). Repartition des arbitrages : record 279, stackmix_v1
176, soup 8, **stackmix_v2 89** -- confirme que StackMix v2 est un candidat genuinement plus
divers que soup (choisi 11x plus souvent), coherent avec l'hypothese (plus de lignes
synthetiques = plus de vraies erreurs differentes, pas juste une moyenne des autres candidats).
Differe du record precedent (v27) sur 50/1374 lignes (3.6%, bien plus que les 7 lignes du passage
a 3 candidats).

**Score public : 0.906826424** -- **NOUVEAU RECORD**, mais gain de seulement +0.000086 par
rapport a v27 (0.906740461) -- **beaucoup plus petit que ce que 89 arbitrages (vs 8 pour soup)
laissait esperer.**

**Diagnostic important** : le fait qu'un candidat choisi 11x plus souvent qu'un autre n'apporte
qu'un gain marginal similaire revele que **le referent (consensus des 3 CRNN) est maintenant le
facteur limitant**, pas la diversite des candidats Qwen. Etre "choisi souvent" par l'arbitrage
ne garantit pas une amelioration proportionnelle si le referent lui-meme a une precision limitee
pour discriminer correctement entre candidats sur ces lignes difficiles -- on approche le
plafond de ce que CE referent peut departager, quelle que soit la quantite de candidats
disponibles. Prochaine piste (si reprise apres refresh quota) : renforcer ou diversifier le
referent lui-meme, pas seulement les candidats Qwen.

**vote4_qwen_arbitrated_4way_v28.csv devient la reference de production (0.906826424).**

**Quota GPU epuise (~0.19h) apres le round StackMix v2 -- refresh prevu 2026-09-19.** Plus
d'entrainement/inference possible avant la remise a zero ; toutes les operations restantes
(decodage, arbitrage, vote) sont CPU-only et ne dependent pas du quota.

## NOUVEAU RECORD (4e) : arbitrage a 7 candidats -- 0.90876902

`vote4_qwen_arbitrated_7way_v29.csv` : arbitrage par ligne (referent = consensus des 3 CRNN) sur
TOUS les candidats Qwen connus : record, stackmix_v1, soup, stackmix_v2, round2, smooth, et
`production` (round7, AVANT l'entrainement integral : val jamais fondu dans le train. [CORRIGE
2026-09-19 : ce n'est PAS un lignage independant. C'est le checkpoint a 4 EPOCHS (round 6, log :
"Resumed adapter: 4 prior epochs"), ANCETRE du record : production (4 ep.) -> pseudolabel (5 ep.,
+1 epoch de pseudo-labels, dit "round 7", parent direct du record) -> record (7 ep., +2 epochs
integrales). Il apporte de la diversite parce qu'il est moins entraine et n'a jamais vu la
validation. NB : il ne s'accorde avec `pseudolabel` que sur 58.5% des lignes test.) Accord unanime : 37.2% (511 lignes). Choix : record 446,
stackmix_v1 152, production 104, stackmix_v2 78, round2 51, smooth 26, soup 6. Differe de v28 sur
137/1374 lignes (10%).

**Score public : 0.90876902 (+0.00194 vs v28 0.906826424)** -- le plus gros gain depuis le premier
arbitrage. Hypothese suggeree (NON demontree) : ce qui compte serait la DIFFERENCE entre candidats plus que
leur nombre (soup, derive de record+v1, n'apportait rien ; l'ajout simultane de production,
round2 et smooth -- des etats anterieurs/differents de la meme trajectoire -- apporte +0.002).
Le gain n'est pas attribuable a un seul de ces trois candidats : ils ont ete ajoutes ensemble.
production seul ~0.887 en LB. Meme des candidats
individuellement mediocres (round2 0.9016, smooth 0.9004) sont utiles en arbitrage.

**Consequence strategique** : produire des candidats de lignages INDEPENDANTS (autres seeds,
autres checkpoints de depart, autres architectures) est plus rentable que raffiner la lignee
record. [Le diagnostic "le referent est le facteur limitant" de cette section et de la section
v28 a ete INFIRME ensuite : v30 (+0.0029) et la validation val (cf. sections suivantes) montrent
que ajouter des candidats differents continue d'aider ; les regles de referent alternatives
(CTC, medoide) ne battent pas la regle actuelle.]

**vote4_qwen_arbitrated_7way_v29.csv (0.90876902) = reference de production.**

## NOUVEAU RECORD (5e) : arbitrage a 11 candidats -- 0.911682805 (v30)

`vote4_qwen_arbitrated_11way_v30.csv` : v29 (7 candidats) + qwen7b, pseudolabel, qwen_old, grpo.
Accord unanime seulement 10.4% (143 lignes). Choix : record 587, qwen7b 181, stackmix_v1 110,
qwen_old 104, production 77, stackmix_v2 55, round2 37, grpo 35, pseudolabel 21, smooth 20,
soup 4. Differe de v29 sur 280/1374 lignes (20.4%).

**Score public : 0.911682805 (+0.00291 vs v29 0.90876902).**

**v31 (v30 + TRIDIS, 12 candidats) : 0.911553952** -- ecart de -0.00013 vs v30, dans le bruit :
TRIDIS (famille TrOCR, choisi 165 fois) n'apporte RIEN de mesurable. Ablation propre.

**Correction d'une inquietude exprimee avant la mesure** : je craignais que des candidats
individuellement faibles (qwen7b 0.865, choisi 181 fois) soient choisis parce que leurs erreurs
ressemblent a celles des CRNN (referent), pas parce qu'ils ont raison, et que 20-27% de lignes
changees degraderait. C'est FAUX : le changement large a AIDE (+0.0029). Le diagnostic
precedent "le referent est le facteur limitant" etait donc trop pessimiste : ajouter des
candidats DIFFERENTS (autre taille de modele, autres etapes d'entrainement, autre recette)
continue de rapporter, meme quand ils sont faibles seuls.

Trajectoire de l'arbitrage : 2 cand. 0.90639 -> 3: 0.90674 -> 4: 0.90683 -> 7: 0.90877 ->
11: 0.91168. Les sauts viennent de la DIVERSITE de nature (Qwen7B, anciens checkpoints), pas des
variantes de la lignee record (soup, stackmix_v2: gains ~0).
**vote4_qwen_arbitrated_11way_v30.csv (0.911682805) = reference de production.**

Lignages independants x1 (seed 7, val tenu a l'ecart, daniokodan) et y1 (seed 11, integral +
1000 StackMix natif, compte principal) lances le 2026-09-19 ~01:29 : candidats supplementaires
pour l'arbitrage (scripts/build_qwen_lineage_notebooks.py, 2 sessions chacun).

## Qwen7B round 2 (1 epoch) : hyperparametres choisis et incident de lancement

Motivation : Qwen7B (2 epochs, val CER 0.0754, LB solo 0.865) est le candidat "faible" le plus
choisi par l'arbitrage (181/1374 dans v30) -- taille de modele differente. Son round 2 avait ete
bloque par le quota. Donnees : IDENTIQUES au round 1 (3621 lignes Train hors val fige et hors 2
BAD_IDS ; val fige 475 non contamine ; ni pseudo-labels ni StackMix). Un seul epoch, demande
explicite de l'utilisateur.

**Hyperparametres, deduits du log du round 1 (pas devines)** :
- Le round 1 avait PLANIFIE 4 epochs (cosine T_max sur 4 epochs, LR pic 1e-4) et s'est arrete a 2
  par garde-fou de duree : le checkpoint a donc ete sauve A MI-COSINE, LR ~5e-5, jamais "refroidi".
- LR de pic du round 2 = 1e-4*0.7^2 = 4.9e-5 (formule inchangee) : reprend presque exactement la
  ou le cosine s'etait arrete (pas de saut de LR), puis recuit vers ~0 sur l'epoch -- premier vrai
  recuit de ce modele. Warmup 50 pas (11% des 452 pas), necessaire car l'etat d'Adam est reinitialise.
- Ordre des donnees different (seed + global_epoch=3). Batch effectif 8, beams=4 : inchanges.
- 1 epoch seulement : la loss d'entrainement passe de 0.84 (fin epoch 1) a ~0.51 (epoch 2) =
  debut de memorisation ; le 3B a montre que trop d'epochs sur les memes lignes degrade.

**PIEGE evite avant lancement** : la cellule de notation finale retombait sur CKPT_DIR (poids
d'ENTREE = round 1) si le quick_val (150 lignes, bruite) n'ameliorait pas -> predictions
identiques au round 1, ~8h de GPU pour un candidat inutile (meme piege que les rounds 3B).
Corrige : on note/decode TOUJOURS `qwen7b_lora_last` (poids finaux du round 2). Inference test
ajoutee dans le meme kernel (`qwen7b_r2_test_preds.csv`). Projection : ~3.6h train + 0.8h val +
2.2h test = ~6.9h.

**Incident** : un push, interrompu par l'utilisateur pour demander des precisions, est parti quand
meme avec l'ancienne config (2 epochs, ancien repli). J'avais affirme a tort "je n'ai rien lance"
sans verifier le statut. Detecte grace a l'erreur "Maximum batch GPU session count of 2 reached"
au re-push. Aucune methode d'annulation dans l'API publique : session arretee a la main par
l'utilisateur (CANCEL_ACKNOWLEDGED), ~20 min de quota perdues, puis version 2 poussee.
Regle : verifier `kernels_status` apres tout push, meme interrompu, avant d'affirmer l'etat.

## Validation des REGLES DE SELECTION de l'arbitrage (val propre, 292 lignes, 7 candidats non contamines)

`scripts/validate_selection_rules.py`. Candidats : production, qwen7b, pseudolabel, qwen_old,
grpo, tridis, trocr. Vote final = 3 CRNN + candidat choisi (w=2.5). Score 0.5*CER+0.5*WER.

| Regle | Score (tout) |
|---|---|
| A referent CRNN (actuelle) | 0.0893 |
| C = A + 0.5*medoide | 0.0895 |
| F vraisemblance CTC | 0.0920 |
| B medoide seul | 0.0960 |
| H = F + 10*B (meilleure sur moitie A) | moitie B : -0.0022 vs A, IC95% [-0.0062,+0.0019], NON signif. |
| D ORACLE (plafond) | 0.0776 |

**Aucune regle ne bat la regle actuelle** : elle reste en production. Le medoide seul est net-
tement pire (l'accord entre systemes refleterait des erreurs COMMUNES, pas la verite).

**Validation independante du mecanisme** : arbitrage a 7 candidats propres = 0.0893 contre 0.1008
pour le vote4 de production seul sur les memes 292 lignes (-11% relatif) -- les gains
leaderboard ne sont pas du bruit. Candidats seuls (texte brut) : pseudolabel 0.1121,
production 0.1139, grpo 0.1153, tridis 0.1387, trocr 0.1399, qwen7b 0.1463, qwen_old 0.1515.
Marge restante : l'oracle (0.0776) est 13% sous la regle actuelle, mais aucune regle testee
n'en capture une part mesurable.

## Val propre : contribution de chaque candidat et poids du vote final (regle actuelle)

`scripts/validate_pool_and_weight.py` (292 lignes, 7 candidats non contamines, referent CRNN).
Retrait d'un candidat a la fois (pool complet = 0.0893) : sans tridis +0.0031, sans trocr
+0.0019, sans pseudolabel +0.0014, sans qwen7b +0.0010, sans qwen_old +0.0004, sans grpo +0.0004,
sans production 0.0000 (pourtant choisi 125x : substituable). Sur val, les architectures DIFFERENTES
(TRIDIS, TrOCR) sont les candidats les plus utiles -- coherent avec l'hypothese diversite. Mais
en LB, TRIDIS dans un pool deja a 11 n'a rien apporte (v31 vs v30) : rendement decroissant.
NB : TrOCR n'a PAS de predictions test (val seulement, checkpoint trocr_best local ~2.4GB) ;
TRIDIS et TrOCR se trompent ensemble sur 88-92% de leurs erreurs -> gain attendu faible.

Poids du candidat choisi dans le vote final : w=1.5/2.0 -> 0.0913 ; w=2.5/3.0 -> 0.0893 ;
w=4/6 -> 0.0917 (= Qwen seul). **2.5 est bien sur un plateau optimal 2.5-3.0 : inchange.**
=> Regle, poids et contenu du pool sont deja bons ; le prochain gain doit venir de NOUVEAUX
candidats (lignages x1/y1, Qwen7B round 2 en cours).

## 2026-09-19 (matin) : sessions 1 des lignages x1/y1 et Qwen7B round 2 termines

(La machine est restee en veille plusieurs heures : les taches de fond locales ont ete tuees et les
sessions 2 n'ont pu etre lancees qu'a 09h47, alors que les sessions 1 etaient finies. Les taches locales
ont ete relancees.)

**x1 s1** (seed 7, val tenu a l'ecart, 3621 lignes) : 3 epochs en 4.74h, loss moyenne 0.959 -> 0.544 -> 0.297.
**y1 s1** (seed 11, integral 4096 + 1000 StackMix natif) : 3 epochs en 6.69h, loss 1.345 -> 0.825 -> 0.504
(plus haute que x1 : les lignes synthetiques sont plus dures a ajuster, deja observe avec StackMix v1/v2).
Sessions 2 (2 epochs + inference, x1 aussi sur la val) poussees a 09h47 sur les deux comptes.

**Qwen7B round 2** (1 epoch, LR de pic 4.9e-5, poids finaux notes : le piege du repli sur le checkpoint
d'entree est bien evite, log "Scoring depuis : .../qwen7b_lora_last") : val CER 0.0775, WER 0.2104,
final **0.1439**, soit un peu PIRE que le round 1 (0.1411). Loss d'entrainement de l'epoch : 0.283
(memorisation a la 3e passe sur les memes 3621 lignes). Ses predictions test different du round 1 sur 53.8%
des lignes. **Apport a l'arbitrage sur val propre (292 lignes) : +0.0002 (pool de base 0.0893 -> 0.0894),
choisi 5 fois sur 292** : indistinguable de zero. On n'en attend pas de record ; `qwen7b_r2` est
enregistre dans le script d'arbitrage (`--extra ...,qwen7b_r2`) et `vote4_qwen_arbitrated_12way_r2_v32.csv`
est en cours de construction pour completude, sans priorite de soumission.
Outil ajoute : `scripts/validate_add_candidate.py` (mesure l'apport d'un candidat sur val propre avant
toute soumission).

## 2026-09-19 : trois pistes d'arbitrage testees sur val propre -- toutes negatives

Toutes sur les 292 lignes propres, 7 candidats non contamines, regle actuelle = 0.0893 (plus bas = mieux).

1. **Referent a plus de CRNN** (`scripts/validate_referee_crnn.py`) : +v9 0.0920 ; +xheight 0.0906 ;
   +v9,+v8 0.0917 ; +v9,+v8,+xheight 0.0923. TOUS pires que 3 CRNN (0.0893) : plus de votants dilue le
   consensus. Meilleur sur la moitie A (+xheight) : gain sur B +0.0002, IC95% [-0.0021,+0.0026], non signif.
2. **A priori de qualite** (`scripts/validate_prior_margin.py`) : candidat par defaut (meilleur seul :
   pseudolabel 0.1121) avec marge m : 0.0926 (m=0.02) -> 0.0945 -> 0.0987 -> 0.1005 (m=0.2) ; penalite
   proportionnelle a l'erreur seule : 0.0913 -> 0.0970. Degradation MONOTONE. Meilleure regle sur A
   (penalite 1.0) : **-0.0084 sur B, IC95% [-0.0133,-0.0039], entierement negatif** (le script imprime
   « non significatif » car il ne teste que le sens positif, mais c'est un dommage confirme).
   Lecon : l'arbitrage marche PARCE QU'il choisit librement, y compris des candidats faibles.
3. **Inventaire de stock** : 13 candidats VLM connus, aucun autre fichier de predictions test VLM en local ;
   les 9 autres fichiers 1374 lignes sont des sorties de CRNN (4-9% d'identite avec record) : inutilisables
   comme candidats (de la meme famille que l'arbitre, ils le gagneraient par construction).

**Reproductibilite** : `vote4_qwen_arbitrated_11way_v30.csv` regenere octet pour octet (sha256 identique,
0 ligne differente) avec `--extra qwen7b,pseudolabel,qwen_old,grpo`.
`vote4_qwen_arbitrated_12way_r2_v32.csv` (v30 + qwen7b_r2) construit : 26/1374 lignes (1.9%) differentes de v30.

## 2026-09-19 : v32 soumis malgre une validation neutre -- lecture ligne a ligne des 26 differences

La validation propre (292 lignes) donnait +0.0002 pour qwen7b_r2, INDISCERNABLE de zero : cet echantillon ne
peut pas resoudre un effet < ~0.001, donc « pas de gain mesurable » ne prouvait pas « pas de gain ».
Lecture des 26 lignes qui different de v30 (sans verite terrain sur le test) : ~8 corrections probables
(« proper ue » -> « use », « aneld things w^tsoever w^ch movr » -> « and things w^tsoever w^th in or »,
« there fore » -> « therefore », « St ... Pkt » -> « Sr ... Kt », « assureded » -> « assured », « gaming » ->
« said », « Ford » -> « Jordan », « and mentioned » -> « so mentioned »), 1 a 3 regressions probables
(« 1691 » -> « 16519an », « allthough » -> « all though », « heires » -> « heirs »), le reste neutre/ambigu.
Gain attendu estime ~+0.0003 (jugement, pas mesure), P(record) ~ 3/4. Le public ne couvre que ~25% du test
(~6 des 26 lignes). Fichier controle : 1374 lignes, IDs = SampleSubmission, aucune ligne vide.

**RESULTAT : v32 = 0.911610708, soit -0.000072 vs v30 (0.911682805) : PAS un record, dans le bruit.**
Mon estimation (+0.0003, P(record) ~ 3/4) etait FAUSSE. La validation propre (+0.0002, indiscernable de zero)
etait, elle, coherente avec le resultat. La « lecon » ecrite ici a l'origine (la lecture qualitative des lignes
serait plus informative que la validation) est RETIREE : 8 « corrections probables » lues a l'oeil n'ont pas
suffi a predire le signe, ma lecture de la casse, de la ponctuation et des graphies d'epoque est peu fiable, et
les regressions (« 16519an ») pesent autant. A retenir : une lecture d'exemples ne remplace pas une mesure,
et l'incertitude d'une estimation de cet ordre depasse largement le gain attendu.

**Saturation du pool** : les deux derniers ajouts d'un 12e candidat donnent -0.00013 (TRIDIS) et -0.00007
(qwen7b_r2), tous deux ~0. Les gains venaient de candidats STRUCTURELLEMENT differents (qwen7b, anciens
checkpoints, pseudolabel, grpo : +0.0029 a eux quatre). Les variantes d'une famille deja presente n'apportent plus.

## 2026-09-19 : re-examen du Qwen7B round 2 et pivot vers le 7B comme JUGE

`scripts/analyze_candidate_oracle.py` (val 475 lignes, 8 candidats non contamines, selecteur PARFAIT) :
oracle du pool 0.0726 contre 0.1128 pour le meilleur candidat seul. Valeur marginale d'oracle de chaque candidat
(perte si retire) : tridis +0.0042, trocr +0.0037, qwen_old +0.0031, pseudolabel +0.0026, qwen7b_r2 +0.0012,
grpo +0.0012, production +0.0013, qwen7b_r1 +0.0010. Qwen7B r1 et r2 ne s'accordent que sur 44.8% des lignes ; leur
oracle a deux (0.1290) bat chacun (0.1411 / 0.1439), mais dans le pool complet r2 est presque redondant (1 seule
ligne ou il est seul exact). **Les candidats d'architecture differente ont le plus de lignes uniques justes, et
pourtant TRIDIS n'a rien rapporte au leaderboard : la valeur existe dans le pool mais l'arbitre (proximite au
consensus CRNN) ne la capte pas -- c'est un probleme de SELECTION.** (Nuance a mon diagnostic anterieur « le
referent n'est pas le facteur limitant » : les regles alternatives testees ont echoue, mais la marge d'oracle reste.)

Piste lancee : le 7B round 1 comme JUGE (signal independant des CRNN) : -log P(texte | image) teacher-forced, meme
gabarit que l'entrainement (`scripts/build_qwen7b_judge_notebook.py`, kernel `barbados-qwen7b-judge`, compte
principal). 9 771 textes distincts a noter (2 694 val, 7 077 test), ~2h de GPU. Validation prevue sur val propre
(`scripts/validate_judge_selection.py`) avant toute soumission. Objectif honnete : 0.92 exigerait -9.4% d'erreur
relative ; realiste 0.913-0.916 si le juge capte une partie de la marge d'oracle.

## 2026-09-19 : confrontation avec le post Zindi « Five things that DON'T work » (17 sept 2026, ~0.906)

Source : post d'un autre participant (non cite en bibliographie : contenu communautaire, non verifiable). Affirmations
confrontees a NOS donnees (`scripts/analyze_error_budget.py`, val propre, candidats non contamines).

**Formule annoncee** : public = 0.5*(1 - mots_modifies_par_ligne/12) + 0.5*(1 - car_modifies_par_ligne/55) (colonnes
WER/CER du classement = MOYENNES D'EDITIONS PAR LIGNE, pas des taux) ; 1 edition de mot = 55/12 = 4.58 editions de
caracteres. NON VERIFIEE de notre cote (il faut lire les colonnes WER/CER de nos lignes de soumission sur Zindi).
Sur notre val propre (292 lignes) : score 0.9121 (formule du post) contre 0.9109 (notre micro-metrique) -- proches.
**Decomposition de NOTRE erreur (formule du post) : mots 0.0661 (75%), caracteres 0.0218 (25%)** ; 1.59 mots et
2.40 caracteres modifies par ligne. Les MOTS dominent l'erreur.

Replications : (1) recasage : casse seule = 12.3% de nos erreurs de mots (post : ~13%) et nos 5 tentatives ont echoue
comme la leur ; (2) reprise du vocabulaire : nous avions -5.5% (post : -0.012) ; (3) sur-transcription : rapport de
longueur du pipeline 0.997, non-probleme ; (4) resolution/grands scans : 25% des lignes = 43-49% des erreurs Qwen
(post : 27% / 42%), CER 2.4-3.1x plus eleve, et le plafond de pixels ne reduit ces scans qu'a 71% de leur taille ;
notre echec x-height (-4.3%) rejoint leur -0.009 en LB => « plus difficiles, pas mal traites » ; (5) balisage : nos
candidats produisent plus de '&' que la verite (rapport 1.09 a 1.50 ; pipeline 1.23) mais l'effet est negligeable.
**NON transferable** : les lignes mal etiquetees. Sur 475 lignes val, 0 ligne au profil « texte fluide sans rapport avec
l'image » ; les 8 pires lignes du pipeline (10 a 21 editions) sont de vraies erreurs de lecture ou des « x x x »
d'illisible. Les 1.5% de lignes les pires ne portent que 8.9% des editions (post : 18%). Pas de plancher de bruit visible.
Bruit d'echantillonnage : le post donne sd 0.0048 sur 820 lignes ; sur nos 292 lignes ~0.008 (non apparie) --
coherent avec notre erreur sur v32 ; les comparaisons appariees (bootstrap) restent valides.

**Budget des erreurs de mots du pipeline (461 modifications, val propre)** : verite hors vocabulaire d'entrainement
28.1% ; les DEUX mots sont du vocabulaire courant 21.4% ; mot insere/supprime (segmentation) 17.7% ; casse seule 12.3% ;
mot predit hors vocabulaire 10.4% ; balisage/ponctuation seuls 10.2%. Correction des espaces seule (fusion de mots
coupes) : +0.0001, inutile. Selection alignee sur la metrique (cout car/55 + mots/12) : 0.9101 contre 0.9121, pas mieux.

**Reservoir MOT : 48.0% des erreurs de mots du pipeline ont le BON mot chez au moins un des 7 candidats VLM (56.9% avec
les 3 CRNN)**. Borne haute grossiere (mot present n'importe ou dans la ligne du candidat) : +0.035 de score, soit ~3x
la marge de l'oracle par LIGNE. Le vote/arbitrage par mot avec le referent CRNN avait echoue (0.9030) : le referent est
un mauvais juge au niveau du mot. Un juge sensible au contexte (7B, voir kernel `barbados-qwen7b-judge`) est le candidat
naturel pour exploiter ce reservoir, et 39% des erreurs de mots (valides confondus + segmentation) sont contextuelles.

## 2026-09-19 : la formule du score est CONFIRMEE (lecture de notre ligne du classement) -- rang 145

Capture du classement (DataMode, ~12h apres la soumission de v30) : **rang 145**, score public 0.911682805,
26 soumissions, colonnes « WER Weighted » = 1.573579801 et « CER Weighted » = 2.5026506.
0.5*(1 - 1.573579801/12) + 0.5*(1 - 2.5026506/55) = 0.91168280587, soit un ecart de 8.7e-10 (le CER affiche est
tronque : la valeur qui reproduit exactement le score est 2.50265069...). **La formule du post Zindi est exacte** ;
elle CORRIGE notre description anterieure de la metrique (« micro-moyennes ») : les colonnes sont des edits par ligne
divisees par les constantes 12 (mots) et 55 (caracteres).

Consequences chiffrees (v30, public) :
- Erreur totale 0.088317 = **mots 0.065566 (74.2%) + caracteres 0.022751 (25.8%)**.
- -0.1 mot modifie/ligne = +0.00417 ; -1 caractere modifie/ligne = +0.00909.
- Sur les 1374 lignes : un mot corrige = +3.0e-5 ; +0.001 = ~33 mots ; ~2162 mots modifies (extrapolation).
- **0.92 = ~274 mots corriges (13% des mots modifies) ; 0.93 = ~604 mots (28%)**, si les caracteres ne bougent pas.
- **Notre val propre est un excellent proxy du public** : val 292 lignes -> 1.586 mots et 2.40 caracteres modifies par
  ligne (erreur 0.0879) contre 1.574 et 2.503 (erreur 0.0883) au classement.
Notre ancienne calibration « public ~ 1 - val_final - 0.0065 » venait de l'ecart entre la micro-metrique et la vraie
formule (constantes 12/55 au lieu des longueurs reelles). A l'avenir : scorer les validations avec la formule exacte
(`scripts/analyze_error_budget.py::lb_score`).

## 2026-09-19 (soir) — Juge 7B et candidat x1 : deux resultats NEGATIFS (mesures)
- Juge 7B round 1 (-log P(texte|image), 9771 textes), val propre 475 lignes : selection seule J1 0.1389 / J2 0.1393
  contre meilleur candidat seul 0.1128 (oracle 0.0726) => PIRE que le meilleur candidat. La REFERENCE a la NLL la
  plus basse sur seulement 69/475 lignes (14.5 %) ; J1 choisit un candidat de distance minimale sur 31.6 %.
- Pipeline complet (292 lignes) : referent actuel 0.0893 ; J1 0.1123 ; J2 0.1112 ; combinaisons A + b*NLL toutes
  >= 0.0907 (aucune ne bat l'arbitre). Meilleure regle choisie sur A : gain sur B -0.0002, IC95% [-0.0040, +0.0040],
  non significatif. Pas de v33.
- Consequence : le juge n'a pas de pouvoir discriminant fiable => le juge par mot (scripts/build_word_judge_inputs.py,
  build_qwen7b_word_judge_notebook.py, validate_word_judge.py, prepares, NON lances) n'est pas justifie tel quel.
- x1 (lignee from scratch, 5 epoques) : texte seul 0.1873 ; ajoute au pool de 7 : 0.0893 -> 0.0893 (+0.0000, choisi
  1 fois). Aucun gain.

## 2026-09-19 (soir) — Diagnostic gratuit : d'ou viennent nos erreurs de caracteres (val propre, 292 lignes)
- 2.40 edits car./ligne pour 1.586 edits mots/ligne => 1.51 edit car. par mot faux (rang 100 du LB : 1.52). Il n'y a
  PAS de probleme de caracteres distinct : les erreurs de caracteres sont des quasi-mots (1 a 2 lettres).
- Types : substitutions 44 %, suppressions 32 %, insertions 24 %. Espaces 12.6 % des edits (48 suppressions, 34
  insertions). Casse seule : 2.40 -> 2.11 car./ligne si insensible a la casse (12 %). '-' supprime : 19 edits (2.7 %).
- Concentration : pires 5 % des lignes = 23 % des edits ; pires 25 % = 64 %. Marqueurs illisibles : 2 lignes, 25 edits
  (3.6 %). Pas de queue de lignes aberrantes a ecarter. Longueur pred/ref 0.997 (pas de sur/sous-transcription).
- Conclusion : aucun gain gratuit identifie (espaces + '-' + casse plafonnent a quelques 1e-3 et les corrections de
  casse ont deja echoue). Le levier restant est la precision de lecture lettre a lettre (perception).

## 2026-09-19 (nuit) — Test de perception A/B (critere fixe AVANT le lancement)
- v33 (v30 + y1) = 0.912080291 (+0.000397), nouveau record.
- A/B : x1v-s2 (compte daniokodan) = reprise du checkpoint x1-s1, seed 7, 2 epochs, meme LR, meme val (475) que le
  controle x1-s2 (texte seul 0.1873, plus bas = mieux). Difference : LoRA sur la tour vision + grands scans (h>=200) x2
  a taille d'epoch constante. Builder : scripts/build_qwen_vision_ab.py. Budget : 1 session, <= 8 h GPU.
- SUCCES = score val texte seul <= 0.1773 (gain >= 0.010) ET amelioration sur les grands scans. Sinon : la piste
  perception par LoRA vision est ABANDONNEE et nous arretons de depenser du GPU sur ce levier.

## 2026-09-20 — REGLE ZINDI (clarification staff) : licences commerciales obligatoires  [BLOQUANT]
- Regles : (1) donnees de la competition SEULEMENT pour entrainer/affiner/pseudo-etiqueter ; (2) modeles de base publics
  autorises SEULEMENT si la licence permet a l'hote d'utiliser, modifier, reproduire et deployer la solution, y compris
  commercialement (recherche/academique/non-commercial INTERDITS) ; (3) poids et code d'inference fournis, reproductibles.
- Qwen2.5-VL-3B-Instruct = licence Qwen RESEARCH (non commercial) => INTERDIT. Toute la lignee 3B (record, stackmix,
  soup, round2, smooth, production, pseudolabel, qwen_old, grpo, x1, y1, v30, v33) et CHURRO-3B (meme licence, en plus
  entraine sur donnees externes) sont concernes. Qwen2.5-VL-7B-Instruct = Apache 2.0 (verifie sur la fiche HF) => OK.
- A verifier : licences CRNN/StackMix (code propre ?), TrOCR-large-handwritten, TRIDIS, TrOCR test preds inexistants.
- 2026-09-20 : multicentury-htr-model (Kansallisarkisto, TrOCR fine-tune, Apache 2.0, conforme) ZERO-SHOT sur val 475 :
  brut CER 0.275 / WER 0.720 / score 0.497 (CLAHE 0.502) vs meilleur candidat seul 0.1128. Lit l'ecriture (« Charles »,
  « Socond ») mais sortie suedoise/finnoise, '&' non supporte (caractere invalide), lignes tronquees. Fine-tuning a evaluer.

## 2026-09-20 — Pipeline conforme + test Qwen3-VL-4B (critere fixe avant lancement)
- v34 (conforme : 3 CRNN + 7B r1,r2 + TRIDIS + TrOCR) = 0.903464305 (val attendait ~0.906). Base de reference conforme.
- Scores bruts val 475 (0.5CER+0.5WER, plus bas = mieux) : pseudolabel(3B) 0.1165, grpo 0.1138, 7B r1 0.1411, 7B r2 0.1439,
  TRIDIS 0.1381, TrOCR 0.1351, x1 (3B, from scratch 5 ep) 0.1819.
- Test : Qwen3-VL-4B-Instruct (Apache 2.0, fiche HF), recette lignee, from scratch, 2 epochs, seed 7, val 475 tenu a l'ecart
  (scripts/build_qwen3vl_test.py). SUCCES = score brut <= 0.18 apres 2 epochs (bat x1 apres 5). Sinon : recette complete 7B.
- 2026-09-20 RESULTAT Qwen3-VL-4B (Apache 2.0), recette lignee, 2 epochs seulement : val 475 CER 0.0919 WER 0.2396 brut 0.1658
  (critere <= 0.18 ATTEINT ; x1 3B 5 epochs 0.1819 ; 7B r1 0.1411). Cout reel : 0.70 h/epoch (~1.4 h pour 2 epochs). Test : 50 lignes seulement.
- 2026-09-20 Qwen3-VL-4B session 2 (3 epochs de plus, cumul 5) : val brut 0.1909 (CER 0.1113, WER 0.2704) = PIRE que apres 2 epochs
  (0.1658). Meme motif que round2/smooth/x1 : plus d'epochs sur les memes 3621 lignes degrade. Le gain du 3B (0.1458 -> 0.1165)
  venait des PSEUDO-ETIQUETTES du test (donnees de la competition, autorisees) + StackMix, pas des epochs.
- 2026-09-20 Qwen3-VL-4B ENTRAINEMENT COMPLET (4 ep, un cosinus, StackMix 1500, meilleure epoch par quick-val 150) : quick-val CER
  0.0878/0.0752/0.0719/0.0846 -> meilleure = epoch 3 ; val 475 CER 0.0858 WER 0.2277 brut 0.1568 (critere <= 0.13 NON atteint ;
  2 ep : 0.1658). Pool conforme val : pool4 0.9064 ; +q3vl(2ep) 0.9064 (LB reel v35 = 0.904680, +0.0012) ; +q3full 0.9064 ; +les deux 0.9060.
  La val (292 lignes) ne discrimine pas ces ajouts ; seul le classement le fait.
- v35 (pool4 + q3vl 2ep) = 0.904680233, meilleur conforme.
- 2026-09-20 RERANKER APPRIS (GBR profondeur 2, 60 arbres, 5 graines, features : distances au consensus CRNN/aux autres candidats/aux 3 CRNN, longueur, source ; cible = perte formule LB) :
  CV 8 plis sur 292 lignes val : regle actuelle 0.9060 -> Ridge 0.9086 -> GBR 0.9098 (plafond 0.9210). v37 = 0.908134208 sur le LB (+0.003454 vs v35).
  Premiere amelioration de SELECTION confirmee par le classement. Le gain de la CV s'est transfere. Piste : plus de candidats + features + plus de lignes val pour l'entrainement.
- 2026-09-21 Leviers CPU du reranker, TOUS NEGATIFS ou sous le seuil (+0.002) : (1) CRNN supplementaires (v9,v8,xheight) comme CANDIDATS :
  0.9098 -> 0.9064-0.9086 (pire) ; (2) +3 CRNN comme arbitres (distances) : 0.9092 -> 0.9106 ; (3) courbe d'apprentissage : 63 lignes 0.9072,
  255 lignes 0.9090 (~+0.0009 par doublement => 475 lignes propres ~ +0.001) ; (4) features de vraisemblance CTC (logits val des 6 CRNN) :
  distances seules 0.9098, +CTC 3 CRNN 0.9104, +CTC 6 CRNN 0.9108, CTC seule 0.9093 (redondant avec les distances).
  Conclusion : le signal de selection derive des CRNN est SATURE vers 0.910 (plafond parfait 0.921). Toute nouvelle marge doit venir
  d'INFORMATION NOUVELLE : nouveaux lecteurs independants (GPU) ou adaptation au test (distillation).

## 2026-09-21 - Fine-tuning multicentury (TrOCR historique, Apache 2.0) lance (critere fixe AVANT lancement)
- scripts/build_multicentury_finetune.py : 3621 lignes train, val 475 a lecart, image brute 192x1024, fp32 + checkpointing, LR 3e-5, batch 4x2, max 8 epochs,
  meilleure epoch par quick-val glouton 150 lignes (patience 2), inference val + test (beam 4). Compte daniokodan.
- SUCCES = score brut val <= 0.125 (TrOCR-large 0.1351, TRIDIS 0.1381). Sinon : candidat de diversite seulement, pas dinvestissement supplementaire.
- 2026-09-21 v38 (7 candidats dont multicentury fine-tune, val brut 0.1133, CV reranker 0.9138) = 0.911137737 (+0.003004 vs v37 0.908134). Multicentury = meilleur lecteur conforme ; quick-val encore en baisse a la derniere epoch (8) : plus dentrainement / autres graines prometteurs.

## 2026-09-21 — Multicentury RUN 2 : configuration verifiee avant lancement
Verifications faites (localement, tokenizer + configs HF ; journal du run 1) :
- Tokenizer = RobertaTokenizer BPE 50265 : 0 jeton inconnu, aller-retour texte->jetons->texte EXACT sur 4098/4098 cibles (avec ou sans clean_up_tokenization_spaces),
  longueur max 35 jetons (limite 96 / generation 100) ; config racine decoder_start 0, pad 1, eos 2 = reglages du notebook ; processor 192x1024, mean/std 0.5.
- Val identique (475, assert), 3621 train, 0 StackMix (une seule variable), image brute, fp32 + checkpointing (5.5 Go max), sorties de test saines (0 vide, longueur moy 62.3 = train).
- DEFAUT DECOUVERT : generation_config du modele impose no_repeat_ngram_size=3 et length_penalty=2 ; 71/4098 cibles repetent un triplet de jetons. Run 2 les tranche sur val[150:350] (4 combinaisons).
- DEFAUT DE DUREE : 0.80 h/epoch (pas 0.5) => 14 epochs = 11.3 h > limite 12 h de session. Run 2 : 10 epochs (8.1 h) + grille + inference ~ 9.6 h.
- Corrections : gradient zero_grad en debut d'epoch (905 lots impairs avec ACC=2), poids sauvegardes (mc2_best_fp16.pt), sorties mc2_* (pas d'ecrasement du run 1), seed 11.
- Choix inchange : selection de la meilleure epoch et grille sur des tranches DIFFERENTES du val (0:150 / 150:350) ; le score final val 475 reste optimiste de ~0.001 (meme val pour le reranker).
- SUCCES run 2 = score brut val <= 0.110 (run 1 : 0.1133). Sinon : candidat de diversite (independant, autre graine) pour le reranker, valeur mesuree en CV.
- 2026-09-21 v39 (reranker + CTC 6 CRNN) = 0.911232116 (+0.000094 vs v38 0.911138) : dans le bruit. Signal de selection derive des CRNN SATURE (CV +0.0012 -> LB +0.0001). Prochain progres : nouveaux lecteurs (multicentury run 2 en cours sur le compte arthurawi).
- 2026-09-22 v40 (v38 + multicentury run 2, 8 candidats) = 0.912108654 (+0.000971 vs v38). Run 2 lui-meme = pas mieux seul (0.1134 vs 0.1133) mais DIVERSE (autre graine) donc utile au reranker (CV +0.0020, LB +0.001).

## 2026-09-22 -- SmolVLM2-2.2B lance (compte Arthur) : critere fixe AVANT lancement
- Alternative a InternVL3-2B retenue apres verification : la fiche HF InternVL3-2B-hf mentionne une "licence Qwen" ambigue pour son
  backbone (meme si Qwen2.5-1.5B lui-meme est verifie Apache-2.0), donc ECARTE par prudence sur demande explicite.
- SmolVLM2-2.2B-Instruct (HuggingFaceTB) : chaine de licence Apache-2.0 SANS AUCUNE reference Qwen (vision SigLip + LLM SmolLM2,
  les deux publies par HF), verifie via model_info().card_data et base_model chain.
- Verifications techniques faites avant lancement : tokenizer aller-retour exact (4098/4098), decoupage en tuiles ACTIF par
  defaut (contrairement a InternVL, pas de carre ecrase - verifie sur image synthetique 16:1), prefixe invite/texte complet
  identique caractere pres (masquage des etiquettes), labels acceptes directement par forward(), pad_token_id (128002) hors
  vocabulaire declare corrige explicitement.
- N_STACKMIX=0 pour ce run (dataset stackmix-native non partage avec le compte Arthur) : donnees reelles seules (3621 lignes),
  variable isolee. LoRA r=16/alpha=32, LM seulement (vision gelee), meilleure epoch par quick-val (150 lignes, patience 3),
  grille de decodage choisie sur val[150:350], poids sauvegardes. Budget 8.0h entrainement + decodage, session <=12h.
- SUCCES = score brut val <= 0.13 (a battre : 7B r1 0.1411 ; comparer a multicentury 0.1133-0.1134). Script :
  scripts/build_smolvlm2_finetune.py.
- 2026-09-22 v41 (reranker reentraine, 8 candidats + CTC, 150 arbres) = 0.911659566, PIRE que v40 (0.912109, -0.000449) alors que la CV predisait +0.0009.
  Le rapport CV->LB casse ici (jusque-la environ moitie du gain CV se retrouvait sur LB, jamais un signe inversé). Retour a v40 comme
  meilleure configuration connue -- le reentrainement du reranker sur ce pool est SUSPENDU (2 essais, 1 negatif/bruit ambigu, 1 net negatif).

## 2026-09-23 -- SmolVLM2 run 1 : ERREUR DE MA PART (bfloat16 sur T4), corrigee
- Smoke-test du run 1 : 7.37s/ligne -> 7.42h/epoch (~10x plus lent que multicentury 0.80h/epoch et Qwen3-VL-4B 0.70h/epoch sur le
  MEME GPU T4). Cause identifiee : modele charge en torch.bfloat16 ; le T4 (Turing, capacite de calcul 7.5) na PAS dacceleration
  materielle bf16 (arrivee avec Ampere, capacite 8.0+) -- contrairement a tous nos autres scripts (Qwen, multicentury) qui
  utilisent deja float16 pour cette raison precise. Erreur de ma part, jamais verifiee contre le materiel avant ce lancement.
- Correction : torch.bfloat16 -> torch.float16 partout (chargement du modele x2, cast des pixel_values). Gain attendu ~10x.
- Ajout dun garde-fou manquant : MAX_TRAIN_H netait verifie quAPRES une epoque complete, jamais pendant -- avec le bogue bf16,
  une seule epoque (7.4h) aurait pu deborder la limite de session Kaggle (12h) avant meme la premiere quick-val. Verification
  ajoutee A LINTERIEUR de la boucle dentrainement, avec quick-val + sauvegarde sur une epoque partielle si necessaire.
- Run 1 abandonne (perte encore a 2.08 apres 3200/3621 lignes de la 1ere epoque -- tres sous-entraine, naurait pas atteint le
  critere 0.13). Run 2 (corrige) pousse sur le compte Arthur.

## 2026-09-23 -- v42 : PREMIER GAIN mesure au niveau du MOT (reranker CTC local)
- CV sur 292 lignes propres : base 0.91831 -> reranker de mot (CTC + vote, marge 0.4) 0.92233 (+0.00402), plafond oracle 0.95193 (+0.03362, seulement 12% capte).
- LB : v42 = 0.913540407, +0.001432 vs v40 (0.912109, meilleur record precedent) ; +0.001881 vs v41 (base directe, 0.911660). Rapport CV->LB coherent avec lhistorique (~40-45% du gain CV se retrouve sur LB).
- Piste ouverte : le plafond oracle (+0.0336) reste tres loin devant (~88% inexploite). Ameliorations possibles non testees : etendre aux 6 CRNN (CRALL) pour la CTC, gerer les insertions/suppressions (segmentation, ~18% des erreurs de mots, actuellement ignorees), plus de lignes dentrainement pour le classifieur.
- 2026-09-23 v43 (reranker de mot v2 : sub+ins, etiquetage corrige, 6 CRNN) = 0.915446247, MEILLEUR SCORE, +0.001906 vs v42 (+0.003337 vs v40). CV predisait +0.0037 (proche de mais inferieur au +0.0040 de v42 aux etiquettes bogueuses) -- le LB confirme que la version corrigee est REELLEMENT meilleure malgre une CV ambigue/comparable. Lecon : ne pas se fier uniquement a un ecart CV mince (~0.0003) pour trancher entre deux formulations honnetes ; le LB a tranche en faveur de la version techniquement correcte (etiquetage juste + 6 CRNN + insertions).

## 2026-09-23 : CPU-only rerank experiments (all measured, none kept)

- Cost of dropping candidate `mc` (weights missing): line stage 0.91698 -> 0.91442 (-0.0026); after the word reranker 0.92207 -> 0.92038 (-0.0017 CV, about -0.0007..-0.0009 LB expected). Decision: drop `mc` rather than spend ~10 GPU h on a re-run.
- No-harm audit of v43d: the word reranker changes 3.0% of the 166 confident (pseudo-label) test lines vs 16.1% of the other lines. Sane.
- Error anatomy (292 clean lines, approximate base): words = 76% of the loss; pure segmentation errors = 4.7% of word edits (dedicated split/merge model not worthwhile); the right word is already in the source pool for 64% of wrong substitutions but the reranker captures ~9% of that oracle (discrimination is the bottleneck, not coverage); 43% of right words are out of the train vocabulary; in-vocab edit-1 neighbours add only 9% new coverage.
- v44 (scratchpad_v44_cv.py, 8 folds x 3 seeds): bagging of 5 word classifiers, and a label-free cross-line agreement feature (val+test words on which all sources agree), alone or together: 0.92190-0.92218 vs 0.92206 for the v43d config. No gain (noise level +-0.0003). Code kept in word_reranker_lib.py (USE_AGREE, Bag), off by default.
- Determinism: option lists were sets of strings (order depended on PYTHONHASHSEED). Sorted since v43d (LB 0.915273264, within noise of v43 0.915446247).
- TrOCR-large likelihood pilot (CPU, 60 clean val lines, scratchpad_trocr_pilot.py, ~6.6 s/line): within-line Spearman with true loss +0.41 (mean NLL) / +0.40 (sum NLL) vs +0.77 for the 6-CRNN CTC likelihood; argmin pick loss 0.305 / 0.289 vs 0.191 for CTC (random 0.288, best single mc2 0.252, oracle 0.142). Cross-model VLM/TrOCR likelihood is NOT a useful reranker feature; full run (~5 h) cancelled. Consistent with the earlier 7B NLL judge failure. The CRNN CTC likelihood is the strongest selector we have.

## 2026-09-24 : pseudo-label A/B on the CRNN (h96, frozen val, StackMix and x-height OFF)
- Control (train 3621 lines) vs P60 (+822 test pseudo-lines from v43d, top 60% by calibrated confidence; label noise measured on val: 1.7% char / 7.6% word). Same seed and recipe, 55 epochs each (P60 1.47 h, control 1.21 h on a T4).
- Val, LM decoding (alpha 0.8, beta 0), public-form score: control 0.87688, P60 0.88366 (+0.00677; paired bootstrap over 475 val lines 95% CI [+0.0015, +0.0119], P(P60 better) 0.995). Greedy val CER 0.0795 -> 0.0717, WER 0.3004 -> 0.2697. v13 (untraced recipe) 0.88427, xheight 0.87932.
- P60 as a 7th CTC voice in both rerankers: no gain (line 0.91694 vs 0.91698, word stage 0.92181 vs 0.92207).
- CONTAMINATION TRAP: on the 822 pseudo-labeled test lines P60's greedy output is 0.35% CER away from v43d (control: 3.71%), i.e. it reproduces its labels; on the other 552 test lines 9.88% (control 10.65%). P60/any pseudo-trained model cannot be used as independent evidence on the lines it was trained on. Val cannot detect this. Required design for the next step: cross-fitted pseudo-labeling (split test in halves A/B; model A trained on train+pseudo(A) scores only B and val; model B the reverse).
- StackMix bank was built from the FULL Train.csv (includes frozen-val ink) -> leaks into val estimates; the archived h96 script used an older split (not the frozen val).

## 2026-09-24 : cross-validated tuning of the rerankers (scratchpad_tune.py; search seeds 0-2, confirmation on fresh seeds 10-14)
- Line reranker: 40 random GBR configs + baseline. Best tuned (100 trees, lr 0.08, subsample 1.0, half the features): fresh 0.91713 vs baseline 0.91688 (+0.00025). Top-5 all within 0.0005 of each other. Not adopted (bar +0.0005).
- Vote weights (35 combos of CRNN weights and chosen-candidate weight): best [0.5,1,1,2.5] / [1,1.5,1,3.0] fresh 0.91706 vs [1,1,1,2.5] 0.91688 (+0.0002). Not adopted.
- Word reranker: 24 random GBC configs x margin grid. Best on search seeds 0.92271 (margins 0/0), on fresh seeds 0.92201 (winner's curse ~ -0.0007). Best confirmed: 200 trees, depth 2, lr 0.1, subsample 0.6, leaf 10, margins 0/0.1: fresh 0.92227 vs baseline 0.92195 (+0.00032). Not adopted. Baseline margin 0.05 confirmed.
- Combined best-case gain ~ +0.0006 CV (~ +0.0003 LB expected), below the LB noise of a rebuild (v43 vs v43d: -0.00017). Conclusion: the rerankers are at their optimum for this data; hyperparameters and weights are not a lever.

## 2026-09-25 : a different architecture as CTC voice = first big LB step since v43
- Research (Kiessling, arXiv 2609.20064): PP-OCRv6 (LCNetV4 + LightSVTR + CTC, recurrence-free), Apache-2.0 pretrained weights on Zenodo (small 3.2M / medium 15.9M params, 6.2M-line multilingual handwritten+printed pretraining). Loaded through kraken 7.1.1 (isolated venv C:/kv; Windows needs a short path). All 81 of our characters map to one label each -> logits sliced to our 82-class layout (scripts/extract_ppocr_logits.py), pad 0 for the zero-shot run.
- Zero-shot medium greedy CER 0.104 on 20 val lines (small 0.132); as a candidate selector on the 292 clean val lines: within-line Spearman +0.669, argmin-pick loss 0.1872 (6-CRNN mean +0.709 / 0.1766; mix 0.1755); correlation with CRNN scores 0.78.
- LB: cand_P (v43 pipeline + this zero-shot model as 7th CTC voice) = 0.917683182 vs v43 0.915446 (+0.0022) -- far above the CV/val prediction (~+0.0005); cand_T (CV-tuned rerankers) = 0.915800424 (+0.0004).
- Conclusion: an architecturally different CTC reader is worth much more than more BiLSTM CRNNs. Fine-tuning it on the 3621 train lines (notebooks/ppocr_ft, scripts/build_ppocr_finetune_notebook.py, kraken `ketos train --arch ppocrv6`) is the highest-value next step.
- Local CPU fine-tuning is not practical here (medium segfaults on Windows, small ~6 s/line); torch.compile needs TORCHDYNAMO_DISABLE=1 without a C++ compiler.
- Lesson: never chain heavy CPU jobs in parallel on this 8 GB machine (OOM killed an extraction); never launch background jobs with a nested & inside a tool call.
- 2026-09-25 LB results: cand_PT (zero-shot PP-OCRv6 voice + tuned rerankers) = 0.918382515 (NEW BEST; P 0.917683 + tuned +0.0007); cand_N (v43 without mc, 7 candidates, reproducible) = 0.915203070, only -0.00024 vs v43 (CV had predicted -0.0017): mc is NOT needed, no re-run. Reference package = N+P+T (no mc, PP-OCRv6 voice, tuned rerankers). Next: fine-tune PP-OCRv6 medium (Kaggle run 1 launched 2026-09-25 on arthurawi/barbados-pp-ocrv6-fine-tune-run-1; resumable, 3.5 h budget guard; state/resume.ckpt + run_config.json).
- 2026-09-25 LB: cand_NPT (no mc + zero-shot PP-OCRv6 voice + tuned rerankers) = 0.919035412 = NEW BEST and fully reproducible (no missing weights). Removing mc alone cost -0.0002, but removing it with the PP-OCRv6 voice present GAINED +0.0007 vs PT (0.918383): mc is redundant once a different-architecture voice exists. Cross-validation (predicted -0.0017 for dropping mc) is a poor guide here; the LB is the arbiter. Progress today: 0.915446 -> 0.919035 (+0.0036) with no GPU.
- 2026-09-25 PP-OCRv6 medium fine-tuned on the 3621 train lines with kraken (Kaggle T4, arthurawi/barbados-pp-ocrv6-fine-tune-run-1): 8 of 16 epochs (cosine schedule of 16, AdamW lr 2e-4, batch 8x2 fp16 after the 16-batch probe failed, max_width 3072, augment), 1.04 h total, 0.096 s/line. Greedy on the frozen val (475): CER 0.0639 / WER 0.2475 (CRNN P60 0.0717/0.2697, control 0.0795/0.3004, zero-shot ~0.104). NOTE: the run record's val_metric 0.9563 is not 1-CER.
- LB: cand_F2 (NPT + fine-tuned voice next to the zero-shot one) = 0.919601706 (NEW BEST, +0.00057 vs NPT 0.919035). Smaller than the zero-shot voice's +0.0022: same-family voices show diminishing returns (partly redundant). Run 2 (epochs 9-16, resume) launched as arthurawi/barbados-pp-ocrv6-fine-tune-run-2.
- 2026-09-25 LB: cand_F1 (fine-tuned PP-OCRv6 voice REPLACING the zero-shot one) = 0.918716656 < NPT 0.919035 (zero-shot only) < F2 0.919602 (both). The zero-shot voice alone is worth more than the fine-tuned one alone although the latter reads far better: a voice's value is its INDEPENDENCE from our other models (all trained on the same 3621 lines); the never-adapted model is the most independent. Both together are complementary. Implication: prefer additional voices that never saw our data (other pretrained generalist recognizers, PP-OCRv6 small zero-shot) over more fine-tunes of the same model.
- 2026-09-25 LB: cand_F3 (F2 + LM-decoded text of the fine-tuned PP-OCRv6 as an 8th reranker candidate) = 0.918538 < F2 0.919602 (-0.0011), although the line reranker picked it on 354/1374 lines and it is our best single text reader on val (4.94% char err). Likely causes: double counting (the same model already acts as a CTC voice, and its own text is always the most likely under its own likelihood), and val-side optimism (epoch and LM weight tuned on the val lines the rerankers train on). Use the model as a VOICE, not as a candidate. F4 (same recipe on run 2) stopped, not worth finishing.

## 2026-09-25 : data cleaning / preprocessing inspection (CPU only; nothing actionable found)
- Leaderboard snapshot (screen recording, 16:06): 1 Brainiac 0.935147 (W 1.167, C 1.786), 2 PHs 0.933949, 3 wahaym 0.933120, 4 Kiera 0.932682, 15-17 ~0.9308-0.9313; us (F2 0.919602) rank 102. Top-3 needs +0.0135; leaders make ~20% fewer word AND char edits. Public score = a portion of the test set; reveal 2026-10-05.
- Labels: 81-char alphabet; frequent symbols ^ (872), & (756), ~ (134); 98 lines have leading/trailing spaces, 55 double spaces. Noise floor: only 15 formulaic duplicate groups (1% of lines), 67% of them transcribed differently, mostly CASE only. `x` placeholders in 16/4098 lines only.
- val vs test: near-duplicates of train (pred within 0.15 edit distance): val 0.8%, test 4.1% -> retrieval "snapping" worth <= ~+0.001, not built. Image statistics train/val/test identical (KS p>0.6): no covariate shift.
- Error taxonomy (fine-tuned PP-OCRv6 LM decode, 475 val lines, 892 word edits): other word substitution 36%, 1-char letter error 21%, missing/extra word 19%, CASE-only 14%, punctuation/symbol-only 10%. Case+punct = 24% of word edits (worth up to ~0.015 if fixable), symbols = 15% of char edits. The right form is present in the pool for 75%/82% of such errors of a SINGLE reader, but a majority-vote rule on the production base gains at most +0.0005 (coin flip): case/punctuation = annotation-convention floor (5 earlier failed attempts + this one).
- Loss concentration: worst 10% of val lines = 32% of loss, 29% of lines perfect, 29% with exactly one word error. Loss correlates with image height (Q3/Q4 tall images carry ~68% of val loss) and short lines.
- Zero-shot label-error scan of all 4098 labelled lines (independent model): mean CER 0.124; only 16 lines (0.39%) with CER >= 0.6 (6 are tall unreadable images); the two known bad IDs are among them. Label cleaning would touch ~10 lines: not worth a retrain. Zero-shot CER by height quintile 0.102 / 0.097 / 0.101 / 0.144 / 0.180; lines with h>250 = 24% of data, 32% of zero-shot char errors.
- Tall images are large, stained multi-line crops (neighbour ascenders, bleed-through). Ink-band crop: 0.1724 -> 0.1689 (tall), no change on short. Vertical-window selection: full image CER 0.1813 vs ORACLE best-of-5 windows 0.1997 (worse) -> no headroom; the target line is usually centred.
- Zero-shot PP-OCRv6 preprocessing (80 val lines, greedy CER): baseline pad0/h96 0.1188 is the best; pad16 0.151, equalize 0.189, h128 0.162, autocontrast 0.125, ink-band 0.115 (within noise).
- Ablation (line stage): dropping any single CTC voice or candidate moves the score by <= +0.0006 (noise); dropping a CRNN TEXT voter looked like +0.002 but that was the val-optimistic ppft_lm candidate; on the F2 candidate set dropping voters costs -0.001..-0.0026 and a higher candidate weight costs -0.0012. The vote [1,1,1,2.5] is right.
- McCATMuS (CC-BY 4.0, kraken 4.3 model, needs pad 0): zero-shot CER ~0.35 and its likelihood makes the candidate selection WORSE (Spearman 0.46; mix pick loss 0.1878 vs 0.1809): dropped. PP-OCRv6 small zero-shot is 0.88-correlated with medium: no gain expected (F6 built, not needed).
- 2026-09-25/26 LB: F5 (run 2 voice) 0.919433 (-0.0002 vs F2, noise); F6 (+ PP small zero-shot voice) 0.918277 (-0.0013); F7 (run 2 voice with padding 0) 0.918783 (-0.0006 vs F5). Greedy CER is NOT a valid proxy for a voice's value: pad 0 lowers greedy CER ~10% but worsens the voice; the training-time padding (16) suits the likelihood ranking. Conclusion: the PP-OCRv6 route is saturated at ~0.9196 (F2). Same-family variations: zero-shot medium (+0.0022), fine-tuned (+0.0006), small (-0.0013), 2nd view h112 (redundant, r=0.96), text candidate (-0.0011), interpolation/soups/AdaBN (no gain). Further gains need NEW independent information (other reader families, more reranker data via K-fold, an LM prior), not more PP-OCRv6 variants.
- 2026-09-27 LB: word-level majority-vote ENSEMBLES of scored submissions (scripts/build_submission_ensembles.py): B top5 (F2,F5,NPT,F7,F1) = 0.919850410 NEW BEST (+0.00025); A top3 0.919443; D all8 score-weighted 0.919234; C all8 0.919082. Adding good voters helps (+0.0004 from 3 to 5), adding weak ones (F3,F6,PT) hurts (-0.0007..-0.0009). Next: build more GOOD, decorrelated pipeline variants (leave-one-out of neutral components, other reranker seeds) and vote among the best.
- 2026-09-27: G1 (F2 minus q3full candidate) and G2 (F2 minus v8 CTC voice), leave-one-out "decorrelated voter" attempt, scored via ensembles E (top5+G1+G2 = 0.919003, -0.00085 vs B) and F (top3+G1+G2 = 0.919210, -0.00023 vs A). BOTH HURT: q3full and v8 are real contributors, not redundant, so removing either to manufacture a "diverse" voter just makes a worse voter. G1/G2 not submitted alone (no reason to expect them individually competitive). Conclusion: leave-one-out of an already-tuned F2 pipeline is NOT a source of good decorrelated voters -- abandon this generation strategy. Real diversity needs a genuinely different reader (Florence-2 LoRA fine-tune, launched same day on Kaggle GPU, gate at epoch-1 CER<=0.30) or MacBERTh, which was ALSO tested and rejected: plugging its per-token PLL into the real trained line GBR (not the crude probe selector) gave +0.00019 +/- 0.0008 CV (fresh seeds) -- pure noise, no real signal once the GBR already has the 6-CRNN+PP-OCRv6 CTC evidence. MacBERTh line-reranker integration dropped.
- 2026-09-27: confidence-weighted ensembling test (scratchpad_ensemble_confidence_cv.py) -- does weighting each ensemble member's vote per line by its OWN line-reranker predicted loss (instead of the flat equal weight ens_A..F use) do better? Honest nested 8-fold CV, fresh seeds, on 3 voice variants mirroring NPT/F1/F2: FLAT vote 0.91621 +/- 0.00082 vs CONFIDENCE-weighted 0.91611 +/- 0.00085 (-0.00010, noise). REJECTED: no gain, the flat majority vote used in production is not leaving anything on the table here. (Side note: in this CV, F1 scored above F2 solo -- opposite of their real LB order -- illustrating this CV setup's noise at n=292/3-seed scale; LB remains the arbiter, this does not change any submission choice.)
- 2026-09-27: F2 determinism re-check (clean rebuild, PYTHONHASHSEED=0, run_variant.py line then word) vs submitted cand_F2_nomc_pp_ppft_tuned.csv: 0/1374 lines differ. CONFIRMED bit-for-bit reproducible.
- 2026-09-27 LB: F8 (F2 + Florence-2 LoRA line-fold fine-tune as 9th candidate) = 0.922289467 NEW BEST BY FAR (+0.00269 vs F2, +0.00244 vs ens_B). Florence-2 was chosen by the line reranker on 684/1374 lines (50%), more than any candidate ever before. Confirms the thesis: real gains now need a genuinely NEW independent reader, not more tuning of the existing pipeline. Next: rebuild the ensemble with F8 replacing F2 (F8+F5+NPT+F7+F1 style), and re-derive F5/F7/F1-equivalents using florence2+ppft variations if useful.
- 2026-09-27 LB: majority-voting F8 (F2 + Florence-2 candidate, 0.922289) with the non-Florence2 F-family variants HURTS, badly and consistently: ens_G (F8+F5+NPT) 0.919562 (-0.00273), ens_H (F8+F5+NPT+F7+F1) 0.919719 (-0.00257), ens_I (F8+F2+F5+NPT+F7+F1) 0.919084 (-0.00321). Contrast: cand_F8s1_seed7 (F8 rebuilt with a different reranker seed, no ensembling) stayed close to F8 (0.921557, -0.00073, ordinary seed variance). CONCLUSION: majority voting only helps among comparable-strength peers making independent noise (that's why the ens_A/B pattern worked on F2/F5/NPT/F7/F1). F8 is not a peer of those -- Florence-2 gets specific lines right that NONE of the non-Florence2 variants can, so voting pulls those lines back toward the wrong majority. DO NOT ensemble F8 with the old F-family again. F8 alone (0.922289467) remains the best submission. Next ensembling attempts should only combine Florence2-AWARE variants with each other (e.g. F8 + F8seed7, or F8 + a future variant built from Florence-2 run 2's stronger adapter).
- 2026-09-27: Florence-2 run 2 (resumed from run 1's best adapter, 3 more epochs, 6 total, LR/2 for continuation): quick-val CER plateaued rather than kept dropping sharply (epoch 4: 0.0572, epoch 5: 0.0519, epoch 6/final: 0.0466); final beam-3 val CER 0.0434 / score 0.90681, vs run 1's 0.0465 / 0.90137 -- a real but modest ~6.7% relative CER improvement, diminishing returns from more epochs on the same data (as expected). Built F9 = F2 + Florence-2 run 2 (replacing run 1's weaker candidate) via run_variant.py --florence2dir florence2_ft_r2, testing on LB now.
- 2026-09-27: GOT-OCR2.0 zero-shot (no fine-tuning) probed on 6 real val lines -- essentially garbage output (repetitive tokens, no coherent transcription), much worse than expected for an OCR-purpose model: it is trained mainly on printed/scene text, not 17th-century cursive handwriting, so its starting point on this domain is far worse than Florence-2's was. Real GPU training run HELD pending a decision: risk that 3.5h won't be enough to reach competitive quality from this starting point. GOT-OCR2.0 GPU smoke test (tiny toy data) DID complete successfully end-to-end, including the adaptive OOM micro-batch fallback firing correctly on real CUDA memory -- the code path itself is validated, only the domain-fit question remains open.
- 2026-09-27 LB: F9 (F8 with Florence-2 run 2 instead of run 1) = 0.920964366, -0.00133 vs F8 (0.922289467). COUNTERINTUITIVE: run 2 has a BETTER standalone val CER (0.0434 vs run 1's 0.0465) yet made a WORSE line-reranker candidate. Hypothesis: more training epochs likely pulled Florence-2's errors closer to what the other strong candidates (mc2, qwen7b) already get wrong -- i.e. run 2 is more accurate but LESS complementary/diverse than run 1, and the reranker's value from Florence-2 came partly from it being wrong in places the OTHERS are also wrong (which run 1, still somewhat undertrained/distinct, apparently did more of). Lesson: for a reranker CANDIDATE (as opposed to a lone submission), raw accuracy is not the only axis that matters -- error diversity/complementarity with the existing pool matters too, and pushing one candidate further does not straightforwardly help the whole system. Keep F8 (run 1's Florence-2) as the production choice; do not swap in run 2.
- 2026-09-27 LB: F10 (F8 + Florence-2 run 2 as a SECOND independent candidate "florence2b", alongside run 1's "florence2", both inside the SAME learned reranker) = 0.922708731, NEW BEST, +0.00042 vs F8 (0.922289467). This CONFIRMS the mechanism thesis and REFINES the F9 lesson: run 2 alone is a worse candidate than run 1 (F9, -0.00133), but run 1 AND run 2 together let the reranker pick whichever is better per line, capturing value from both rather than losing run 1's complementary error pattern. The earlier line-stage diagnostic (combined florence2+florence2b picks = 335, LESS than F8's solo 684) looked like a bad sign but was NOT: the reranker redistributing some picks to mc2/others plus splitting florence picks between two variants still nets a real improvement, because the two florence2 variants together give better per-line coverage than either alone even when picked less often each. Lesson for future ensembling: independent-but-correlated sources CAN still help when given as separate options to a LEARNED per-line selector (unlike flat post-hoc voting of finished files, which fails once one source is much stronger -- see the ens_G/H/I failure). Next: try adding an even earlier/more-different Florence-2 checkpoint (e.g. epoch 3 vs epoch 6 -- already have run 1's epoch-3 adapter) as a third candidate, or the N-best/beam-rescoring idea for more Florence-2 diversity.
- 2026-09-28 LB: F11 (F10 + ppft_lm as an 11th candidate) = 0.921155188, -0.00155 vs F10 (0.922708731, remains BEST). REFINES the F10 lesson: "more independent candidates helps the learned reranker" is NOT universal -- it worked for dual Florence-2 (two genuinely strong, complementary variants) but ppft_lm is just a weak candidate (consistent with its earlier solo failure in F3), and adding a weak option hurts regardless of how many strong options are already present. The reranker's improvement from more options requires the new option to itself carry real, complementary signal, not just diversity for its own sake. F10 remains the production choice.
- 2026-09-28: character-level post-editor (byT5-small, Apache-2.0) trained on 20480 SYNTHETIC error-injected pairs from a real character-confusion model built by aligning 7 real candidates' val predictions against true labels (5.48% aggregate char error rate; scripts/build_char_error_model.py). Calibrated against over-correction: per-example corruption rate sampled from [0,12%] including 20% exact-identity pairs. FIRST GPU ATTEMPT NaN'd (byT5/T5-family is unstable in fp16 -- well documented, unlike the vision models used elsewhere in this project); fixed by training in plain fp32 (still fast at 300M params on a T4, ~1.2h for 3+ epochs on 20480 pairs). RESULT: real, honest improvement on genuine held-out val predictions never used in training -- Florence2-r1 val score 0.90137->0.90235 (+0.00098), PPFT-r1-lm val score 0.89377->0.89648 (+0.00271). Applied to F10's test output: 110/1374 lines changed (8%), built as F12 (cand_F12_f10_charfixed_byt5.csv), submitted to LB for the real test. This is the first lever in the whole project that specifically targets the char-edit half of the metric.
- 2026-09-28 LB: F12 (F10 + byT5 character corrector) = 0.921773338, -0.00093 vs F10 (0.922708731, remains BEST), DESPITE real honest validation gains (+0.00098 / +0.00271) on RAW single-model held-out predictions (Florence2-r1, PPFT-r1-lm val). Same failure pattern as F9 (Florence-2 run 2, better standalone but worse as an addition to the already-good ensemble): a technique that demonstrably helps a RAW single-model output does not automatically transfer to F10's output, because F10 has ALREADY been through two stages of learned correction (line reranker candidate selection + word reranker sub/ins correction) -- its residual errors are lower-rate and different IN KIND from the raw single-model noise the char-error-model and corrector were calibrated on. The corrector was very likely "fixing" some things that were already correct/legitimate spellings, net negative on the cleaner distribution it wasn't calibrated for. Lesson (reinforces F9's lesson): validate any new technique on the ACTUAL production pipeline's own output/error distribution, not on a proxy (raw candidates), before trusting it will transfer. If the char corrector is revisited, it should be recalibrated on F10's OWN residual errors (need honest out-of-fold F10-style val predictions, not the raw sources) rather than aggregate raw-candidate noise. F10 remains the best submission.
- 2026-09-28: Florence-2 run 3 (TRAIN_ON_VAL, resumed from run 1, 2 more cautious epochs LR/4 on train+415 val lines, 60 fresh val lines held out): fresh-holdout beam-3 CER 0.0517 / score 0.8935 -- NOT clearly better than run 1 (0.0465) or run 2 (0.0434), though the holdout is only 60 lines (noisier). No leaked val_preds.csv written (by design). test_preds.csv valid (1374, order ok). Given the F10 pattern (weaker-standalone run1 + stronger run2 together beat either alone as reranker candidates), still worth trying as an additional candidate rather than judged purely on this small-sample standalone metric -- queued behind F13.
- 2026-09-28: fast inference-only Florence-2 alt-fold TTA decode (same run-1 adapter, different fold jitter, no training, scripts/build_florence2_tta_notebook.py) -- val CER 0.0529 / score 0.8880 standalone (weaker than run 1's own fold, as expected: the alternate jitter is a worse crop on average). Registered as a third candidate "florence2c" (--florence2tta flag); building F13 = F10 candidate pool + florence2c to test if the "more independent options" mechanism extends to a THIRD, cheaply-obtained Florence-2 variant.
- 2026-09-28 LB: F13 (F10 + florence2c, a THIRD Florence-2 candidate from an inference-only alt-fold decode of run 1's SAME trained adapter, no extra GPU training) = 0.923629824, NEW BEST, +0.00092 vs F10 (0.922708731). Gap to goal (0.93) now 0.0064. CONFIRMS the mechanism generalizes to a third candidate, and confirms it doesn't need new training to pay off -- a cheap ~20min inference-only decode with a different fold jitter was enough. Next: try a FOURTH independent Florence-2 variant the same cheap way (another alt-fold jitter, or Florence-2 run 3's TRAIN_ON_VAL test output already sitting ready), following the same proven recipe.
- 2026-09-29: Kosmos-2.5 (Microsoft, MIT, ~1.37B params, OCR/document-markdown specialized) zero-shot probe on 10 real historical lines (Kaggle GPU, fp32, native flattened-patches input, no fold trick needed): mean normalized char distance 0.9352 -- DECISIVELY WORSE than GOT-OCR2.0's already-weak zero-shot. Failure mode is worse in kind, not just degree: Kosmos-2.5 hallucinates fluent, unrelated MODERN English text ("The Massachusetts State Board is the state's regulatory agency for environmental quality...") rather than attempting character-level transcription, plus several outputs degenerate into pure repetition loops (bbox tags / "====" / "<p></p>" repeated hundreds of times). REJECTED: no GPU training hours committed. Same-family reasoning (Microsoft, MIT, same lineage as Florence-2) did NOT transfer -- Florence-2's success came from being a flexible GENERAL vision-language model that adapts via LoRA, not from being OCR-specialized; Kosmos-2.5's narrow OCR/markdown pretraining biases it toward "plausible document text" hallucination on out-of-distribution historical cursive, the same failure class as GOT-OCR2. Donut (Naver Clova, MIT) not probed -- lower priority given its structured-extraction (not free-text) pretraining focus. PaliGemma excluded outright: custom Gemma license, not Apache/MIT.
- 2026-09-29 LB: F14 (F13 + florence2d, a FOURTH Florence-2 candidate from run 3/TRAIN_ON_VAL) = 0.923012509, -0.00062 vs F13 (0.923629824, remains BEST). The "more independent Florence-2 candidates keeps helping" mechanism (F8->F10->F13) does NOT extend unconditionally to a 4th: two plausible, non-exclusive reasons -- (1) run 3's own standalone quality was already the weakest of the four (fresh-holdout CER 0.0517 vs 0.0434-0.0465 for the others), and (2) run 3 has no honest val_preds.csv of its own (leakage-avoidance), so its reranker TRAINING features were proxied from run 1's val predictions -- a known, documented approximation that may have taught the reranker a poor model of when to trust florence2d specifically. Cannot fully separate these two causes without more experiments (not worth the GPU time now). CONCLUSION: F13 (3 Florence-2 candidates: florence2 run1, florence2b run2, florence2c alt-fold TTA of run1) is the ceiling of this specific recipe for now. Do not add florence2d. Future 4th-candidate attempts should use a properly held-out (non-proxied) val set for training features, e.g. another cheap alt-fold TTA variant of run 1 or run 2 (which DO have honest val preds) rather than another TRAIN_ON_VAL run.
- 2026-09-29: Moondream2 (Apache-2.0, vikhyatk/moondream2, 2B, general-purpose VLM) zero-shot probe on the same 10 real lines: mean normalized char distance 0.5538 -- DECISIVELY different from GOT-OCR2.0 and Kosmos-2.5 (both ~0.93-0.94). Unlike those two OCR-specialists, Moondream2 genuinely attempts transcription and gets real structural/word overlap with the truth (e.g. "the lands of forman: eggon for: William: Dyon: Gn. King" vs ref "the lands of Jeremiah: Egginton, M^r William: Dyer, Jn:^o Knig"), not hallucinated unrelated fluent text. CONFIRMS the "general-purpose flexible VLM > narrowly OCR-specialized model" hypothesis a third time. Real, positive signal worth a LoRA fine-tune attempt (same recipe as Florence-2: line-folded input if its vision encoder needs a fixed/square resolution, LoRA r=32, epoch-1 gate). Required 2 debugging rounds to even get zero-shot working: (1) `-U transformers` (latest) breaks its custom `HfMoondream` model class (missing `all_tied_weights_keys`, an attribute the 5.x `PreTrainedModel` base class requires but this trust_remote_code model predates); (2) even pinning transformers==5.17.0 wasn't enough -- the incompatibility is with the whole 5.x line, not a specific version; fixed by pinning to transformers==4.49.0 (pre-5.0) AND removing `device_map=` (which triggers the specific incompatible code path even before the version pin fix was found). Note for any Moondream2 fine-tune notebook: use the SAME transformers==4.49.0 pin and no device_map, or LoRA/peft compatibility should be re-verified against that older version too.

## 2026-09-29/30 overnight session (autonomous, user asleep, explicit GPU latitude granted)

Goal restated by user: 0.930, top-3, unchanged. Two ready submissions requested for the morning. Summary of what happened, in order:

1. **F14 rejected** (see above): 4th Florence-2 candidate from run 3 (TRAIN_ON_VAL) hurt (-0.00062 vs F13). Two suspected causes: run 3's weaker
   standalone quality, and its lack of honest val predictions (proxied from run 1, a known approximation).
2. **Deep research on new fine-tunable models**, done properly (zero-shot probes on real lines before any GPU training commitment, same discipline
   throughout): Kosmos-2.5 (Microsoft, MIT) zero-shot REJECTED -- decisively worse than GOT-OCR2.0, hallucinates fluent unrelated modern English
   text instead of transcribing. Donut and PaliGemma ruled out on domain-fit / license grounds without a full probe (lower priority / license issue).
   Moondream2 (Apache-2.0, general-purpose 2B VLM) zero-shot probed: mean normalized char distance 0.5538, DECISIVELY better than GOT-OCR2/Kosmos-2.5
   (~0.93-0.94) and qualitatively different -- it genuinely attempts transcription with real structural/word overlap, not hallucination. This is the
   THIRD confirmation of the hypothesis: flexible general-purpose VLMs (Florence-2, now Moondream2) fit this domain; narrowly OCR/document-specialized
   pretraining (GOT-OCR2, Kosmos-2.5) does not. Real, positive lead for a future fine-tune -- NOT attempted overnight (see below for why).
3. **Learning from F14's specific failure mode**, generated TWO MORE Florence-2 TTA variants (inference-only, no training, ~20-30 min GPU each),
   both from adapters that DO have honest val predictions (run 1 and run 2), unlike run 3:
   - TTA2: run 2's adapter, jitter 0.10, seed 13 -> val CER 0.0473 (standalone, a smaller drop from run 2's own 0.0434 than TTA1 saw from run 1)
   - TTA3: run 1's adapter, jitter 0.08, seed 23 -> val CER 0.0537 standalone
4. **F15 = F13 + TTA2 (5th candidate)** and **F16 = F15 + TTA3 (6th candidate)** built and validated (1374 rows, correct order, no empty lines) --
   these are the two submissions ready for the morning. NEITHER HAS BEEN SCORED YET. Honest caveat, stated plainly: F16 now has 6 total candidates,
   5 of them Florence-2-family (florence2, florence2b, florence2c, florence2e, florence2f) -- F14 already showed that adding MORE candidates is not
   unconditionally good, so there is a real, non-trivial chance F15 and/or F16 do NOT beat F13 (0.923629824, current confirmed best). This is not
   hedging for its own sake: it is the honest state of evidence. If both score worse than F13, the conclusion is that 3 candidates (F13's recipe) is
   near this specific mechanism's ceiling, and future gains need a genuinely new source of information (Moondream2 fine-tune, or another lever)
   rather than more decode variants of the same 2 already-fine-tuned Florence-2 adapters.
5. **Moondream2 LoRA fine-tune was deliberately NOT attempted overnight**, despite the promising zero-shot signal and explicit GPU latitude. Reason:
   Moondream2's HF model card has NO documented fine-tuning/LoRA recipe (unlike Florence-2, which had full native `transformers` support and a
   well-known LoRA target-module pattern). Its custom `trust_remote_code` model class already required THREE rounds of debugging just to get
   zero-shot inference working tonight (an incompatible `-U` transformers install, then an incompatible even-pinned-5.x install, then finally
   pinning to transformers==4.49.0 pre-5.0 AND removing `device_map=`). Attempting an undocumented, custom-code fine-tune unsupervised overnight
   (no user available to react to a NaN loss, a crash, or a subtly wrong training loop the way byT5's NaN issue or GOT-OCR2's OOM were caught and
   fixed same-day) was judged too risky against the firm "two solid submissions ready" commitment. This is queued as the strongest next lever for
   when the user is awake and can supervise a genuinely new model build, exactly as Florence-2 was originally built with real-time oversight.

**What the user should do on waking:** submit F15 and F16 (both in `submissions/`, both committed to git), report the two scores, and I will
record whichever (if either) beats F13's 0.923629824. If neither does, the clear next step is a supervised Moondream2 LoRA fine-tune attempt,
following the same careful process (local smoke test, GPU config triple-check, honest val validation before trusting any result) used for
Florence-2, GOT-OCR2, and the character corrector throughout this project.
- 2026-09-30: Phi-3.5-vision-instruct (Microsoft, MIT, 4.1B, general-purpose) zero-shot probe: mean normalized char distance 0.5027, BEST of four VLM candidates probed (Florence-2 never measured zero-shot; Moondream2 0.5538; GOT-OCR2/Kosmos-2.5 ~0.93-0.94 REJECTED). Two lines came very close to correct (norm_dist 0.18-0.23) with real word-level overlap. One failure mode specific to instruct-tuned models: it REFUSED one line outright, mistaking the line-folding trick's hard segment edges for a "censor bar" ("sorry, I cannot answer this question..."). Required 2 rounds of version-pin debugging (transformers 4.49.0 broke on DynamicCache.get_max_length removed from its custom modeling code; fixed by pinning transformers==4.44.2, matching the model's original release era) -- same custom-code fragility pattern as Moondream2, but with a documented Phi-3-CookBook fine-tuning recipe unlike Moondream2's blank slate. DECISION: proceed to build a LoRA fine-tune notebook (Florence-2 design pattern: adaptive epoch count from measured throughput, epoch-1 gate, time budget guards, adaptive micro-batch) using the validated transformers==4.44.2 pin, eager attention, line-folded input.
- 2026-09-30: `scripts/build_phi35vision_finetune_notebook.py` written. Key adaptations vs the Florence-2 recipe it's based on: (a) LoRA target
  modules discovered via a SAFE meta-device inspection (no weights downloaded/loaded, `torch.device("meta")` + `_attn_implementation="eager"`
  to avoid the flash-attn dispatch check) -- confirmed `qkv_proj/o_proj/gate_up_proj/down_proj` (language model) + `q_proj/k_proj/v_proj/out_proj/
  fc1/fc2` (vision tower), `lm_head` excluded, 4146.6M total params. (b) Base weights loaded in fp16 directly, NOT fp32+autocast like Florence-2 --
  4.1B * 4 bytes would not fit a 16GB T4 alongside gradients/activations/optimizer state; LoRA adapters stay fp32 via peft's default
  `autocast_adapter_dtype=True` for stability. (c) No large/base model switch -- Phi-3.5-vision-instruct has no smaller sibling, so the
  `SwitchToBase` logic from the Florence-2 script was dropped; epoch count is still chosen from measured throughput after 15 warmup steps. (d)
  Prompt/label construction uses the two-stage pattern (processor tokenizes prompt+image to get the correctly-expanded `<|image_1|>` placeholder
  tokens, then target tokens from a plain tokenizer call are appended and only those are unmasked) since the multimodal processor only expands the
  placeholder correctly when given the real image. (e) Smoke mode still requires a real GPU (unlike Florence-2's CPU smoke) -- a 4.1B model forward
  pass on CPU is impractically slow even for a handful of lines. Two kernels built: `barbados-phi35vision-smoke-gpu` (tiny data, real GPU, fast
  dry-run of every code path) launched first; `barbados-phi35vision-lora-line-fold` (full 3.5h budget run) queued to launch only after the smoke
  test confirms no bugs, per the project's standing discipline (verify before spending GPU hours).
- 2026-09-30: Phi-3.5-vision smoke test (`barbados-phi35vision-smoke-gpu`) completed cleanly on Kaggle GPU -- `adapter_best/adapter_config.json`
  confirms the LoRA setup worked exactly as designed (all 10 target module types found: down_proj/qkv_proj/k_proj/fc1/fc2/gate_up_proj/q_proj/
  v_proj/out_proj/o_proj, r=32, alpha=64), adapters saved without error. Launched the full 3.5h fine-tune kernel
  (`barbados-phi35vision-lora-line-fold`, https://www.kaggle.com/code/modestesavadogomaths/barbados-phi35vision-lora-line-fold).
- 2026-09-30: Built F17 (`cand_F17_f13_swap_tta3.csv`) while waiting on the Phi-3.5-vision fine-tune, per user request for another submission attempt.
  Untested combo: F13 + `florence2f` (tta3) as the 5th candidate, SWAPPING which alt-fold decode is added instead of piling more on top -- skips
  `florence2e`/tta2 entirely (unlike F15 which uses tta2, and F16 which uses both). Rationale: F15 (tta2 alone, val CER 0.0473 standalone) beat F13
  by a noise-level margin; this tests whether tta3 alone (weaker standalone, val CER 0.0537) does meaningfully better or worse as the LONE 5th
  addition, which would help disentangle whether F15's tiny gain was really about tta2 specifically or just "any 5th honest-val candidate helps a
  little." 236/1374 lines (17.2%) differ from F15 -- confirmed genuinely distinct, not a duplicate. Local build hit an infra hiccup: the word-stage
  process needed a rerun after a background-task tracking issue, resolved cleanly with no wasted GPU time (this was pure CPU-local reranker work,
  never competed with the Phi-3.5-vision GPU job). NOT YET SCORED.
- 2026-09-30: F17 CONFIRMED: 0.922984633 -- WORST of F13 (0.923629824)/F15 (0.923644138, best)/F16 (0.923368601)/F17. This isolates the effect
  cleanly: tta2 specifically is what carries F15's tiny gain, not "any honest-val alt-fold decode helps a little" as previously hypothesized.
  tta3 ALONE (replacing tta2) actively hurts vs F13's baseline (-0.00065); it only becomes harmless when riding along WITH tta2 already in the
  pool (F16, -0.00028 vs F15 but still better than F17 alone). Updated understanding of the Florence-2-candidate mechanism: not all alt-fold TTA
  decodes are equally valuable additions -- tta2's specific jitter/seed (0.10/13, from run 2's adapter) happens to add real decorrelated signal,
  while tta3's (0.08/23, from run 1's adapter, reusing weights already represented by florence2/florence2c) adds redundancy without benefit. F15
  remains the production best; no further Florence-2-candidate permutations are queued -- the lever is confirmed exhausted.
- 2026-09-30: Phi-3.5-vision run 1 (1 epoch) COMPLETE: quick-val CER 0.0822 (gate passed easily), full val beam-search CER 0.0930 / score 0.8252,
  test predictions written. Standalone quality is weaker than Florence-2's ~0.90 (expected: only 1 epoch fit in the 3.5h budget for a 4.1B model vs
  Florence-2's 3 epochs), but honest val preds exist (no leakage) and it's a genuinely different architecture -- registered as reranker candidate
  `phi35v` (`run_variant.py --phi35v`, `notebooks/kaggle_output_phi35vision_ft/`). Built F18 = F15's recipe + `phi35v` as a 6th candidate to test
  whether real architectural diversity (not just another Florence-2 decode) revives the plateaued "more candidates" mechanism -- building now.
  Per user request, extended training to 3 total epochs via the SAME cumulative-resume pattern used for Florence-2 (run 2 resumes from run 1,
  run 3 resumes from run 2, NOT both from run 1 -- each accumulates epochs_done_prior correctly and checkpoints its own adapter_best/adapter_last).
  Launched run 2 (`barbados-phi35vision-lora-line-fold-run-2`, https://www.kaggle.com/code/modestesavadogomaths/barbados-phi35vision-lora-line-fold-run-2).
  Run 3 will launch once run 2 completes (needs run 2's checkpoint as a kernel_source).
- 2026-09-30: Built F18 (`cand_F18_f15_plus_phi35v.csv`): F15 + `phi35v` (Phi-3.5-vision, 1 epoch) as a 6th candidate. Unlike F16/F17 (more
  Florence-2 decode variants, which plateaued/hurt), this tests a genuinely DIFFERENT model architecture. Line reranker picked `phi35v` on 43/1374
  lines -- real usage, not ignored despite its weaker standalone quality (0.8252 vs Florence-2's ~0.90). 269/1374 lines (19.6%) differ from F15.
  NOT YET SCORED.
- 2026-09-30: F18 CONFIRMED: 0.921425299, by far the worst score this session (-0.00222 vs F15, -0.00220 vs F13) -- a much bigger drop than any
  candidate-count effect seen before (F16/F17 only dropped 0.0003-0.0007). Investigated for a bug: row order matches Test.csv exactly, phi35v's
  test predictions are legitimate (sampled several, real attempted transcription, not garbled), file structure clean -- NOT a bug. Real finding:
  phi35v at 1 epoch (standalone val score 0.8252) is a full quality tier below every candidate ever ADDED to the reranker before -- F13/F16/F17's
  additions were all fine-tuned decodes of an already-~0.90+ model, so even a reranker mispick was still a decent line. phi35v is different: when
  the reranker mispicked it (43/1374 lines), those mispicks were much more costly. Updated understanding: the "standalone quality doesn't predict
  ADDED value" lesson (F14) has a floor -- it holds for candidates within roughly the same quality tier as the rest of the pool, not for a candidate
  a full tier weaker. DECISION: hold off on further phi35v-based submissions until it reaches 2-3 epochs (runs 2/3 already in progress on Kaggle
  GPU), then re-test -- a stronger phi35v closer to Florence-2's quality range is a fairer test of whether real architectural diversity helps.
- 2026-09-30: Run 3 mis-fired: Kaggle refused to attach run 2 as a `kernel_source` (its status is `ERROR` from the earlier crash), so run 3 silently
  launched FRESH instead of resuming (confirmed via log: "FRESH start", loss starting at 3.0). User stopped it manually via the Kaggle website.
  Fix: re-uploaded run 2's salvaged checkpoint (adapter_best, complete + valid, plus run_config.json confirming epochs_done=2, val_score=0.8612)
  as a plain Kaggle DATASET (`barbados-phi35vision-r2-checkpoint`) instead of relying on kernel_sources, which sidesteps the ERROR-status
  restriction entirely. Built `scripts/build_phi35vision_infer_notebook.py`, an inference-only notebook (no training) that loads this dataset's
  adapter and decodes the full 475 val + 1374 test lines fresh (run 2's own kernel only got to 1120/1374 test lines before crashing). Registered
  `--phi35vr2` in run_variant.py as a new candidate. Launched `barbados-phi35vision-r2-infer` on Kaggle GPU. Plan once complete: build 3 submissions
  per user request -- F19 (F15 + phi35vr2, direct analog to F18 but with the stronger epoch-2 checkpoint), F20 (F13 + phi35vr2 alone, isolates its
  effect), F21 (F15 + phi35vr2 + tta3, 7-candidate maximal combo).
- 2026-09-30: Per user decision, run 3 (epoch 3) is CANCELLED -- not pursuing a 3rd epoch, suspected diminishing/no positive returns. Stopping at
  run 2 (2 epochs, val score 0.8612). Proceeding directly to building F19/F20/F21 from run 2's checkpoint once the inference-completion job finishes.
- 2026-09-30: Built F19/F20/F21 from run 2's completed checkpoint (`phi35vr2`, val score 0.8612), per user request for 3 submissions:
  - F19 = F15 + phi35vr2 (direct re-test of F18's question with the stronger epoch-2 checkpoint instead of epoch-1's 0.8252)
  - F20 = F13 + phi35vr2 alone, no tta2 (isolates phi35vr2's own effect, same method that separated tta2 from tta3)
  - F21 = F15 + phi35vr2 + tta3 (7 candidates, the maximal combo tried this session)
  All three built successfully in parallel (CPU-only, no GPU contention), validated (1374 rows, 0 empty, genuinely distinct from their base: 15.4%,
  16.1%, 16.8% of lines differ respectively). NOT YET SCORED -- awaiting user submission.
- 2026-10-01: F19/F20/F21 CONFIRMED: 0.899961659, 0.899675943, 0.899391116 -- all catastrophically worse than F15 (-0.024, far larger than any
  candidate-count/quality-tier effect seen before, including F18's -0.0022). ROOT CAUSE INVESTIGATED AND FOUND: NOT a bug in the reranker pipeline
  or the parallel-build process (confirmed via a byte-identical serial rebuild of F19 with a freshly-cleared __pycache__ -- 0/1374 lines differ,
  ruling out race conditions or non-determinism). The real cause: `phi35vr2`'s greedy decode (no repetition penalty set) produced at least one
  genuinely DEGENERATE output -- line `fjODbAygJXuQoAcT` decoded as "& & & & ..." repeated 96 times (399 chars vs a normal ~60-char line). This
  exact garbage line was CONFIRMED selected by the line reranker in all three submissions (F19/F20/F21) -- the reranker, trained on only 292 val
  lines, never encountered this failure mode and had no learned signal to distrust it. Because the public score formula
  (0.5*(1-word_edits/12) + 0.5*(1-char_edits/55)) is NOT clamped at zero, a single line this wrong can swing deeply negative (estimated roughly
  -6 to -7 for this one line alone) and disproportionately drag down the 1374-line average -- a mechanism NOT present in any previous candidate
  (Florence-2 family models never produced this class of degenerate output; phi35v run 1 in F18 was weak but not degenerate).
  LESSON: a candidate's per-line MAXIMUM possible damage matters, not just its average quality -- an unclamped scoring metric means rare
  catastrophic failures can outweigh many small ones. FIX APPLIED: added `no_repeat_ngram_size=3, repetition_penalty=1.3` to
  scripts/build_phi35vision_infer_notebook.py and build_phi35vision_finetune_notebook.py's decode() generate() calls. Re-running phi35vr2 inference
  with the fix before attempting any further phi35vr2-based submissions -- this is inference-only (no retraining needed), cheap and fast.
  Process lesson: should have run the degenerate-output sanity check (simple repeated-token heuristic) on EVERY new candidate's predictions BEFORE
  proposing submissions, not just after a bad score came back -- adding this as a standing check for any future VLM candidate.
- 2026-10-01: First fix attempt (`no_repeat_ngram_size=3` + `repetition_penalty=1.3`) FAILED: triggered a CUDA device-side assert inside the
  no-repeat-ngram logits processor's history indexing, likely the same custom-cache fragility family as Phi-3.5-vision's earlier DynamicCache
  incompatibility. Switched to `repetition_penalty=1.3` ALONE (a plain per-token logit scaling, no special indexing over generation history) --
  relaunched successfully.
- 2026-10-01: Second fix attempt ALSO FAILED: `repetition_penalty=1.3` alone (without no_repeat_ngram_size) also triggered a CUDA device-side
  assert, this time at `torch.argmax(next_token_scores, ...)` after ~393s (further into decode than the first crash) -- confirms this model's
  custom generation code is fragile to ANY modified logits processor in fp16, not just the ngram-blocker specifically. Reverted both notebooks'
  generate() calls to the original (known-working, unmodified) form. FINAL FIX: sanitize post-hoc instead, locally, no GPU needed --
  `scripts/sanitize_degenerate_preds.py` detects a line where one token accounts for >40% of all tokens (min 6 tokens, avoids false positives on
  short genuinely-repetitive text) and COLLAPSES consecutive duplicates (not blanking to empty, which risked crashing downstream feature code that
  divides by text length) -- the known "& & & & ..." x96 line collapsed cleanly to "&". Applied to the already-good first inference run's
  test_preds.csv (only 1/1374 lines affected; val_preds.csv had zero degenerate lines). Rebuilding F19/F20/F21 with the sanitized candidate.
- 2026-10-01: Researched next candidate model per user request ("train an entire great model that could contribute to get to 0.93"). Web research
  (sources: huggingface.co/docs/transformers/model_doc/internvl, arxiv 2508.18265, arxiv 2609.20064) identified InternVL3.5 (OpenGVLab, Apache-2.0)
  as the strongest candidate: NATIVELY integrated into `transformers` as `InternVLForConditionalGeneration` (the "-HF"/"-hf" checkpoints), same
  tier of integration as Florence-2's native port -- directly fixes the custom-trust_remote_code fragility class that caused every Phi-3.5-vision
  crash this session (DynamicCache incompatibility, CUDA asserts from modified logits processors). Strong small-scale benchmarks (InternVL3.5-2B:
  76.7 avg/9 benchmarks, surpasses InternVL3-2B of the same size), continuously-iterated family (V1->V3.5) from a well-resourced lab, officially
  documented LoRA fine-tuning scripts in OpenGVLab's own GitHub repo. A fresh (Sep 2026) arxiv paper (2609.20064) independently confirms this
  project's established pattern: large general-purpose VLMs can beat/complement narrow document-OCR specialists on historical text, while compact
  CRNN-style recognizers remain competitive -- reinforces sticking with general-purpose models over narrow OCR specialists for new candidates.
  Built `scripts/build_internvl35_zeroshot_notebook.py` (InternVL3_5-2B-HF, native transformers, bf16, line-folded input, same proven two-call
  chat-template pattern as Phi-3.5-vision/Florence-2 to avoid a known PIL-image-in-chat-template bug). Launched `barbados-internvl35-zeroshot` on
  Kaggle GPU -- 10-line zero-shot probe before any fine-tuning commitment, same discipline as every prior candidate.
- 2026-10-01: InternVL3.5-2B zero-shot CONFIRMED and written up: mean normalized char distance 0.3996 over 10 lines (0.337 excluding one
  degenerate-decode outlier, "...21000000..." -- the SAME repeated-token failure mode seen with Phi-3.5-vision, confirming it's a common greedy-
  decode risk across models, not unique to one architecture). BEST zero-shot result of any VLM probed this project (GOT-OCR2/Kosmos-2.5 ~0.93-0.94
  rejected, Moondream2 0.5538, Phi-3.5-vision 0.5027). Loaded cleanly via native `transformers` (no trust_remote_code), no crashes -- confirms the
  research thesis. LoRA target modules confirmed via safe meta-device inspection: down_proj/fc1/fc2/gate_proj/k_proj/linear_1/linear_2/o_proj/
  projection_layer/q_proj/up_proj/v_proj (lm_head excluded), 2037M total params. DECISION: proceed to fine-tune. Built
  `scripts/build_internvl35_finetune_notebook.py`, closely following the Florence-2 recipe (fp32 weights + fp16 autocast + GradScaler -- the MORE
  ROBUST recipe, usable here because 2B fits comfortably in 16GB unlike Phi-3.5-vision's forced fp16-base compromise at 4.1B). Deliberately does
  NOT add any repetition-guard kwargs to generate() (untested on this model, proven crash risk on a different VLM this session) -- any rare
  degenerate output will be sanitized post-hoc instead, same as the phi35vr2 fix. Two kernels built: `barbados-internvl35-smoke-gpu` (fast dry-run)
  and `barbados-internvl35-lora-line-fold` (full 3.5h run, launched only after smoke confirms clean, per standing discipline).
- 2026-10-01: InternVL3.5 smoke test FAILED first attempt: "Image features and image tokens do not match, tokens: 5120, features: 512" --
  root cause was `enc["pixel_values"][0]` in the dataset `__getitem__`, which silently kept only the FIRST of InternVL's dynamic tiles (confirmed
  via a local CPU-only processor inspection: pixel_values shape is (10, 3, 448, 448) for our 1024x1024 folded canvas -- 10 tiles, no batch-of-
  images wrapper dim) while the text prompt's `<IMG_CONTEXT>` placeholder count correctly reflected all 10. Fixed: keep the full (num_tiles, C, H,
  W) tensor per sample, and in collate CONCATENATE (not stack) across the batch, since InternVL's batched multi-image convention is a single flat
  (total_tiles_in_batch, C, H, W) tensor with each row's own placeholder count in input_ids telling the model how to split tiles back out per
  sample. Micro-batch OOM-retry logic updated to slice pixel_values in tile-sized chunks (tiles_per_sample = total_tiles // batch_size, safe since
  every line uses the same 1024x1024 canvas, asserted). Rebuilt and relaunching the smoke test.
- 2026-10-01: InternVL3.5 smoke test attempt 2 FAILED (progress though: the tile-batching fix worked, no more placeholder-mismatch error) --
  OutOfMemoryError even at micro-batch 1. Root cause: 10 tiles/line (1024x1024 folded canvas) produces a long sequence (2572+ tokens before the
  target), and fp32 base weights (8.1GB static) left too little headroom for the loss computation's logits tensor (seq_len x vocab_size) plus
  vision-tower activations. Fixed: switched to fp16 base weights (Phi-3.5-vision's approach) instead of fp32+autocast -- halves static memory.
  Also lowered starting micro-batch (4->2) and decode batch size (8->4) as extra safety margin given the heavy per-line tile count. Relaunching.
- 2026-10-01: InternVL3.5 smoke test attempt 3 SUCCEEDED cleanly end-to-end (6.7 min total): training, epoch checkpointing, gate logic (correctly
  not enforced in smoke), full val(8)+test(4) decode, run_config.json all completed without error. Confirms both fixes (tile-batching concat, fp16
  base weights) resolved the two prior crash types. Launching the full 3.5h fine-tune run.
- 2026-10-01: Full InternVL3.5 fine-tune measured 100.82 s/step -> ~380 min/epoch -> "0 epochs fit" even in the 3.5h budget (watchdog would kill
  it mid-epoch-1 with NO checkpoint ever saved, since save_pretrained only happens at epoch end -- total GPU waste if left running). Root cause:
  the 1024px folded training canvas gives InternVL's dynamic tiling 10 tiles/line (2572 tokens), combined with forced micro-batch=1 (OOM even at
  2) meaning zero batching efficiency. FIX: use a SMALL 448px canvas for TRAINING only (-> exactly 1 tile, 268 tokens, confirmed via local CPU
  check) while keeping the validated 1024px canvas for VAL/TEST DECODE (no backward pass / gradient-checkpointing overhead there, so the larger,
  higher-quality canvas remains affordable at inference time even though it wasn't for training). Restored starting micro-batch to 8 (from 2)
  since memory pressure should drop sharply with ~10x fewer tokens per sample. User stopping the wasteful run; will smoke-test the speed fix
  before relaunching the full budget run.
- 2026-10-01: InternVL3.5 smoke test (speed fix) passed cleanly, no OOM, no crash. Smoke mode's single-step-per-epoch (tiny data) limits precise
  step-timing comparison, but the structural fix (268 vs 2572 tokens/sample, confirmed via local inspection) gives strong a priori confidence.
  Launching the full 3.5h run; will catch the throughput measurement at the same ~15-20 min checkpoint as before (step 15) to verify speed quickly
  rather than risk another multi-hour wasted run.
- 2026-10-01: InternVL3.5 run 1 (4 epochs) COMPLETE for training; quick-val CER trajectory: 0.1472 -> 0.0851 -> 0.0745 -> 0.0687 (epoch 4 best,
  gate passed easily at epoch 1 with CER 0.147). Full honest val decode (475 lines) ALSO completed: raw CER 0.1156 / score 0.8188 -- notably worse
  than the 120-line quick-val proxy, investigated and explained (not overfitting): the broader val set hit 2 degenerate decode lines my sanitizer's
  single-token heuristic initially MISSED -- InternVL3.5 produces PHRASE-level repetition loops too, not just single-token ("woods, timber, timber
  trees, timber trees..." x27, 751 chars; a 13-token legal-boilerplate phrase repeated 8x, 811 chars), unlike Phi-3.5-vision's simpler single-token
  "& & & &..." loop. Generalized `scripts/sanitize_degenerate_preds.py` to detect and collapse ANY repeating N-GRAM (N=1..20, was single-token
  only) via consecutive-run collapsing to a fixed point -- correctly leaves genuine repetitive-but-real text alone (e.g. "debt & Debts & dues &
  demands", legal boilerplate, NOT flagged) while catching both failure classes. After sanitizing just 2/475 lines: corrected val score
  **0.8660** (CER ~0.095) -- the BEST standalone candidate quality this session, beating Phi-3.5-vision run 2's 0.8612.
  Watchdog correctly killed the run at its 3.40h hard limit DURING test decode (160/1374 done) -- NOT a bug, working as designed to protect the
  GPU budget; adapter_best (epoch 4, the best checkpoint) and the full val_preds.csv were already saved before this, both intact. Plan: (1) complete
  the cut-short test predictions via a fast inference-only job (adapter re-uploaded as a Kaggle dataset, same proven recovery pattern used for
  Phi-3.5-vision run 2), sanitize, and build a submission from this strong candidate; (2) per user request, continue training with a resumed run 2
  once the GPU is free again.
- 2026-10-01: F20b CONFIRMED: 0.922718261 (-0.00093 vs F15). Combined with F18 (0.9214), F19/F19b (0.8999/0.9230), and F21's pending result, the
  phi35v*-family (Phi-3.5-vision, both run-1 and run-2 checkpoints, in every tested configuration: alone, with tta2, with tta3, with everything)
  is CLOSED as a reranker-candidate lever -- no configuration has beaten F15 (0.923644138). DECISION: no further Phi-3.5-vision-based submissions.
  Focus shifts entirely to InternVL3.5 (val score 0.8660, the best standalone candidate this session) -- F22 (F15 + internvl35) is building now.
- 2026-10-01: F21b build CANCELLED mid-build per user instruction -- no further Phi-3.5-vision-based submissions needed (lever already closed, see
  F20b entry above). Resources freed for F22 (InternVL3.5, the actual current priority) to finish faster.
- 2026-10-01: F22 CONFIRMED: 0.921147548 (-0.00250 vs F15). Surprising and important: internvl35 is the BEST standalone candidate added this
  session (val score 0.8660, beating phi35v/phi35vr2/florence2-TTA-variants), yet STILL underperforms as a 6th candidate on top of F15 -- same
  direction as every other "6th candidate" attempt this session (F16 tta2+tta3, F18 phi35v, F19/F19b phi35vr2). This is a STRONGER version of the
  "reranker mechanism saturated" hypothesis: it's not just that WEAK candidates hurt when added -- ANY 6th candidate, even the best one available,
  hurts, because the reranker is trained on only 292 val lines and that training set cannot teach reliable 6-way (now 12-13 total pool) selection.
  Open question for next test: does internvl35 do better in an ISOLATED/smaller base (F13 + internvl35 alone, 5 candidates total, no tta2) --
  same isolation method used for phi35vr2/F20 -- rather than piled onto F15's already-5-candidate pool?
