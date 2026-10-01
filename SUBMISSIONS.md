# Registre des soumissions

Un fichier = une ligne. Le **score public** est celui affiche par Zindi (il vaut `1 - (0.5*CER + 0.5*WER)`
micro-moyenne, sur ~20-30 % du test seulement : bruit d'environ +/-0.005 en absolu, mais bien moins sur
un ecart entre deux fichiers proches puisque les memes lignes sont evaluees). « n/c » = score non releve
dans ce depot. Le detail du raisonnement est dans `STRATEGY.md` ; la procedure de reproduction dans
`README.md`.

**Reference de production : `vote4_qwen_arbitrated_11way_v30.csv` -- 0.911682805.**

## Famille finale : arbitrage par ligne (3 CRNN + candidats Qwen/VLM)

Tous produits par `scripts/decode_test_vote_qwen_arbitrated_nway.py`. Regle : par ligne, garder le texte
COMPLET du candidat le plus proche (distance d'edition) du consensus des 3 CRNN ; puis vote final
(3 CRNN + candidat retenu, poids 2.5). Un « pool » = liste exacte et **ordonnee** de candidats (a distance
egale, le premier gagne).

| Fichier | Pool | Commande exacte | Score public |
|---|---|---|---|
| `vote4_qwen_arbitrated_v24.csv` | record, stackmix_v1 | `scripts/decode_test_vote_qwen_arbitrated.py` (script dedie a 2 candidats) | 0.906390779 |
| `vote4_qwen_arbitrated_3way_v27.csv` | record, stackmix_v1, soup | `--pool record,stackmix_v1,soup` | 0.906740461 |
| `vote4_qwen_arbitrated_4way_v28.csv` | + stackmix_v2 | `--pool record,stackmix_v1,soup,stackmix_v2` | 0.906826424 |
| `vote4_qwen_arbitrated_7way_v29.csv` | + round2, smooth, production | (defaut, sans option) | 0.90876902 |
| **`vote4_qwen_arbitrated_11way_v30.csv`** | v29 + qwen7b, pseudolabel, qwen_old, grpo | `--extra qwen7b,pseudolabel,qwen_old,grpo` | **0.911682805** |
| `vote4_qwen_arbitrated_12way_v31.csv` | v30 + tridis | `--extra qwen7b,pseudolabel,qwen_old,grpo,tridis` | 0.911553952 |
| `vote4_qwen_arbitrated_12way_r2_v32.csv` | v30 + qwen7b_r2 (Qwen 7B, 3 epochs cumulees) | `--extra qwen7b,pseudolabel,qwen_old,grpo,qwen7b_r2` | 0.911610708 (-0.000072 vs v30, dans le bruit) |
| `vote4_qwen_arbitrated_12way_y1_v33.csv` | v30 + y1 (lignee Qwen 3B from scratch, donnees completes, 5 epoques) | `--extra qwen7b,pseudolabel,qwen_old,grpo,y1` | **0.912080291 (NOUVEAU RECORD, +0.000397 vs v30)** ; 32 lignes changees vs v30 |
| `vote4_compliant_7b_trocr_tridis_v34.csv` | pipeline CONFORME (licences commerciales) : 3 CRNN + 7B r1,r2 + TRIDIS + TrOCR | `--pool qwen7b,qwen7b_r2,tridis,trocr` | 0.903464305 (attendu ~0.906 sur val ; base de reference conforme) |
| `vote4_compliant_5way_q3vl_v35.csv` | pipeline CONFORME : v34 + Qwen3-VL-4B (2 epochs, Apache 2.0) | `--pool qwen7b,qwen7b_r2,trocr,tridis,q3vl` | **0.904680233 (meilleur score CONFORME, +0.001216 vs v34 ; val predisait +0.0000)** ; 98 lignes changees vs v34 |
| `vote4_compliant_5way_q3full_v36.csv` | pipeline CONFORME : v34 + Qwen3-VL-4B entraine complet (4 ep, StackMix, meilleure epoch 3) | `--pool qwen7b,qwen7b_r2,trocr,tridis,q3full` | 0.904509908 (-0.000170 vs v35, dans le bruit ; v35 reste le meilleur conforme) |
| `vote4_compliant_rerank_v37.csv` | pipeline CONFORME : 6 candidats (7B r1,r2, TrOCR, TRIDIS, Qwen3-VL 2ep, Qwen3-VL complet) choisis par RERANKER appris (GBR, 292 lignes val) + vote 3 CRNN + candidat w=2.5 | `scripts/decode_test_vote_compliant_rerank.py` (+ `scripts/rerank_lib.py`) | **0.908134208 (meilleur CONFORME ; +0.003454 vs v35 ; CV predisait +0.0026 a +0.0038)** ; 252 lignes changees vs v35 |
| `vote4_compliant_rerank_mc_v38.csv` | pipeline CONFORME : 7 candidats (+ multicentury fine-tune, val brut 0.1133) choisis par reranker appris + vote 3 CRNN, w=2.5 | `scripts/decode_test_vote_compliant_rerank7.py` (+ `scripts/rerank_lib7.py`) | **0.911137737 (meilleur CONFORME ; +0.003004 vs v37 ; CV predisait +0.004)** ; 259 lignes changees vs v37 |
| `vote4_compliant_rerank_ctc_v39.csv` | v38 + vraisemblance CTC (6 CRNN) comme caracteristiques du reranker | `scripts/decode_test_vote_compliant_rerank9.py` (+ `scripts/rerank_lib9.py`) | 0.911232116 (+0.000094 vs v38, dans le bruit ; CV predisait +0.0012) ; 184 lignes changees vs v38 |
| `vote4_compliant_rerank_mc2_v40.csv` | v38 + multicentury run 2 (graine 11, 10 epochs, val brut 0.1134) comme 8e candidat du reranker | `scripts/finalize_multicentury2.py` (+ `scripts/rerank_lib8.py`) | **0.912108654 (meilleur CONFORME ; +0.000971 vs v38 0.911138) ; CV predisait +0.0020** ; 277 lignes changees vs v39 |
| `vote4_word_reranker_v42.csv` | v41 + reranker de MOT (substitutions, vote entre 11 sources + vraisemblance CTC locale par alignement force, GBR, marge=0.4) applique par-dessus le choix de ligne | `scripts/decode_test_word_reranker.py` (+ `scripts/word_reranker_lib.py`) | **0.913540407 (meilleur CONFORME ; +0.001432 vs v40 0.912109 ; +0.001881 vs v41 0.911660) ; CV predisait +0.0040 sur val propre (plafond oracle +0.0336)** ; 386 lignes changees vs v41 |
| `vote4_word_reranker_v43.csv` | v41 + reranker de MOT v2 (substitutions + INSERTIONS, etiquetage corrige, CTC sur 6 CRNN au lieu de 3, marge=0.05) | `scripts/decode_test_word_reranker.py` (+ `scripts/word_reranker_lib.py` v2) | **0.915446247 (meilleur CONFORME ; +0.001906 vs v42 0.913540 ; +0.003337 vs v40 0.912109) ; CV predisait +0.0037 (plafond oracle +0.0419)** ; 201 lignes changees vs v41 |
| `vote4_word_reranker_v43d.csv` | DETERMINISTIC rebuild of v43 (option lists sorted, independent of PYTHONHASHSEED; identical output under seeds 1 and 2; differs from submitted v43 on 20/1374 lines, 199 lines changed vs v41) | `scripts/decode_test_word_reranker.py` (+ `scripts/word_reranker_lib.py`, run with any PYTHONHASHSEED) | **0.915273264** (-0.000173 vs v43, within noise; reference for the reproducible pipeline) |
| `cand_T_v43_tuned.csv` | v43 pipeline with CV-tuned rerankers (line GBR 100 trees/lr .08/subsample 1.0/leaf 5/half the features; word GBC 200 trees/depth 2/lr .1/subsample .6/leaf 10, margins sub 0 / ins 0.1) | `scripts/run_variant.py line|word --tuned` | **0.915800424** (+0.00035 vs v43) |
| `cand_P_v43_ppzs.csv` | v43 pipeline + zero-shot PP-OCRv6 medium (kraken 7.1, Apache-2.0, no fine-tuning) as a 7th CTC voice in both rerankers | `scripts/extract_ppocr_logits.py` + `scripts/run_variant.py line|word --pp` | **0.917683182 (NEW BEST, +0.00224 vs v43)** |
| `cand_N_v43_nomc.csv` | v43 pipeline WITHOUT candidate `mc` (7 candidates; fully reproducible: every remaining model has saved weights) | `scripts/run_variant.py line|word --nomc` | **0.915203070** (-0.00024 vs v43: dropping mc costs ~nothing on the LB) |
| `cand_PT_v43_pp_tuned.csv` | zero-shot PP-OCRv6 voice + CV-tuned rerankers (8 candidates) | `scripts/run_variant.py line|word --pp --tuned` | **0.918382515 (NEW BEST, +0.0029 vs v43)** |
| `cand_NPT_v43_nomc_pp_tuned.csv` | **reproducible reference**: no `mc` (7 candidates), zero-shot PP-OCRv6 medium as extra CTC voice, CV-tuned rerankers | `scripts/run_variant.py line|word --nomc --pp --tuned` | **0.919035412 (NEW BEST, +0.00065 vs PT; every model has saved weights)** |
| `cand_F2_nomc_pp_ppft_tuned.csv` | NPT + the FINE-TUNED PP-OCRv6 medium (Kaggle run 1, 8 epochs, greedy val CER 0.0639) as an additional CTC voice (zero-shot and fine-tuned voices both present) | `scripts/run_variant.py line|word --nomc --pp --ppft --tuned` | **0.919601706 (NEW BEST, +0.00057 vs NPT)** |
| `cand_F1_nomc_ppft_tuned.csv` | NPT with the FINE-TUNED PP-OCRv6 (run 1) as the CTC voice INSTEAD of the zero-shot one (no mc, tuned) | `scripts/run_variant.py line|word --nomc --ppft --tuned` | **0.918716656** (-0.0003 vs NPT, -0.0009 vs F2: the two voices are complementary, not redundant) |
| `cand_F3_nomc_pp_ppft_pptext_tuned.csv` | F2 + the LM-decoded text of the fine-tuned PP-OCRv6 (run 1, alpha .4 beta 1) as an EIGHTH reranker candidate | `scripts/run_variant.py line|word --nomc --pp --ppft --pptext --tuned` | **0.918538011** (-0.0011 vs F2: the text candidate HURTS) |
| `cand_F5_nomc_pp_ppft2_tuned.csv` | F2 with the run 2 PP-OCRv6 fine-tune (epoch 9, pad 16) as the fine-tuned voice | `scripts/run_variant.py line|word --nomc --pp --ppft --ftdir ppocr_ft_r2 --tuned` | **0.919433439** (-0.0002 vs F2: run 2 = run 1 as a voice) |
| `cand_F6_nomc_pp_ppsmall_ppft_tuned.csv` | F2 + PP-OCRv6 SMALL zero-shot as a third voice | `... --pp --ppsmall --ppft --tuned` | **0.918276802** (-0.0013 vs F2: a third same-family voice hurts) |
| `cand_F7_nomc_pp_ppft2pad0_tuned.csv` | F5 with the run 2 logits extracted with padding 0 instead of 16 | `... --ppft --ftdir ppocr_ft_r2p0 --tuned` | **0.918783320** (-0.0006 vs F5: padding 0 is worse AS A VOICE although greedy CER is ~10% lower) |
| `ens_A_top3_majority.csv` | word-level majority vote of F2+F5+NPT (F2 = anchor and tie-break) | `scripts/build_submission_ensembles.py` | 0.919443016 (-0.0002 vs F2) |
| `ens_B_top5_majority.csv` | word-level majority vote of F2+F5+NPT+F7+F1 | same | **0.919850410 (NEW BEST, +0.00025 vs F2)** |
| `ens_C_all8_majority.csv` | word-level majority vote of all 8 scored variants (F2,F5,NPT,F7,F1,PT,F3,F6) | same | 0.919081771 (-0.0005: weak members dilute) |
| `ens_D_all8_score_weighted.csv` | as C, weights proportional to each file's leaderboard score | same | 0.919234211 (-0.0004) |
| `cand_G1_F2_minus_q3full.csv` | F2 leave-one-out: drop the `q3full` candidate | `scripts/run_variant.py --dropcand q3full` | not submitted alone |
| `cand_G2_F2_minus_v8voice.csv` | F2 leave-one-out: drop the `v8` CTC voice | `scripts/run_variant.py --dropvoice v8` | not submitted alone |
| `ens_E_top5_G1G2_majority.csv` | word-level majority vote of F2+F5+NPT+F7+F1+G1+G2 | `scripts/build_submission_ensembles.py` | 0.919003106 (-0.00085 vs ens_B: G1/G2 HURT the top-5 vote) |
| `ens_F_top3_G1G2_majority.csv` | word-level majority vote of F2+F5+NPT+G1+G2 | same | 0.919210342 (-0.00023 vs ens_A: G1/G2 HURT the top-3 vote too) |
| `ens_G_top3_f8_majority.csv` | word-level majority vote of F8+F5+NPT | same | 0.919562234 (**-0.00273 vs F8 alone: ENSEMBLING F8 WITH NON-FLORENCE2 VARIANTS HURTS**) |
| `ens_H_top5_f8_majority.csv` | word-level majority vote of F8+F5+NPT+F7+F1 | same | 0.919718789 (-0.00257 vs F8 alone, same failure mode) |
| `cand_F9_nomc_pp_ppft_florence2r2_tuned.csv` | F8 with the Florence-2 RUN-2 adapter (6 epochs, standalone val CER 0.0434, better than run 1's 0.0465) instead of run 1 | `scripts/run_variant.py ... --florence2 --florence2dir florence2_ft_r2 --tuned` | 0.920964366 (-0.00133 vs F8: a BETTER standalone reader made a WORSE reranker candidate) |
| `cand_F10_nomc_pp_ppft_florence2both_tuned.csv` | F8 + Florence-2 run 2 as a SECOND, SEPARATE named candidate (`florence2` + `florence2b`) in the SAME reranker, not a post-hoc vote | `scripts/run_variant.py ... --florence2 --florence2both --tuned` | **0.922708731 (BEST, +0.00042 vs F8): run 2 ALONE hurts (F9), but run 1 + run 2 TOGETHER as independent candidates helps** |
| `cand_F11_f10_plus_pptext.csv` | F10 + `ppft_lm` (LM-decoded PP-OCRv6 text) as an 11th candidate | `scripts/run_variant.py ... --pptext --florence2 --florence2both --tuned` | 0.921155188 (-0.00155 vs F10): `ppft_lm` HURTS here too, same as it did alone in F3 -- "more options helps" does NOT generalize to any addition, only to genuinely strong+complementary ones like the dual Florence-2 candidates |
| `cand_F12_f10_charfixed_byt5.csv` | F10's test output run through a byT5-small character-level post-editor (fine-tuned on 20480 SYNTHETIC error-injected pairs from a real character-confusion model, `scripts/build_char_error_model.py` + `scripts/build_charfix_finetune_notebook.py`; 110/1374 lines changed) | Kaggle kernel `barbados-charfix-byt5-small` (GPU, fp32 -- byT5 NaNs in fp16) | 0.921773338 (-0.00093 vs F10), despite real +0.001/+0.003 held-out gains on RAW single-model val predictions (Florence2-r1, PPFT-r1-lm): the corrector does NOT transfer to F10's already-2-stage-reranked output -- see STRATEGY.md |
| `cand_F13_f10_plus_tta.csv` | F10 + a THIRD Florence-2 candidate `florence2c`: run 1's SAME trained adapter, decoded with a different fold jitter (inference only, no extra training, ~20 min on GPU) | `scripts/run_variant.py ... --florence2 --florence2both --florence2tta --tuned` (`scripts/build_florence2_tta_notebook.py`) | **0.923629824 (BEST, +0.00092 vs F10)**: a THIRD independent Florence-2 candidate, even a cheap inference-only one, keeps paying off -- same mechanism as F10 |
| `cand_F14_f13_plus_r3.csv` | F13 + a FOURTH Florence-2 candidate `florence2d`: run 3 (TRAIN_ON_VAL), val-side features proxied from run 1 (no honest val preds of its own) | `scripts/run_variant.py ... --florence2 --florence2both --florence2tta --florence2r3 --tuned` | 0.923012509 (-0.00062 vs F13): the 4-candidate mechanism does NOT keep paying off unconditionally -- run 3's weaker standalone quality AND its proxied (not honest) val-training features both plausibly explain the drop. F13 remains the production choice. |
| `cand_F15_f13_plus_tta2.csv` | F13 + a 5th candidate `florence2e`: run 2's adapter, alt-fold decode (jitter 0.10, seed 13) -- HAS its own honest val preds (unlike florence2d), val CER 0.0473 standalone | `scripts/run_variant.py ... --florence2 --florence2both --florence2tta --florence2tta2 --tuned` | **0.923644138 (BEST, +0.0000143 vs F13)** -- confirmed 2026-09-30 (after an initial mis-report). A 5th candidate, this time with honest val preds (learning from F14's failure mode), edges out F13, but the margin is tiny -- essentially noise-level, not a repeat of F10->F13's clear +0.0009 jump. |
| `cand_F16_f15_plus_tta3.csv` | F15 + a 6th candidate `florence2f`: run 1's adapter again, a THIRD distinct jitter/seed (0.08, seed 23), also honest val preds, val CER 0.0537 standalone | `scripts/run_variant.py ... --florence2 --florence2both --florence2tta --florence2tta2 --florence2tta3 --tuned` | 0.923368601 (-0.00028 vs F15, -0.00026 vs F13) -- confirmed 2026-09-30. 6 candidates (5 Florence-2-family) is past the point of diminishing returns, same lesson as F14. F15 (5 candidates) is the new production best; the "more candidates" mechanism has plateaued. |
| `cand_F17_f13_swap_tta3.csv` | F13 + `florence2f` (tta3) as the 5th candidate, SWAPPING which alt-fold decode is used instead of piling on (skips `florence2e`/tta2 entirely) -- tests whether tta3 alone (val CER 0.0537 standalone, weaker than tta2's 0.0473) does better as a lone 5th addition than tta2 did | `scripts/run_variant.py ... --florence2 --florence2both --florence2tta --florence2tta3 --tuned` (no `--florence2tta2`) | 0.922984633 (-0.00065 vs F13, -0.00066 vs F15, -0.00038 vs even F16) -- confirmed 2026-09-30. WORST of F13/F15/F16/F17. Tells us tta2 specifically carries F15's small gain, not "any honest-val alt-fold" -- tta3 alone actively hurts, and only rides along harmlessly when paired with tta2 (F16). F15 remains the best submission. |
| `cand_F18_f15_plus_phi35v.csv` | F15 + `phi35v` as a 6th candidate: Phi-3.5-vision-instruct LoRA (1 epoch, standalone val score 0.8252, weaker than any Florence-2 candidate but a genuinely DIFFERENT model architecture, not another Florence-2 decode) | `scripts/run_variant.py ... --florence2 --florence2both --florence2tta --florence2tta2 --phi35v --tuned` | 0.921425299 (-0.00222 vs F15, -0.00220 vs F13) -- confirmed 2026-09-30, by far the WORST of F13/F15/F16/F17/F18, a much bigger drop than any candidate-count effect seen before. Diagnosed as NOT a bug (row order correct, phi35v predictions legitimate, not garbled) -- real finding: phi35v at 1 epoch (0.8252 standalone) is a full quality tier below every previous ADDED candidate (all were fine-tuned decodes of an already-~0.90+ model); when the reranker mispicks it (43/1374 lines), the mispick is much costlier than a wrong Florence-2-variant pick. Re-test once phi35v reaches 2-3 epochs (runs 2/3 in progress). |
| `cand_F19_f15_plus_phi35vr2.csv` | F15 + `phi35vr2` (Phi-3.5-vision run 2, 2 epochs, standalone val score 0.8612 -- meaningfully stronger than run 1's 0.8252 used in F18) as a 6th candidate | `scripts/run_variant.py ... --florence2 --florence2both --florence2tta --florence2tta2 --phi35vr2 --tuned` | 0.899961659 (-0.02368 vs F15) -- confirmed 2026-10-01. ROOT CAUSE FOUND (not a "weak candidate" story like F18): `phi35vr2`'s decode produced ONE degenerate repeated-token line ("& & & & ..." x96, 399 chars vs a normal ~60-char line) -- a classic no-repetition-penalty greedy-decode failure. The reranker (trained on only 292 val lines, never saw this failure mode) confidently picked this garbage line, and since the scoring formula is NOT clamped at zero, one catastrophic line disproportionately tanks the whole average. Confirmed via a byte-identical serial rebuild (rules out parallel-build corruption) and by finding the exact degenerate line selected in all of F19/F20/F21. Fix: added `no_repeat_ngram_size=3, repetition_penalty=1.3` to the decode call; re-running inference before any further phi35vr2 submissions. |
| `cand_F20_f13_plus_phi35vr2.csv` | F13 + `phi35vr2` alone as the 5th candidate (no tta2) -- isolates phi35vr2's own effect, same isolation method that separated tta2 from tta3 (F16/F17) | `scripts/run_variant.py ... --florence2 --florence2both --florence2tta --phi35vr2 --tuned` | 0.899675943 (-0.02395 vs F15) -- confirmed 2026-10-01. Same root cause as F19 (the degenerate line was picked here too). |
| `cand_F20b_f13_plus_phi35vr2_clean.csv` | Same recipe as F20, but with the SANITIZED `phi35vr2` candidate (degenerate line collapsed) -- recovery analogous to F19->F19b | `scripts/run_variant.py ... --florence2 --florence2both --florence2tta --phi35vr2 --tuned` (candidate data pre-sanitized) | 0.922718261 (-0.00093 vs F15) -- confirmed 2026-10-01. CONFIRMS phi35vr2 (even sanitized, even alone without tta2) does NOT add value to the ensemble. Combined with F18/F19/F19b, the phi35v*-family is now CLOSED as a reranker-candidate lever -- no configuration of it has beaten F15. |
| `cand_F21_f15_plus_phi35vr2_plus_tta3.csv` | F15 + `phi35vr2` + `florence2f` (tta3) -- 7 candidates total, the maximal combo tried this session | `scripts/run_variant.py ... --florence2 --florence2both --florence2tta --florence2tta2 --florence2tta3 --phi35vr2 --tuned` | 0.899391116 (-0.02425 vs F15) -- confirmed 2026-10-01. Same root cause as F19/F20. |
| `cand_F19b_f15_plus_phi35vr2_clean.csv` | Same recipe as F19 (F15 + `phi35vr2`), but `phi35vr2`'s test predictions SANITIZED first (`scripts/sanitize_degenerate_preds.py` collapsed the one degenerate repeated-token line to a short honest stand-in) -- isolates whether F19's catastrophic drop was PURELY that one bad line | `scripts/run_variant.py ... --florence2 --florence2both --florence2tta --florence2tta2 --phi35vr2 --tuned` (candidate data pre-sanitized) | 0.923003978 (-0.00064 vs F15) -- confirmed 2026-10-01. CONFIRMS THE DIAGNOSIS: sanitizing the single degenerate line took the score from catastrophic (~0.899, F19) back to the normal range (same magnitude as F16/F17/F18's small losses), proving the ONE bad line was the entire cause of F19/F20/F21's collapse, not a deeper problem with phi35vr2 itself. |
| `ens_I_f8_f2_top5_majority.csv` | word-level majority vote of F8+F2+F5+NPT+F7+F1 | same | 0.919084261 (-0.00321 vs F8 alone, worst of the three) |
| `cand_F8s1_seed7.csv` | F8 rebuilt with a different line/word reranker seed (`--lseed 7 --wseed 7`) | `scripts/run_variant.py ... --florence2 --lseed 7 --wseed 7` | 0.921557483 (-0.00073 vs F8: ordinary seed variance, NOT the ensembling failure above) |
| `cand_F8_nomc_pp_ppft_florence2_tuned.csv` | F2 + Florence-2 LoRA (line-folded, own Kaggle GPU fine-tune, val CER 0.0465 beam-3) as a 9th candidate | `scripts/run_variant.py line\|word --nomc --pp --ppft --florence2 --tuned` | **0.922289467 (NEW BEST, +0.00269 vs F2, +0.00244 vs ens_B)** |
| `vote4_qwen_arbitrated_word_v26.csv` | record, stackmix_v1, arbitrage MOT par MOT | `scripts/decode_test_vote_qwen_arbitrated_word.py` | 0.903045889 (echec, ligne entiere meilleure) |

Commande complete : `python scripts/decode_test_vote_qwen_arbitrated_nway.py <options> --out submissions/<nom>.csv`.
Verification de reproductibilite (v27, v30) : voir la section « Verification » de `README.md`.

## Un seul Qwen dans le vote a 4 (3 CRNN + 1 Qwen, poids 2.5)

| Fichier | Qwen utilise | Script | Score public |
|---|---|---|---|
| `vote4_qwen5_v11.csv` | Qwen 3B « production » : checkpoint a **4 epochs** (best quick-val CER 0.0526) | `decode_test_vote4.py` | 0.898340 |
| `vote4_qwen_pseudolabel_v13.csv` | Qwen 3B a **5 epochs** (4 + 1 epoch avec 166 pseudo-labels), appele « round 7 » ; **parent direct du record** | `decode_test_vote4_qwen_pseudolabel.py` | 0.899632 |
| `vote4_qwen_fulldata_v16.csv` | record : 7 epochs, entrainement integral | `decode_test_vote4_qwen_fulldata.py` (*) | 0.903075 |
| `vote4_qwen_fulldata_r2_v18.csv` | round 2 : 9 epochs (rounds chaines) | `decode_test_vote4_qwen_fulldata.py` | 0.901609079 |
| `vote4_qwen_smooth_v19.csv` | smooth : 10 epochs, un seul schedule | `decode_test_vote4_qwen_smooth.py` | 0.900419871 |
| `vote4_qwen_stackmix_native_v20.csv` | StackMix natif v1 (800 lignes) | `decode_test_vote4_qwen_stackmix_native.py` | 0.902799518 |
| `vote4_qwen_stackmix_native_v2_v21.csv` | StackMix natif v2 (2000 lignes) | `decode_test_vote4_qwen_stackmix_v2.py` | 0.902643592 |
| `vote4_qwen_soup_v23.csv` | soup (fusion exacte record + stackmix v1) | `decode_test_vote4_qwen_soup.py` | n/c (score non communique) |
| `vote4_crnn_fulldata_v17.csv` | record, mais CRNN v13 en entrainement integral | `decode_test_vote4_crnn_fulldata.py` | 0.899358888 (echec) |

(*) Ce script a ete reutilise par simple edition des constantes `QWEN_SUB` / `OUT` (v16 puis v18) : son etat
actuel pointe sur v18. Pour regenerer v16 : `QWEN_SUB = notebooks/kaggle_output_qwen_fulldata_ibrahim/qwen_fulldata_test_preds.csv`.

## Autres votes

| Fichier | Contenu | Script | Score public |
|---|---|---|---|
| `vote5_qwen_dual_v22.csv` | 3 CRNN + record et stackmix_v1 a poids egaux 1.25 | `decode_test_vote5_qwen_dual.py` | n/c (score non communique) |
| `vote5_tridis_v14.csv` | vote a 4 (Qwen « production » 4 epochs) + TRIDIS | `decode_test_vote5_tridis.py` | 0.894796 (echec) |
| `vote5_qwen7b_v15.csv` | vote a 4 (Qwen « production » 4 epochs) + Qwen 7B | `decode_test_vote5_qwen7b.py` | 0.897210 (echec) |
| `qwen_grpo_round2_v12.csv` | Qwen 3B apres GRPO (seul, sans vote) | notebook GRPO test | 0.877729 (echec) |

## CRNN seuls (historique)

| Fichier | Contenu | Score public |
|---|---|---|
| `crnn_baseline_v1_cer0.081.csv` | CRNN h=64, decodage glouton | 0.8151 |
| `crnn_beam_v2_cer0.0807.csv` | + beam search sans modele de langue | n/c |
| `crnn_lm_v3.csv` | h=64 + LM caractere (alpha 0.8, beta 1.5) | 0.8693 |
| `crnn_h96_lm_v4.csv` | h=96 + LM | 0.8729 |
| `crnn_h96_lm_v5_retuned.csv` | h=96 + LM re-regle (alpha 0.6, beta 1.5) | 0.8732 |
| `crnn_stackmix_lm_v6.csv` | h=96 + StackMix 96px + LM | 0.8773 |
| `crnn_lm_v7_badid_fixed.csv` | v6 avec split recalcule (regression, piege du split) | 0.8744 |
| `crnn_tta_v8.csv` | TTA + vote positionnel | 0.880955 |
| `crnn_ensemble3_v9.csv` | vote de 3 CRNN, sans hyperparametre | 0.885189 |

## Numerotation

Pas de `v10` (c'est un modele CRNN, jamais soumis seul) ni de `v25` (jamais construit). Les fichiers listes
ci-dessus sont tous presents dans `submissions/`.
| `cand_F22_f15_plus_internvl35.csv` | F15 + `internvl35` as a 6th candidate: InternVL3.5-2B LoRA (4 epochs, native transformers integration, val score 0.8660 -- the BEST standalone candidate this session, after sanitizing 2/475 degenerate lines) | `scripts/run_variant.py ... --florence2 --florence2both --florence2tta --florence2tta2 --internvl35 --tuned` | 0.921147548 (-0.00250 vs F15) -- confirmed 2026-10-01. Surprising: the BEST standalone candidate added this session still underperforms as a 6th candidate, same pattern as F16-F20b. Strengthens the hypothesis that F15's 5-candidate reranker (292 training lines) is saturated -- ANY 6th addition hurts regardless of that candidate's own quality, not just weak ones. Next test: internvl35 in a smaller/isolated base (e.g. F13 + internvl35 alone, no tta2) rather than piled onto F15. |
