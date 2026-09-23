"""Applique le reranker de MOT v2 (substitutions + insertions, 6 CRNN pour la CTC, etiquettes CORRIGEES --
scripts/word_reranker_lib.py) au-dessus de la meilleure soumission conforme connue
(submissions/vote4_compliant_rerank_ctc8_v41.csv), sur le VRAI test (1374 lignes).

Config retenue par validation croisee (scratchpad_ctc6.py) : sub+ins, 6 CRNN (CRALL), marge 0.05,
score CV 0.92200 (+0.00369 vs base 0.91831 ; v42 -- etiquettes avec bogue, sub seule, 3 CRNN -- etait a +0.00402).
Les suppressions sont ECARTEES (confirme inactives : 197 exemples sur 292 lignes, aucun effet mesure).

Le modele est entraine sur les 292 lignes val COMPLETES (comme le reranker de ligne en production). Les 3 CRNN
de l'arbitrage sont RE-DECODES sur le test avec exactement les parametres de production ; les 3 CRNN
supplementaires (v9, v8, xheight) n'interviennent que pour la CTC (pas de decodage de texte necessaire, juste
leurs logits deja disponibles).

Usage : python scripts/decode_test_word_reranker.py --out submissions/vote4_word_reranker_v43.csv
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src")); sys.path.insert(0, str(ROOT))
from split import split_train_val                     # noqa: E402
from tta import consensus_vote                        # noqa: E402
from lm import CharNgramLM                              # noqa: E402
from decode_lm import beam_search_lm                     # noqa: E402
import analyze_error_budget as E                         # noqa: E402
import rerank_lib10 as LR                                 # noqa: E402
import word_reranker_lib as W                               # noqa: E402
from decode_test_vote_qwen_arbitrated_nway import ALL_CANDIDATES, MODELS, BEAM, TOP_K, ORDER, BACKOFF, BAD_IDS  # noqa: E402

R = ROOT.parent
KINDS = ("sub", "ins")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--base", default="submissions/vote4_compliant_rerank_ctc8_v41.csv")
    args = ap.parse_args()
    W.WORD_CTC_CRNNS = LR.CRALL   # 6 CRNN pour la CTC (au lieu des 3 de l'arbitrage)

    # ---------- 1) reranker entraine sur les 292 lignes val COMPLETES ----------
    tr, va = split_train_val(str(R / "data/raw/Train.csv")); ref = dict(zip(va.ID, va.Target.astype(str)))
    P = {k: E.load(p) for k, p in LR.VAL.items()}
    crnn = pickle.load(open(R / "scratchpad_cache_val_crnn.pkl", "rb"))
    val_ids = [i for i in crnn["v13"] if all(i in P[k] for k in LR.NAMES)]
    line_models = LR.train()
    cons = {i: consensus_vote([crnn[n][i] for n in W.CRNNS], weights=[1, 1, 1]) for i in val_ids}
    TL_val = {n: np.load(R / f"notebooks/kaggle_output_{n}/val_logits.npz") for n in LR.CRALL}
    base_val = {}
    for i in val_ids:
        texts = {k: P[k][i] for k in LR.NAMES}; crn = {n: crnn[n][i] for n in W.CRNNS}
        lps = {n: LR.lsm(TL_val[n][i]) for n in LR.CRALL if i in TL_val[n].files}
        k = LR.pick(line_models, texts, crn, cons[i], lps) if len(lps) == len(LR.CRALL) else min(
            LR.NAMES, key=lambda n: W._nd(texts[n], cons[i]))
        base_val[i] = consensus_vote([crnn[n][i] for n in W.CRNNS] + [texts[k]], weights=[1, 1, 1, 2.5])
    vocab = W._load_train_vocab()
    lines_val = W.build_lines(val_ids, base_val, P, crnn, ref_texts=ref)
    val_logits_word = {n: np.load(W._LR10.CRDIR[n] / "val_logits.npz") for n in W.WORD_CTC_CRNNS}
    W.attach_ctc_lines(lines_val, val_logits_word)
    models = W.train_models(lines_val, vocab, kinds=KINDS)
    for kind in KINDS:
        n = sum(len(ld["slots"][kind]) for ld in lines_val.values())
        print(f"reranker de mot '{kind}' : entraine sur {n} cases (292 lignes val)", flush=True)

    # ---------- 2) base test = meilleure soumission conforme connue ----------
    base_df = pd.read_csv(R / args.base); base_df.columns = [c.strip() for c in base_df.columns]
    base_test = dict(zip(base_df.ID, base_df.Target.fillna("").astype(str)))
    print(f"base test chargee : {args.base} ({len(base_test)} lignes)", flush=True)

    # ---------- 3) candidats VLM test ----------
    cand_test = {k: E.load(str(ALL_CANDIDATES[k])) for k in LR.NAMES}

    # ---------- 4) CRNN test RE-DECODES (les 3 de l'arbitrage) avec les memes parametres que la production ----------
    train_full = pd.read_csv(R / "data/raw/Train.csv"); train_full = train_full[~train_full.ID.isin(BAD_IDS)]
    lmm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(train_full.Target.astype(str).tolist())
    crnn_test = {}
    for name, (d, alpha, beta) in MODELS.items():
        vocab_c = json.load(open(R / d / "vocab.json", encoding="utf-8"))
        data = np.load(R / d / "test_logits.npz")
        out = {tid: beam_search_lm(data[tid].astype(np.float32), vocab_c, lm=lmm, alpha=alpha, beta=beta,
                                    beam_width=BEAM, top_k=TOP_K) for tid in data.files}
        crnn_test[name] = out
        print(f"  CRNN {name} redecodee sur le test : {len(out)} lignes", flush=True)
    test_ids = [i for i in base_test if all(i in cand_test[k] for k in LR.NAMES) and all(i in crnn_test[n] for n in W.CRNNS)]
    print(f"{len(test_ids)}/{len(base_test)} lignes test avec tous les candidats disponibles", flush=True)

    # ---------- 5) cases + CTC (6 CRNN) sur le test, application de la regle validee ----------
    lines_test = W.build_lines(test_ids, base_test, cand_test, crnn_test, ref_texts=None)
    test_logits_word = {n: np.load(W._LR10.CRDIR[n] / "test_logits.npz") for n in W.WORD_CTC_CRNNS}
    W.attach_ctc_lines(lines_test, test_logits_word)
    for kind in KINDS:
        n = sum(len(ld["slots"][kind]) for ld in lines_test.values())
        print(f"{n} cases '{kind}' sur le test ({n/len(test_ids):.2f}/ligne)", flush=True)

    out_text = dict(base_test); n_changed = 0
    for i in test_ids:
        new = W.apply_line(lines_test[i], models, vocab, margin=args.margin, kinds=KINDS)
        if new != base_test[i]:
            n_changed += 1
        out_text[i] = new
    print(f"{n_changed}/{len(test_ids)} lignes modifiees (marge={args.margin})", flush=True)

    sample = pd.read_csv(R / "data/raw/SampleSubmission.csv")
    sub = sample[["ID"]].copy(); sub["Target"] = sub.ID.map(out_text).fillna("")
    out_path = R / args.out; out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    print(f"\necrit {out_path} : {len(sub)} lignes, {int((sub.Target=='').sum())} vides")
    diff = int((sub.set_index('ID').Target.reindex(base_df.ID).fillna('') != base_df.set_index('ID').Target.fillna('')).sum())
    print(f"differe de {args.base} sur {diff}/{len(base_df)} lignes ({100*diff/len(base_df):.1f}%)")


if __name__ == "__main__":
    main()
