"""Teste l'impact du nouveau Qwen (round pseudo-labeling, 166 lignes test ajoutees) en le
SUBSTITUANT au Qwen de production dans le vote4 (3 CRNN + Qwen, poids 2.5) -- pas en l'ajoutant
comme votant supplementaire. Question : meme si Qwen seul a regresse individuellement (final
0.1128 -> 0.1165, +3.28% relatif), est-ce que le VOTE en entier est quand meme impacte
positivement, negativement, ou reste neutre ? Protocole hold-out+bootstrap standard (poids fixe
a 2.5, deja valide -- pas de reglage ici, on isole une seule question : substitution oui/non).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                   # noqa: E402
from split import split_train_val            # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance  # noqa: E402
from decode_lm import beam_search_lm         # noqa: E402
from tta import consensus_vote               # noqa: E402

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",     0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",      0.8, 0.0),
}
QWEN_PROD_VAL = ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv"
QWEN_NEW_VAL = ROOT / "notebooks/kaggle_output_qwen_pseudolabel/qwen_val_preds.csv"
W_QWEN = 2.5


def main():
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    crnn_preds = {}
    for name, (d, alpha, beta) in CRNNS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "val_logits.npz")
        crnn_preds[name] = {i: beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                               beta=beta, beam_width=24, top_k=8)
                             for i in data.files}

    q_prod = pd.read_csv(QWEN_PROD_VAL)
    qwen_prod = dict(zip(q_prod.ID, q_prod.Target.fillna("").astype(str)))
    q_new = pd.read_csv(QWEN_NEW_VAL)
    qwen_new = dict(zip(q_new.ID, q_new.Target.fillna("").astype(str)))

    common = [i for i in ref if all(i in crnn_preds[n] for n in CRNNS) and i in qwen_prod and i in qwen_new]
    print(f"{len(common)} lignes communes (val fige)")
    refs = {i: ref[i] for i in common}

    def score(idx, mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in idx], [refs[i] for i in idx])
        return 0.5 * c + 0.5 * w

    def vote_with(qwen_map, idx):
        return {i: consensus_vote([crnn_preds[n][i] for n in CRNNS] + [qwen_map[i]],
                                   weights=[1.0, 1.0, 1.0, W_QWEN]) for i in idx}

    print(f"\n=== Scores individuels Qwen (sur {len(common)} ex. communs) ===")
    print(f"  Qwen production (round-6)      : {score(common, qwen_prod):.4f}")
    print(f"  Qwen + pseudo-labels (round-7) : {score(common, qwen_new):.4f}")

    print(f"\n=== Vote4 : production vs substitution (poids Qwen={W_QWEN}, deja valide) ===")
    v_prod_full = vote_with(qwen_prod, common)
    v_new_full = vote_with(qwen_new, common)
    print(f"  vote4 (Qwen production)      : {score(common, v_prod_full):.4f}")
    print(f"  vote4 (Qwen + pseudo-labels) : {score(common, v_new_full):.4f}")

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common))
    B = [common[k] for k in perm[len(common)//2:]]

    v_prod_B = vote_with(qwen_prod, B)
    v_new_B = vote_with(qwen_new, B)
    s_prod_B, s_new_B = score(B, v_prod_B), score(B, v_new_B)
    print(f"\n=== Hold-out (B, {len(B)} lignes) ===")
    print(f"  vote4 (Qwen production)      sur B : {s_prod_B:.4f}")
    print(f"  vote4 (Qwen + pseudo-labels) sur B : {s_new_B:.4f}  ({(s_prod_B-s_new_B)/s_prod_B*100:+.2f}%)")

    ce_prod = np.array([edit_distance(list(v_prod_B[i]), list(refs[i])) for i in B]); cl = np.array([max(len(refs[i]),1) for i in B])
    we_prod = np.array([edit_distance(v_prod_B[i].split(), refs[i].split()) for i in B]); wl = np.array([max(len(refs[i].split()),1) for i in B])
    ce_new = np.array([edit_distance(list(v_new_B[i]), list(refs[i])) for i in B])
    we_new = np.array([edit_distance(v_new_B[i].split(), refs[i].split()) for i in B])

    rng2 = np.random.default_rng(7)
    n = len(B)
    diffs = np.empty(2000)
    for b in range(2000):
        idx = rng2.integers(0, n, size=n)
        f_prod = 0.5*(ce_prod[idx].sum()/cl[idx].sum()) + 0.5*(we_prod[idx].sum()/wl[idx].sum())
        f_new = 0.5*(ce_new[idx].sum()/cl[idx].sum()) + 0.5*(we_new[idx].sum()/wl[idx].sum())
        diffs[b] = f_prod - f_new  # positif = substitution meilleure

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_no_gain = float((diffs <= 0).mean())
    print(f"\nIC95% du gain de la substitution (bootstrap n=2000) : [{lo:+.4f}, {hi:+.4f}]")
    print(f"P(substitution pas meilleure) : {p_no_gain:.3f}")
    if lo > 0:
        print(">>> GAIN SIGNIFICATIF : substituer ce nouveau Qwen est justifie")
    elif hi < 0:
        print(">>> DEGRADATION SIGNIFICATIVE : ne PAS substituer, le vote de production reste meilleur")
    else:
        print(">>> NON significatif : ne pas substituer sur cette seule preuve")


if __name__ == "__main__":
    main()
