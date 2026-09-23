"""Teste l'integration du Qwen 7B (round 1, 2 epochs, val officiel final=0.1411 -- inconclusif,
voir STRATEGY.md) dans le vote de production, protocole identique a
analyze_new_model_complementarity.py : complementarite avec Qwen 3B, puis vote a 5 (3 CRNN +
Qwen 3B + Qwen 7B) avec poids choisi sur hold-out A, mesure+bootstrap sur B.

Meme prudence deja appliquee a TrOCR/TRIDIS : le 7B seul est individuellement plus faible que le
3B sur la validation officielle (0.1411 vs 0.1128), mais le protocole verifie si son ajout au
vote apporte quand meme un gain par complementarite (comme TRIDIS l'a suggere en interne avant
d'etre refute par le leaderboard) -- decision sur preuve, pas sur le score individuel seul.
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
QWEN3B_VAL = ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv"
QWEN7B_VAL = ROOT / "notebooks/kaggle_output_qwen7b_finetune/qwen7b_val_preds.csv"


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

    q3 = pd.read_csv(QWEN3B_VAL)
    qwen3b = dict(zip(q3.ID, q3.Target.fillna("").astype(str)))
    q7 = pd.read_csv(QWEN7B_VAL)
    qwen7b = dict(zip(q7.ID, q7.Target.fillna("").astype(str)))

    common = [i for i in ref if all(i in crnn_preds[n] for n in CRNNS) and i in qwen3b and i in qwen7b]
    print(f"{len(common)} lignes communes (val fige)")
    refs = {i: ref[i] for i in common}

    def cer1(pred, r):
        return edit_distance(list(pred), list(r)) / max(len(r), 1)

    def is_wrong(pred, r):
        return pred.strip() != r.strip()

    print(f"\n=== Complementarite Qwen7B <-> Qwen3B (sur {len(common)} ex.) ===")
    q3_wrong = [i for i in common if is_wrong(qwen3b[i], refs[i])]
    q7_wrong = [i for i in common if is_wrong(qwen7b[i], refs[i])]
    print(f"Qwen3B se trompe sur {len(q3_wrong)}/{len(common)}")
    print(f"Qwen7B se trompe sur {len(q7_wrong)}/{len(common)}")
    if q3_wrong:
        fixed = sum(1 for i in q3_wrong if not is_wrong(qwen7b[i], refs[i]))
        print(f"P(Qwen7B correct | Qwen3B faux) = {fixed}/{len(q3_wrong)} = {fixed/len(q3_wrong)*100:.1f}%")

    def score(idx, mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in idx], [refs[i] for i in idx])
        return 0.5 * c + 0.5 * w

    print(f"\n=== Scores individuels ===")
    print(f"  Qwen3B : {score(common, qwen3b):.4f}")
    print(f"  Qwen7B : {score(common, qwen7b):.4f}")

    def vote4(idx, w_qwen=2.5):
        return {i: consensus_vote([crnn_preds[n][i] for n in CRNNS] + [qwen3b[i]],
                                   weights=[1.0, 1.0, 1.0, w_qwen]) for i in idx}

    def vote5(idx, w_q3, w_q7):
        return {i: consensus_vote([crnn_preds[n][i] for n in CRNNS] + [qwen3b[i], qwen7b[i]],
                                   weights=[1.0, 1.0, 1.0, w_q3, w_q7]) for i in idx}

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common))
    A = [common[k] for k in perm[:len(common)//2]]
    B = [common[k] for k in perm[len(common)//2:]]

    print(f"\n=== Vote a 5 (3 CRNN + Qwen3B + Qwen7B) -- poids choisi sur A ({len(A)}), mesure sur B ({len(B)}) ===")
    cands = {}
    for w_q3 in (1.5, 2.0, 2.5, 3.0):
        for w_q7 in (0.5, 1.0, 1.5, 2.0):
            cands[(w_q3, w_q7)] = vote5(A, w_q3, w_q7)
    best_key = min(cands, key=lambda k: score(A, cands[k]))
    print(f"poids choisis sur A : w_qwen3b={best_key[0]}, w_qwen7b={best_key[1]}")

    v4_B = vote4(B, 2.5)
    v5_B = vote5(B, *best_key)
    s4, s5 = score(B, v4_B), score(B, v5_B)
    print(f"vote4 (production)         sur B : {s4:.4f}")
    print(f"vote5 (+Qwen7B)             sur B : {s5:.4f}  ({(s4-s5)/s4*100:+.2f}%)")

    ce4 = np.array([edit_distance(list(v4_B[i]), list(refs[i])) for i in B]); cl = np.array([max(len(refs[i]),1) for i in B])
    we4 = np.array([edit_distance(v4_B[i].split(), refs[i].split()) for i in B]); wl = np.array([max(len(refs[i].split()),1) for i in B])
    ce5 = np.array([edit_distance(list(v5_B[i]), list(refs[i])) for i in B])
    we5 = np.array([edit_distance(v5_B[i].split(), refs[i].split()) for i in B])

    rng2 = np.random.default_rng(7)
    n = len(B)
    diffs = np.empty(2000)
    for b in range(2000):
        idx = rng2.integers(0, n, size=n)
        f4 = 0.5*(ce4[idx].sum()/cl[idx].sum()) + 0.5*(we4[idx].sum()/wl[idx].sum())
        f5 = 0.5*(ce5[idx].sum()/cl[idx].sum()) + 0.5*(we5[idx].sum()/wl[idx].sum())
        diffs[b] = f4 - f5

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_no_gain = float((diffs <= 0).mean())
    print(f"\nIC95% du gain (bootstrap n=2000) : [{lo:+.4f}, {hi:+.4f}]")
    print(f"P(vote5 pas meilleur) : {p_no_gain:.3f}")
    if lo > 0:
        print(">>> GAIN SIGNIFICATIF")
    else:
        print(">>> NON significatif sur cette seule preuve -- soumission possible quand meme pour lecture leaderboard")

    print(f"\npoids retenus pour la construction du candidat test : w_qwen3b={best_key[0]}, w_qwen7b={best_key[1]}")


if __name__ == "__main__":
    main()
