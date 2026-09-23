"""Verifie si TrOCR et TRIDIS fine-tunes (tous deux bases sur trocr-large-handwritten, donc
possiblement correles) sont suffisamment complementaires L'UN DE L'AUTRE pour justifier un vote
a 6 (3 CRNN + Qwen + TrOCR + TRIDIS), apres que chacun seul (vs Qwen) ait echoue le test de
significativite (TrOCR : -0.89%, P=0.587 ; TRIDIS : +2.78% mais P=0.273, IC95% traverse zero).

Deux questions :
1. P(TRIDIS correct | TrOCR faux) et inversement -- s'ils font les memes erreurs (heritees de
   l'architecture partagee), les combiner n'apporte rien de plus que d'en garder un seul.
2. Vote a 6 (3 CRNN + Qwen + TrOCR + TRIDIS) : gain reel sur hold-out + bootstrap, meme protocole
   que pour le vote a 5 (poids choisi sur une moitie, mesure sur l'autre).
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
QWEN_VAL = ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv"
TROCR_VAL = ROOT / "notebooks/kaggle_output_trocr_final/trocr_val_preds.csv"
TRIDIS_VAL = ROOT / "notebooks/kaggle_output_tridis_recover/tridis_val_preds.csv"


def main():
    trocr_df = pd.read_csv(TROCR_VAL)
    trocr_preds_all = dict(zip(trocr_df.ID, trocr_df.Target.fillna("").astype(str)))
    tridis_df = pd.read_csv(TRIDIS_VAL)
    tridis_preds_all = dict(zip(tridis_df.ID, tridis_df.Target.fillna("").astype(str)))

    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    common0 = [i for i in trocr_preds_all if i in tridis_preds_all]
    crnn_preds = {}
    for name, (d, alpha, beta) in CRNNS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "val_logits.npz")
        crnn_preds[name] = {i: beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                               beta=beta, beam_width=24, top_k=8)
                             for i in common0 if i in data.files}

    q = pd.read_csv(QWEN_VAL)
    qwen_preds = dict(zip(q.ID, q.Target.fillna("").astype(str)))

    common = [i for i in common0 if all(i in crnn_preds[n] for n in CRNNS) and i in qwen_preds]
    print(f"{len(common)} IDs communs aux 3 CRNN + Qwen + TrOCR + TRIDIS")
    refs = {i: ref[i] for i in common}

    def is_wrong(pred, r):
        return pred.strip() != r.strip()

    trocr_wrong = [i for i in common if is_wrong(trocr_preds_all[i], refs[i])]
    tridis_wrong = [i for i in common if is_wrong(tridis_preds_all[i], refs[i])]
    print(f"\n=== Complementarite mutuelle TrOCR <-> TRIDIS (sur {len(common)} ex.) ===")
    print(f"TrOCR se trompe sur {len(trocr_wrong)}/{len(common)}")
    print(f"TRIDIS se trompe sur {len(tridis_wrong)}/{len(common)}")
    if trocr_wrong:
        fixed = sum(1 for i in trocr_wrong if not is_wrong(tridis_preds_all[i], refs[i]))
        print(f"P(TRIDIS correct | TrOCR faux) = {fixed}/{len(trocr_wrong)} = {fixed/len(trocr_wrong)*100:.1f}%")
    if tridis_wrong:
        fixed2 = sum(1 for i in tridis_wrong if not is_wrong(trocr_preds_all[i], refs[i]))
        print(f"P(TrOCR correct | TRIDIS faux) = {fixed2}/{len(tridis_wrong)} = {fixed2/len(tridis_wrong)*100:.1f}%")
    both_wrong = set(trocr_wrong) & set(tridis_wrong)
    print(f"les deux se trompent ensemble sur {len(both_wrong)} lignes "
          f"({len(both_wrong)/max(len(trocr_wrong),1)*100:.1f}% des erreurs TrOCR, "
          f"{len(both_wrong)/max(len(tridis_wrong),1)*100:.1f}% des erreurs TRIDIS)")

    def score(idx, mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in idx], [refs[i] for i in idx])
        return 0.5 * c + 0.5 * w

    def vote4(idx, w_qwen=2.5):
        return {i: consensus_vote([crnn_preds[n][i] for n in CRNNS] + [qwen_preds[i]],
                                   weights=[1.0, 1.0, 1.0, w_qwen]) for i in idx}

    def vote6(idx, w_qwen, w_trocr, w_tridis):
        return {i: consensus_vote(
            [crnn_preds[n][i] for n in CRNNS] + [qwen_preds[i], trocr_preds_all[i], tridis_preds_all[i]],
            weights=[1.0, 1.0, 1.0, w_qwen, w_trocr, w_tridis]) for i in idx}

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common))
    A = [common[k] for k in perm[:len(common)//2]]
    B = [common[k] for k in perm[len(common)//2:]]

    print(f"\n=== Vote a 6 (3 CRNN + Qwen + TrOCR + TRIDIS) -- poids sur A ({len(A)}), mesure sur B ({len(B)}) ===")
    cands = {}
    for w_qwen in (1.5, 2.0, 2.5):
        for w_trocr in (0.5, 1.0, 1.5):
            for w_tridis in (0.5, 1.0, 1.5, 2.0):
                cands[(w_qwen, w_trocr, w_tridis)] = vote6(A, w_qwen, w_trocr, w_tridis)
    best_key = min(cands, key=lambda k: score(A, cands[k]))
    print(f"poids choisis sur A : w_qwen={best_key[0]}, w_trocr={best_key[1]}, w_tridis={best_key[2]}")

    v4_B = vote4(B, 2.5)
    v6_B = vote6(B, *best_key)
    s4, s6 = score(B, v4_B), score(B, v6_B)
    print(f"vote4 (production)   sur B : {s4:.4f}")
    print(f"vote6 (+TrOCR+TRIDIS) sur B : {s6:.4f}  ({(s4-s6)/s4*100:+.2f}%)")

    ce4 = np.array([edit_distance(list(v4_B[i]), list(refs[i])) for i in B]); cl4 = np.array([max(len(refs[i]),1) for i in B])
    we4 = np.array([edit_distance(v4_B[i].split(), refs[i].split()) for i in B]); wl4 = np.array([max(len(refs[i].split()),1) for i in B])
    ce6 = np.array([edit_distance(list(v6_B[i]), list(refs[i])) for i in B]); cl6 = cl4
    we6 = np.array([edit_distance(v6_B[i].split(), refs[i].split()) for i in B]); wl6 = wl4

    rng2 = np.random.default_rng(7)
    n = len(B)
    diffs = np.empty(2000)
    for b in range(2000):
        idx = rng2.integers(0, n, size=n)
        f4 = 0.5*(ce4[idx].sum()/cl4[idx].sum()) + 0.5*(we4[idx].sum()/wl4[idx].sum())
        f6 = 0.5*(ce6[idx].sum()/cl6[idx].sum()) + 0.5*(we6[idx].sum()/wl6[idx].sum())
        diffs[b] = f4 - f6

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_no_gain = float((diffs <= 0).mean())
    print(f"\nIC95% du gain (bootstrap n=2000) : [{lo:+.4f}, {hi:+.4f}]")
    print(f"P(vote6 pas meilleur) : {p_no_gain:.3f}")
    if lo > 0:
        print(">>> GAIN SIGNIFICATIF : integrer TrOCR+TRIDIS au vote est justifie")
    else:
        print(">>> NON significatif : ne pas integrer TrOCR+TRIDIS ensemble sur cette seule preuve")


if __name__ == "__main__":
    main()
