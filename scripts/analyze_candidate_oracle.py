"""Valeur marginale de chaque candidat pour un SELECTEUR PARFAIT (oracle), sur les 475 lignes du val, avec les
seuls candidats non contamines. Sans CRNN, sans referent : on mesure ce qu'un choix parfait ligne par ligne
gagnerait, et ce que chaque candidat y apporte.

Pour chaque candidat : taux de lignes exactes, nombre de lignes ou il est le SEUL a etre exact, et la perte
d'oracle quand on le retire du pool. Un candidat a forte valeur d'oracle mais peu utilise en arbitrage signale un
probleme de SELECTION ; un candidat a valeur d'oracle nulle est redondant (aucun selecteur ne peut l'exploiter).
Metrique : 0.5*CER + 0.5*WER micro-moyennes (officielle), texte du candidat choisi seul (sans vote).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from split import split_train_val                            # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance   # noqa: E402

CANDS = {
    "production":  "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv",
    "pseudolabel": "notebooks/kaggle_output_qwen_pseudolabel/qwen_val_preds.csv",
    "grpo":        "notebooks/kaggle_output_grpo_eval_r2/qwen_val_preds.csv",
    "qwen_old":    "notebooks/kaggle_output_qwen/qwen_val_preds.csv",
    "qwen7b_r1":   "notebooks/kaggle_output_qwen7b_finetune/qwen7b_val_preds.csv",
    "qwen7b_r2":   "notebooks/kaggle_output_qwen7b_round2/qwen7b_val_preds.csv",
    "tridis":      "notebooks/kaggle_output_tridis_recover/tridis_val_preds.csv",
    "trocr":       "notebooks/kaggle_output_trocr_final/trocr_val_preds.csv",
}


def load(p):
    df = pd.read_csv(ROOT / p); df.columns = [c.strip() for c in df.columns]
    return dict(zip(df.ID, df.Target.fillna("").astype(str)))


def main():
    _, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    cand = {k: load(p) for k, p in CANDS.items()}
    ids = [i for i in ref if all(i in c for c in cand.values())]
    names = list(CANDS)
    print(f"{len(ids)} lignes val, {len(names)} candidats non contamines\n")

    dist = {i: {k: edit_distance(list(cand[k][i]), list(ref[i])) for k in names} for i in ids}

    def score(texts):
        c, w = weighted_corpus_cer_wer([texts[i] for i in ids], [ref[i] for i in ids])
        return 0.5 * c + 0.5 * w

    def oracle(pool):
        return score({i: cand[min(pool, key=lambda k: dist[i][k])][i] for i in ids})

    full = oracle(names)
    print(f"{'candidat':12s} {'seul':>7s} {'exact%':>7s} {'seul-exact':>10s} {'oracle sans lui':>16s} {'perte':>8s}")
    for k in names:
        alone = score({i: cand[k][i] for i in ids})
        exact = np.mean([cand[k][i] == ref[i] for i in ids]) * 100
        uniq = sum(1 for i in ids if cand[k][i] == ref[i] and all(cand[j][i] != ref[i] for j in names if j != k))
        wo = oracle([x for x in names if x != k])
        print(f"{k:12s} {alone:7.4f} {exact:6.1f}% {uniq:10d} {wo:16.4f} {wo - full:+8.4f}")
    print(f"\noracle du pool complet ({len(names)}) : {full:.4f}")
    best_single = min(score({i: cand[k][i] for i in ids}) for k in names)
    print(f"meilleur candidat seul          : {best_single:.4f}   -> marge maximale d'un selecteur : {best_single - full:.4f}")

    r1r2 = oracle(["qwen7b_r1", "qwen7b_r2"])
    print(f"\noracle {{qwen7b_r1, qwen7b_r2}} seuls : {r1r2:.4f}   (r1 seul {score({i: cand['qwen7b_r1'][i] for i in ids}):.4f}, "
          f"r2 seul {score({i: cand['qwen7b_r2'][i] for i in ids}):.4f})")
    agree = np.mean([cand['qwen7b_r1'][i] == cand['qwen7b_r2'][i] for i in ids]) * 100
    print(f"accord textuel r1 = r2 : {agree:.1f}% des lignes")


if __name__ == "__main__":
    main()
