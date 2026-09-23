"""Sur le VAL propre (292 lignes, candidats non contamines), mesure l'apport d'un candidat
supplementaire a l'arbitrage actuel (referent = consensus des 3 CRNN, vote final w=2.5).
Reutilise le cache de decodage CRNN de validate_selection_rules.py.

Usage : python scripts/validate_add_candidate.py NOM=chemin_val_preds.csv [NOM2=chemin2.csv ...]
Compare : pool de base (7 candidats non contamines) vs pool de base + chaque candidat ajoute.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from split import split_train_val                            # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance   # noqa: E402
from tta import consensus_vote                               # noqa: E402

CRNNS = ["stackmix", "h128", "v13"]
BASE = {
    "production":  "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv",
    "qwen7b":      "notebooks/kaggle_output_qwen7b_finetune/qwen7b_val_preds.csv",
    "pseudolabel": "notebooks/kaggle_output_qwen_pseudolabel/qwen_val_preds.csv",
    "qwen_old":    "notebooks/kaggle_output_qwen/qwen_val_preds.csv",
    "grpo":        "notebooks/kaggle_output_grpo_eval_r2/qwen_val_preds.csv",
    "tridis":      "notebooks/kaggle_output_tridis_recover/tridis_val_preds.csv",
    "trocr":       "notebooks/kaggle_output_trocr_final/trocr_val_preds.csv",
}


def load(p):
    df = pd.read_csv(ROOT / p); df.columns = [c.strip() for c in df.columns]
    return dict(zip(df.ID, df.Target.fillna("").astype(str)))


def main():
    extra = dict(a.split("=", 1) for a in sys.argv[1:])
    _, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    crnn_txt = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
    cand = {k: load(p) for k, p in BASE.items()}
    cand.update({k: load(p) for k, p in extra.items()})
    common = [i for i in crnn_txt["v13"] if all(i in c for c in cand.values())]
    cons = {i: consensus_vote([crnn_txt[n][i] for n in CRNNS], weights=[1, 1, 1]) for i in common}
    print(f"{len(common)} lignes propres communes")

    def score(m):
        c, w = weighted_corpus_cer_wer([m[i] for i in common], [ref[i] for i in common])
        return 0.5 * c + 0.5 * w

    def run(pool):
        sel = {i: min(pool, key=lambda k: edit_distance(list(cand[k][i]), list(cons[i]))) for i in common}
        vote = {i: consensus_vote([crnn_txt[n][i] for n in CRNNS] + [cand[sel[i]][i]], weights=[1, 1, 1, 2.5])
                for i in common}
        return score(vote), pd.Series(sel).value_counts().to_dict()

    base_pool = list(BASE)
    b, _ = run(base_pool)
    print(f"\npool de base ({len(base_pool)})  : {b:.4f}")
    for k in extra:
        s, cnt = run(base_pool + [k])
        print(f"  + {k:14s}: {s:.4f}  ({s - b:+.4f})   choisi {cnt.get(k, 0)}x   "
              f"[texte seul : {score({i: cand[k][i] for i in common}):.4f}]")
    if len(extra) > 1:
        s, _ = run(base_pool + list(extra))
        print(f"  + tous ({', '.join(extra)}) : {s:.4f}  ({s - b:+.4f})")


if __name__ == "__main__":
    main()
