"""Sous la regle d'arbitrage ACTUELLE (referent CRNN), sur le VAL avec candidats non contamines :
 1. Quels candidats aident vraiment ? (pool complet vs retrait d'un candidat a la fois)
 2. Le poids du candidat choisi dans le vote final (actuellement 2.5) est-il encore le bon ?
Reutilise le cache de decodage CRNN cree par validate_selection_rules.py.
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
CANDS = {
    "production":  "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv",
    "qwen7b":      "notebooks/kaggle_output_qwen7b_finetune/qwen7b_val_preds.csv",
    "pseudolabel": "notebooks/kaggle_output_qwen_pseudolabel/qwen_val_preds.csv",
    "qwen_old":    "notebooks/kaggle_output_qwen/qwen_val_preds.csv",
    "grpo":        "notebooks/kaggle_output_grpo_eval_r2/qwen_val_preds.csv",
    "tridis":      "notebooks/kaggle_output_tridis_recover/tridis_val_preds.csv",
    "trocr":       "notebooks/kaggle_output_trocr_final/trocr_val_preds.csv",
}
WEIGHTS = [1.5, 2.0, 2.5, 3.0, 4.0, 6.0]


def main():
    _, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    crnn_txt = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
    common = list(crnn_txt["v13"].keys())
    cand = {}
    for k, p in CANDS.items():
        df = pd.read_csv(ROOT / p); df.columns = [c.strip() for c in df.columns]
        cand[k] = dict(zip(df.ID, df.Target.fillna("").astype(str)))
    common = [i for i in common if all(i in cand[k] for k in CANDS)]
    cons = {i: consensus_vote([crnn_txt[n][i] for n in CRNNS], weights=[1.0, 1.0, 1.0]) for i in common}
    print(f"{len(common)} lignes")

    def score(mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in common], [ref[i] for i in common])
        return 0.5 * c + 0.5 * w

    def choose(pool):
        sel = {}
        for i in common:
            sel[i] = min(pool, key=lambda k: edit_distance(list(cand[k][i]), list(cons[i])))
        return sel

    def vote(sel, w):
        return {i: consensus_vote([crnn_txt[n][i] for n in CRNNS] + [cand[sel[i]][i]], weights=[1, 1, 1, w])
                for i in common}

    names = list(CANDS)
    full_sel = choose(names)
    print("\n--- 1. pool : retrait d'un candidat a la fois (poids 2.5) ---")
    base = score(vote(full_sel, 2.5))
    print(f"  pool complet (7)         {base:.4f}")
    counts = pd.Series(full_sel).value_counts().to_dict()
    for k in names:
        sub = [x for x in names if x != k]
        s = score(vote(choose(sub), 2.5))
        print(f"  sans {k:12s}      {s:.4f}  ({s - base:+.4f})   [choisi {counts.get(k, 0)}x]")

    print("\n--- 2. poids du candidat choisi dans le vote final (pool complet) ---")
    for w in WEIGHTS:
        print(f"  w={w:<4}  {score(vote(full_sel, w)):.4f}")
    raw = {i: cand[full_sel[i]][i] for i in common}
    print(f"  Qwen choisi SEUL (sans CRNN) {score(raw):.4f}")


if __name__ == "__main__":
    main()
