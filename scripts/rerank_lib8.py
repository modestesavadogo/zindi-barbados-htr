"""Reranker appris pour choisir UN candidat par ligne (pipeline conforme). Entraine sur le val propre (292 lignes, 7 candidats),
cible = perte formule LB du candidat (mots/12 + car/55). Validation croisee (scratchpad_rerank.py) : regle actuelle 0.9060 ->
Ridge 0.9086, GBR 0.9098 (plafond parfait 0.9210). Le vote final (3 CRNN + candidat choisi, w=2.5) est inchange.
Necessite scratchpad_cache_val_crnn.pkl (sorties CRNN val) et les predictions val des 7 candidats."""
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from split import split_train_val               # noqa: E402
from metrics import edit_distance               # noqa: E402
from tta import consensus_vote                  # noqa: E402
import analyze_error_budget as E                # noqa: E402

NAMES = ["qwen7b", "qwen7b_r2", "trocr", "tridis", "q3vl", "q3full", "mc", "mc2"]
CRNNS = ["stackmix", "h128", "v13"]
VAL = {"qwen7b": E.CANDS["qwen7b"], "qwen7b_r2": "notebooks/kaggle_output_qwen7b_round2/qwen7b_val_preds.csv",
       "trocr": E.CANDS["trocr"], "tridis": E.CANDS["tridis"],
       "q3vl": "notebooks/kaggle_output_q3vl4b_s1/qwen_q3vl4b_val_preds.csv",
       "q3full": "notebooks/kaggle_output_q3vl4b_full/qwen_q3vl4b_val_preds.csv",
       "mc": "notebooks/kaggle_output_multicentury_ft/mc_val_preds.csv",
       "mc2": "notebooks/kaggle_output_multicentury_ft2/mc2_val_preds.csv"}


def _nd(a, b): return edit_distance(list(a), list(b)) / max(len(a), len(b), 1)
def _nw(a, b): return edit_distance(a.split(), b.split()) / max(len(a.split()), len(b.split()), 1)


def feats(texts, crnn, cons, k):
    """texts : {nom: texte candidat} ; crnn : {nom: texte CRNN} ; cons : consensus CRNN ; k : candidat evalue."""
    t = texts[k]; oth = [texts[j] for j in NAMES if j != k]
    dm = [_nd(t, o) for o in oth]; wm = [_nw(t, o) for o in oth]
    crn = [_nd(t, crnn[n]) for n in CRNNS]
    f = [_nd(t, cons), _nw(t, cons), np.mean(dm), min(dm), np.median(dm), np.mean(wm), min(wm),
         sum(x < 0.05 for x in dm), sum(x < 0.15 for x in dm), len(t) / max(len(cons), 1),
         len(t.split()) - len(cons.split()), *crn, min(crn)]
    return f + [1.0 if k == n else 0.0 for n in NAMES]


def train(n_seeds=5):
    _, va = split_train_val(str(ROOT / "data/raw/Train.csv")); ref = dict(zip(va.ID, va.Target.astype(str)))
    P = {k: E.load(p) for k, p in VAL.items()}
    crnn = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
    ids = [i for i in crnn["v13"] if all(i in p for p in P.values())]
    X, Y = [], []
    for i in ids:
        texts = {k: P[k][i] for k in NAMES}; cr = {n: crnn[n][i] for n in CRNNS}
        cons = consensus_vote([cr[n] for n in CRNNS], weights=[1, 1, 1])
        for k in NAMES:
            X.append(feats(texts, cr, cons, k))
            Y.append(edit_distance(texts[k].split(), ref[i].split()) / 12 + edit_distance(list(texts[k]), list(ref[i])) / 55)
    X, Y = np.array(X), np.array(Y)
    ms = [GradientBoostingRegressor(n_estimators=60, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=s).fit(X, Y)
          for s in range(n_seeds)]
    print(f"reranker entraine sur {len(ids)} lignes val x {len(NAMES)} candidats ({n_seeds} graines)")
    return ms


def pick(models, texts, crnn, cons):
    x = np.array([feats(texts, crnn, cons, k) for k in NAMES])
    p = np.mean([m.predict(x) for m in models], axis=0)
    return NAMES[int(np.argmin(p))]
