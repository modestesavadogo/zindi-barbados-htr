"""Variante de decode_test_vote4.py : meme vote a 4 (3 CRNN + Qwen, poids 2.5), avec le v13
issu du round "entrainement integral" (Train.csv complet + val fige + pseudo-labels, 3 epochs
depuis le checkpoint v13 de production) a la place du v13 original -- stackmix et h128
inchanges, Qwen production (round-7, pas le fulldata) inchange.

Pas de validation interne possible pour ce v13 (le val fige est desormais dans son train) --
candidat pour lecture leaderboard reelle directe, meme logique deja appliquee cette session.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM              # noqa: E402
from split import BAD_IDS               # noqa: E402
from decode_lm import beam_search_lm    # noqa: E402
from tta import consensus_vote          # noqa: E402

BEAM, TOP_K, ORDER, BACKOFF = 24, 8, 6, 0.7
W_QWEN = 2.5
MODELS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",      0.8, 0.5),
}
V13_FULLDATA_DIR = ROOT / "notebooks/kaggle_output_crnn_fulldata_ibrahim"
QWEN_SUB = ROOT / "notebooks/kaggle_output_qwen_infer/submission.csv"
OUT = ROOT / "submissions/vote4_crnn_fulldata_v17.csv"


def main():
    if not QWEN_SUB.exists():
        sys.exit(f"manquant : {QWEN_SUB}")

    train_full = pd.read_csv(ROOT / "data/raw/Train.csv")
    train_full = train_full[~train_full.ID.isin(BAD_IDS)]
    lm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(train_full.Target.astype(str).tolist())
    print(f"LM ajuste sur {len(train_full)} lignes")

    preds, all_ids = {}, None
    for name, (d, alpha, beta) in MODELS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "test_logits.npz")
        ids = list(data.files)
        all_ids = ids if all_ids is None else all_ids
        print(f"{name:10s} : decodage de {len(ids)} lignes", flush=True)
        t0, out = time.time(), {}
        for n, i in enumerate(ids, 1):
            out[i] = beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                     beta=beta, beam_width=BEAM, top_k=TOP_K)
            if n % 400 == 0:
                print(f"    {n}/{len(ids)} ({time.time()-t0:.0f}s)", flush=True)
        preds[name] = out

    print("v13-fulldata : decodage de test", flush=True)
    v13_vocab = json.load(open(V13_FULLDATA_DIR / "vocab.json", encoding="utf-8"))
    v13_data = np.load(V13_FULLDATA_DIR / "test_logits.npz")
    t0, out = time.time(), {}
    for n, i in enumerate(v13_data.files, 1):
        out[i] = beam_search_lm(v13_data[i].astype(np.float32), v13_vocab, lm=lm, alpha=0.8, beta=0.0,
                                 beam_width=BEAM, top_k=TOP_K)
        if n % 400 == 0:
            print(f"    {n}/{len(v13_data.files)} ({time.time()-t0:.0f}s)", flush=True)
    preds["v13"] = out

    q = pd.read_csv(QWEN_SUB)
    preds["qwen"] = dict(zip(q.ID, q.Target.fillna("").astype(str)))
    print(f"qwen (production) : {len(preds['qwen'])} predictions chargees")

    order = ["stackmix", "h128", "v13", "qwen"]
    weights = [1.0, 1.0, 1.0, W_QWEN]
    common = [i for i in all_ids if all(i in preds[n] for n in order)]
    print(f"\nvote a 4 (poids qwen={W_QWEN}) sur {len(common)} lignes")
    voted = {i: consensus_vote([preds[n][i] for n in order], weights=weights) for i in common}

    sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv")
    sub = sample[["ID"]].copy()
    sub["Target"] = sub.ID.map(voted).fillna("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT, index=False)

    print(f"\necrit {OUT}")
    print(f"  lignes {len(sub)}  vides {int((sub.Target=='').sum())}  "
          f"longueur moyenne {sub.Target.str.len().mean():.1f}")
    prev = pd.read_csv(ROOT / "submissions/vote4_qwen_pseudolabel_v13.csv")
    m = sub.merge(prev, on="ID", suffixes=("_new", "_old"))
    diff = (m.Target_new.fillna("") != m.Target_old.fillna("")).sum()
    print(f"  differe du meilleur score actuel (v13) sur {diff}/{len(m)} lignes ({diff/len(m)*100:.1f}%)")


if __name__ == "__main__":
    main()
