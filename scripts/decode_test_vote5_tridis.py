"""Vote a 5 (3 CRNN + Qwen + TRIDIS) sur le vrai test set, poids deja identifies dans
scripts/analyze_new_model_complementarity.py --name tridis_finetuned (choisis sur hold-out A,
mesures sur B) : w_qwen=1.5, w_tridis=2.0. NON significatif en interne (IC95%
[-0.0058,+0.0118], P=0.273) mais le signal le plus prometteur des interventions testees cette
session -- candidat de soumission pour obtenir une lecture leaderboard reelle, independante du
bruit de notre val fige (475 lignes).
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
W_QWEN = 1.5
W_TRIDIS = 2.0
MODELS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",      0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",       0.8, 0.0),
}
QWEN_SUB = ROOT / "notebooks/kaggle_output_qwen_infer/submission.csv"
TRIDIS_SUB = ROOT / "notebooks/kaggle_output_tridis_test/tridis_test_preds.csv"
OUT = ROOT / "submissions/vote5_tridis_v14.csv"


def main():
    if not QWEN_SUB.exists():
        sys.exit(f"manquant : {QWEN_SUB}")
    if not TRIDIS_SUB.exists():
        sys.exit(f"manquant : {TRIDIS_SUB}")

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

    q = pd.read_csv(QWEN_SUB)
    preds["qwen"] = dict(zip(q.ID, q.Target.fillna("").astype(str)))
    print(f"qwen (production) : {len(preds['qwen'])} predictions chargees")

    t = pd.read_csv(TRIDIS_SUB)
    preds["tridis"] = dict(zip(t.ID, t.Target.fillna("").astype(str)))
    print(f"tridis             : {len(preds['tridis'])} predictions chargees")

    order = ["stackmix", "h128", "v13", "qwen", "tridis"]
    weights = [1.0, 1.0, 1.0, W_QWEN, W_TRIDIS]
    common = [i for i in all_ids if all(i in preds[n] for n in order)]
    print(f"\nvote a 5 (poids qwen={W_QWEN}, tridis={W_TRIDIS}) sur {len(common)} lignes")
    voted = {i: consensus_vote([preds[n][i] for n in order], weights=weights) for i in common}

    sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv")
    sub = sample[["ID"]].copy()
    sub["Target"] = sub.ID.map(voted).fillna("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT, index=False)

    print(f"\necrit {OUT}")
    print(f"  lignes {len(sub)}  vides {int((sub.Target=='').sum())}  "
          f"longueur moyenne {sub.Target.str.len().mean():.1f}")
    prev = pd.read_csv(ROOT / "submissions/vote4_qwen5_v11.csv")
    m = sub.merge(prev, on="ID", suffixes=("_new", "_old"))
    diff = (m.Target_new.fillna("") != m.Target_old.fillna("")).sum()
    print(f"  differe de vote4_qwen5_v11 (production) sur {diff}/{len(m)} lignes ({diff/len(m)*100:.1f}%)")


if __name__ == "__main__":
    main()
