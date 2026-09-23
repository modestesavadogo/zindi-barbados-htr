"""Soumission par vote positionnel entre 3 CRNN + Qwen (poids 2.5).

Validé sur les 292 échantillons val communs aux quatre modèles (sans fuite : stackmix et h128
ayant été entraînés avant l'exclusion des bad IDs, 183 des 475 IDs du val figé sont dans leur
train) :

    vote 3 CRNN                     0.1049   (soumis -> public 0.885189)
    vote 4 (Qwen round 5, w=2.5)    0.1008   -3.9%
    HOLD-OUT : poids choisi sur une moitié, mesuré sur l'autre -> +2.6% confirmé

Le poids compte : à w=1.0 le vote à 4 DÉGRADE (0.1095) car les égalités 2-2 sont tranchées
arbitrairement ; au-delà de w=3.5 Qwen dépasse la somme des trois CRNN et décide seul (0.1139).
La plage utile 1.5-3.0 bat le vote à 3 sur toute son étendue, donc le réglage n'est pas fragile.

Ce vote n'a été rendu possible que par le round 5 : avec le Qwen du round 4 (0.1237, plus faible
que les CRNN), l'ajouter dégradait systématiquement.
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
    "v13":      ("notebooks/kaggle_output_v13",       0.8, 0.0),
}
QWEN_SUB = ROOT / "notebooks/kaggle_output_qwen_infer/submission.csv"
OUT = ROOT / "submissions/vote4_qwen5_v11.csv"


def main():
    if not QWEN_SUB.exists():
        sys.exit(f"manquant : {QWEN_SUB}\n-> recuperer la sortie du kernel d'inference d'abord")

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
    print(f"qwen       : {len(preds['qwen'])} predictions chargees")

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
    prev = pd.read_csv(ROOT / "submissions/crnn_ensemble3_v9.csv")
    m = sub.merge(prev, on="ID", suffixes=("_new", "_old"))
    diff = (m.Target_new.fillna("") != m.Target_old.fillna("")).sum()
    print(f"  differe de crnn_ensemble3_v9 sur {diff}/{len(m)} lignes ({diff/len(m)*100:.1f}%)")


if __name__ == "__main__":
    main()
