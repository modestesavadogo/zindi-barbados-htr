"""Soumission par vote positionnel entre 3 CRNN distincts (stackmix h=96, h=128, v13).

Validé sur les 292 échantillons val communs aux trois modèles (donc sans fuite : stackmix et
h128 ayant été entraînés avant l'exclusion des bad IDs, 183 des 475 IDs du val figé sont dans
leur train) :
    meilleur modèle seul (stackmix) 0.1137
    vote 3 modèles                  0.1049
    gain +0.0088, IC95% [+0.0041, +0.0136], P(pas de gain)=0.0000

Aucun hyperparamètre n'est ajusté par ce vote (pas de poids), donc pas de risque de
sur-ajustement -- contrairement à la fusion CRNN/Qwen pondérée, qui s'était révélée non
significative en hold-out.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                  # noqa: E402
from split import BAD_IDS                   # noqa: E402
from decode_lm import beam_search_lm        # noqa: E402
from tta import consensus_vote              # noqa: E402

BEAM, TOP_K, ORDER, BACKOFF = 24, 8, 6, 0.7
MODELS = {
    "stackmix_h96": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":         ("notebooks/kaggle_output_h128",      0.8, 0.5),
    "v13":          ("notebooks/kaggle_output_v13",       0.8, 0.0),
}
OUT = ROOT / "submissions/crnn_ensemble3_v9.csv"


def main():
    train_full = pd.read_csv(ROOT / "data/raw/Train.csv")
    train_full = train_full[~train_full.ID.isin(BAD_IDS)]
    print(f"LM ajusté sur {len(train_full)} lignes (bad labels exclus)")
    lm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(train_full.Target.astype(str).tolist())

    preds, all_ids = {}, None
    for name, (d, alpha, beta) in MODELS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "test_logits.npz")
        ids = list(data.files)
        if all_ids is None:
            all_ids = ids
        print(f"{name:14s} : {len(ids)} lignes (alpha={alpha}, beta={beta})", flush=True)
        t0, out = time.time(), {}
        for n, i in enumerate(ids, 1):
            out[i] = beam_search_lm(data[i].astype(np.float32), vocab, lm=lm,
                                     alpha=alpha, beta=beta, beam_width=BEAM, top_k=TOP_K)
            if n % 400 == 0:
                print(f"    {n}/{len(ids)} ({time.time()-t0:.0f}s)", flush=True)
        preds[name] = out

    common = [i for i in all_ids if all(i in preds[n] for n in MODELS)]
    print(f"\nvote positionnel sur {len(common)} lignes communes aux 3 modèles")
    voted = {i: consensus_vote([preds[n][i] for n in MODELS]) for i in common}

    sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv")
    sub = sample[["ID"]].copy()
    sub["Target"] = sub.ID.map(voted).fillna("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT, index=False)

    print(f"\nécrit {OUT}")
    print(f"  lignes {len(sub)}  vides {int((sub.Target=='').sum())}  "
          f"longueur moyenne {sub.Target.str.len().mean():.1f}")
    prev = pd.read_csv(ROOT / "submissions/crnn_tta_v8.csv")
    m = sub.merge(prev, on="ID", suffixes=("_new", "_old"))
    diff = (m.Target_new.fillna("") != m.Target_old.fillna("")).sum()
    print(f"  diffère de crnn_tta_v8 sur {diff}/{len(m)} lignes ({diff/len(m)*100:.1f}%)")


if __name__ == "__main__":
    main()
