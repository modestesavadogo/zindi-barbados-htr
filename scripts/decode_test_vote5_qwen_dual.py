"""Vote a 5 avec logique SELECTIVE (pas un simple 5e votant comme les tentatives precedentes,
toutes echouees : x-height, v8/v9/v10, GRPO, TRIDIS, TrOCR, Qwen7B) : combine les DEUX meilleurs
checkpoints Qwen fulldata, statistiquement a egalite sur le leaderboard --
  record (7 epochs)         : public 0.903075
  StackMix natif v1 (8 ep)  : public 0.902799518  (ecart 0.0003, dans le bruit LB ~0.005)

Poids choisi pour que les deux Qwen, ENSEMBLE, aient la meme force dominante que le Qwen seul
avant (W_QWEN=2.5, reparti 1.25/1.25) : s'ils sont d'accord sur un mot, le poids combine (2.5)
egale l'ancienne dominance ; s'ils divergent, ni l'un ni l'autre n'ecrase seul les 3 CRNN (poids
total 3.0) -- contrairement aux votes a 5 precedents qui ajoutaient un votant plus FAIBLE sans
ce garde-fou, ici les deux votants Qwen sont de qualite quasi-identique.

Pas de validation interne possible (val fige contamine pour les deux checkpoints fulldata) --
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
W_QWEN_RECORD = 1.25
W_QWEN_STACKMIX = 1.25
MODELS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",      0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",       0.8, 0.0),
}
QWEN_RECORD_SUB = ROOT / "notebooks/kaggle_output_qwen_fulldata_ibrahim/qwen_fulldata_test_preds.csv"
QWEN_STACKMIX_SUB = ROOT / "notebooks/kaggle_output_qwen_stackmix_native/submission.csv"
OUT = ROOT / "submissions/vote5_qwen_dual_v22.csv"


def main():
    if not QWEN_RECORD_SUB.exists():
        sys.exit(f"manquant : {QWEN_RECORD_SUB}")
    if not QWEN_STACKMIX_SUB.exists():
        sys.exit(f"manquant : {QWEN_STACKMIX_SUB}")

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

    qr = pd.read_csv(QWEN_RECORD_SUB)
    preds["qwen_record"] = dict(zip(qr.ID, qr.Target.fillna("").astype(str)))
    print(f"qwen_record (7ep, 0.903075) : {len(preds['qwen_record'])} predictions chargees")

    qs = pd.read_csv(QWEN_STACKMIX_SUB)
    preds["qwen_stackmix"] = dict(zip(qs.ID, qs.Target.fillna("").astype(str)))
    print(f"qwen_stackmix (8ep, 0.902799518) : {len(preds['qwen_stackmix'])} predictions chargees")

    n_agree = sum(1 for i in all_ids if i in preds["qwen_record"] and i in preds["qwen_stackmix"]
                  and preds["qwen_record"][i] == preds["qwen_stackmix"][i])
    print(f"les deux Qwen sont TEXTUELLEMENT identiques sur {n_agree}/{len(all_ids)} lignes "
          f"({n_agree/len(all_ids)*100:.1f}%)")

    order = ["stackmix", "h128", "v13", "qwen_record", "qwen_stackmix"]
    weights = [1.0, 1.0, 1.0, W_QWEN_RECORD, W_QWEN_STACKMIX]
    common = [i for i in all_ids if all(i in preds[n] for n in order)]
    print(f"\nvote a 5 (qwen_record={W_QWEN_RECORD}, qwen_stackmix={W_QWEN_STACKMIX}) sur {len(common)} lignes")
    voted = {i: consensus_vote([preds[n][i] for n in order], weights=weights) for i in common}

    sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv")
    sub = sample[["ID"]].copy()
    sub["Target"] = sub.ID.map(voted).fillna("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT, index=False)

    print(f"\necrit {OUT}")
    print(f"  lignes {len(sub)}  vides {int((sub.Target=='').sum())}  "
          f"longueur moyenne {sub.Target.str.len().mean():.1f}")
    prev = pd.read_csv(ROOT / "submissions/vote4_qwen_fulldata_v16.csv")
    m = sub.merge(prev, on="ID", suffixes=("_new", "_old"))
    diff = (m.Target_new.fillna("") != m.Target_old.fillna("")).sum()
    print(f"  differe du record actuel (v16, 0.903075) sur {diff}/{len(m)} lignes ({diff/len(m)*100:.1f}%)")


if __name__ == "__main__":
    main()
