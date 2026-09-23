"""Mecanisme different du vote caractere-par-caractere (vote5_qwen_dual) et de la fusion de
poids (soup) : SELECTION PAR LIGNE arbitree par le consensus des 3 CRNN.

Motivation : le vote a poids fixe peut diluer une reponse correcte quand elle est en minorite au
niveau caractere (cas 'County' observe : 2/3 CRNN corrects, mais le poids de Qwen l'emporte
localement). Ici, quand les deux Qwen (record, StackMix natif v1) sont en DESACCORD sur une
ligne entiere (29.8% des cas, mesure via vote5_qwen_dual), on ne les MELANGE pas -- on choisit
le texte COMPLET le plus proche du consensus des 3 CRNN (vote caractere a poids egaux, un arbitre
independant, jamais contamine par le fine-tuning Qwen). Vote final standard (3 CRNN + le Qwen
choisi, poids 2.5) -- decisif, pas dilue.

Pas de validation interne possible (val fige contamine pour les deux checkpoints fulldata) --
candidat pour lecture leaderboard reelle directe.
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
from metrics import edit_distance       # noqa: E402
from decode_lm import beam_search_lm    # noqa: E402
from tta import consensus_vote          # noqa: E402

BEAM, TOP_K, ORDER, BACKOFF = 24, 8, 6, 0.7
W_QWEN = 2.5
MODELS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",      0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",       0.8, 0.0),
}
QWEN_RECORD_SUB = ROOT / "notebooks/kaggle_output_qwen_fulldata_ibrahim/qwen_fulldata_test_preds.csv"
QWEN_STACKMIX_SUB = ROOT / "notebooks/kaggle_output_qwen_stackmix_native/submission.csv"
OUT = ROOT / "submissions/vote4_qwen_arbitrated_v24.csv"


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
    qs = pd.read_csv(QWEN_STACKMIX_SUB)
    preds["qwen_stackmix"] = dict(zip(qs.ID, qs.Target.fillna("").astype(str)))
    print(f"qwen_record : {len(preds['qwen_record'])}  qwen_stackmix : {len(preds['qwen_stackmix'])}")

    crnn_names = ["stackmix", "h128", "v13"]
    common = [i for i in all_ids if all(i in preds[n] for n in crnn_names)
              and i in preds["qwen_record"] and i in preds["qwen_stackmix"]]

    print(f"\narbitrage sur {len(common)} lignes...")
    n_agree = n_arbitrated_record = n_arbitrated_stackmix = 0
    qwen_selected = {}
    for i in common:
        r, s = preds["qwen_record"][i], preds["qwen_stackmix"][i]
        if r == s:
            qwen_selected[i] = r
            n_agree += 1
            continue
        # arbitre : consensus des 3 CRNN seuls (poids egaux), independant des deux Qwen
        crnn_consensus = consensus_vote([preds[n][i] for n in crnn_names], weights=[1.0, 1.0, 1.0])
        d_record = edit_distance(list(r), list(crnn_consensus))
        d_stackmix = edit_distance(list(s), list(crnn_consensus))
        if d_record <= d_stackmix:
            qwen_selected[i] = r
            n_arbitrated_record += 1
        else:
            qwen_selected[i] = s
            n_arbitrated_stackmix += 1

    print(f"  lignes ou les 2 Qwen s'accordent : {n_agree} ({n_agree/len(common)*100:.1f}%)")
    print(f"  arbitrees en faveur de record     : {n_arbitrated_record}")
    print(f"  arbitrees en faveur de stackmix   : {n_arbitrated_stackmix}")

    order = ["stackmix", "h128", "v13", "qwen_selected"]
    weights = [1.0, 1.0, 1.0, W_QWEN]
    voted = {i: consensus_vote([preds[n][i] for n in crnn_names] + [qwen_selected[i]], weights=weights)
             for i in common}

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
