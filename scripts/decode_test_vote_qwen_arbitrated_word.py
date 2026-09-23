"""Raffinement du mecanisme qui vient de battre le record (vote4_qwen_arbitrated_v24,
0.906390779) : l'arbitrage actuel choisit un texte ENTIER par ligne disputee. Mais rien ne dit
que le "perdant" ait tout faux -- il a probablement bien reconnu certains MOTS que le "gagnant"
a rates. L'arbitrage par ligne jette tout le perdant d'un coup.

Ici, sur les lignes ou record et StackMix natif v1 sont en desaccord, arbitrage au niveau MOT :
reutilise `consensus_vote_words` (deja teste, src/tta.py) avec 3 "votants" par ligne disputee --
record, stackmix, et le consensus des 3 CRNN comme arbitre a poids legerement superieur (1.5
contre 1.0 chacun) :
  - si record et stackmix s'accordent sur un mot : leur poids combine (2.0) l'emporte quel que
    soit l'arbitre -- coherent avec la logique qui a marche au niveau ligne.
  - si ils divergent sur un mot : quel que soit celui qui correspond exactement a l'arbitre
    recoit son poids en plus (1.0+1.5=2.5) et l'emporte.
  - si aucun des deux ne correspond a l'arbitre : le mot de l'arbitre lui-meme est retenu (poids
    1.5 seul, superieur a 1.0) -- un filet de securite, pas le cas dominant.

Sur les lignes ou record et stackmix sont deja identiques (70.2%), aucun arbitrage necessaire --
identique a vote4_qwen_arbitrated_v24 sur ces lignes.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                      # noqa: E402
from split import BAD_IDS                       # noqa: E402
from decode_lm import beam_search_lm             # noqa: E402
from tta import consensus_vote, consensus_vote_words  # noqa: E402

BEAM, TOP_K, ORDER, BACKOFF = 24, 8, 6, 0.7
W_QWEN = 2.5
MODELS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",      0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",       0.8, 0.0),
}
QWEN_RECORD_SUB = ROOT / "notebooks/kaggle_output_qwen_fulldata_ibrahim/qwen_fulldata_test_preds.csv"
QWEN_STACKMIX_SUB = ROOT / "notebooks/kaggle_output_qwen_stackmix_native/submission.csv"
OUT = ROOT / "submissions/vote4_qwen_arbitrated_word_v26.csv"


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

    crnn_names = ["stackmix", "h128", "v13"]
    common = [i for i in all_ids if all(i in preds[n] for n in crnn_names)
              and i in preds["qwen_record"] and i in preds["qwen_stackmix"]]

    print(f"\narbitrage MOT sur {len(common)} lignes...")
    n_agree = n_word_arbitrated = 0
    qwen_selected = {}
    for i in common:
        r, s = preds["qwen_record"][i], preds["qwen_stackmix"][i]
        if r == s:
            qwen_selected[i] = r
            n_agree += 1
            continue
        crnn_ref = consensus_vote([preds[n][i] for n in crnn_names], weights=[1.0, 1.0, 1.0])
        qwen_selected[i] = consensus_vote_words([r, s, crnn_ref], weights=[1.0, 1.0, 1.5])
        n_word_arbitrated += 1

    print(f"  lignes ou les 2 Qwen s'accordent (inchangees) : {n_agree} ({n_agree/len(common)*100:.1f}%)")
    print(f"  lignes arbitrees au niveau MOT : {n_word_arbitrated}")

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
    prev = pd.read_csv(ROOT / "submissions/vote4_qwen_arbitrated_v24.csv")
    m = sub.merge(prev, on="ID", suffixes=("_new", "_old"))
    diff = (m.Target_new.fillna("") != m.Target_old.fillna("")).sum()
    print(f"  differe du record actuel (v24, arbitrage ligne, 0.906390779) sur {diff}/{len(m)} "
          f"lignes ({diff/len(m)*100:.1f}%)")


if __name__ == "__main__":
    main()
