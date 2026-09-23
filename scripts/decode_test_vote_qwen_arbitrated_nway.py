"""Generalisation a N candidats du mecanisme qui a etabli le record (vote4_qwen_arbitrated_v24,
0.906390779, arbitrage a 2 candidats record/stackmix natif v1). Ajoute ici un 3e candidat : le
modele "soup" (fusion EXACTE des poids LoRA de record + stackmix v1, rang 32).

Pour chaque ligne : si tous les candidats s'accordent, aucun arbitrage necessaire. Sinon, choisit
le texte COMPLET le plus proche (distance d'edition) du consensus independant des 3 CRNN --
memes principes que l'arbitrage a 2 qui a deja marche, juste plus de candidats parmi lesquels
choisir.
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
ALL_CANDIDATES = {
    "record":      ROOT / "notebooks/kaggle_output_qwen_fulldata_ibrahim/qwen_fulldata_test_preds.csv",
    "stackmix_v1": ROOT / "notebooks/kaggle_output_qwen_stackmix_native/submission.csv",
    "soup":        ROOT / "notebooks/kaggle_output_qwen_soup_infer/submission.csv",
    "stackmix_v2": ROOT / "notebooks/kaggle_output_qwen_stackmix_native_v2/submission.csv",
    "round2":      ROOT / "notebooks/kaggle_output_qwen_fulldata_round2/qwen_fulldata_r2_test_preds.csv",
    "smooth":      ROOT / "notebooks/kaggle_output_qwen_fulldata_smooth/submission.csv",
    "production":  ROOT / "notebooks/kaggle_output_qwen_infer/submission.csv",  # lignage different : AVANT l'entrainement integral
    "qwen7b":      ROOT / "notebooks/kaggle_output_qwen7b_finetune/qwen7b_test_preds.csv",
    "pseudolabel": ROOT / "notebooks/kaggle_output_qwen_pseudolabel/submission.csv",
    "qwen_old":    ROOT / "notebooks/kaggle_output_qwen/submission.csv",
    "grpo":        ROOT / "submissions/qwen_grpo_round2_v12.csv",
    "tridis":      ROOT / "notebooks/kaggle_output_tridis_test/tridis_test_preds.csv",
    "qwen7b_r2":   ROOT / "notebooks/kaggle_output_qwen7b_round2/qwen7b_r2_test_preds.csv",
    "q3vl":        ROOT / "notebooks/kaggle_output_q3vl4b_inf2/qwen_q3vl4b_test_preds.csv",  # Qwen3-VL-4B 2 epochs (Apache 2.0)
    "q3full":      ROOT / "notebooks/kaggle_output_q3vl4b_full/qwen_q3vl4b_test_preds.csv",  # Qwen3-VL-4B 4 epochs+StackMix, meilleure epoch=3
    "mc":          ROOT / "notebooks/kaggle_output_multicentury_ft/mc_test_preds.csv",  # multicentury fine-tune (TrOCR historique, Apache 2.0)
    "mc2":         ROOT / "notebooks/kaggle_output_multicentury_ft2/mc2_test_preds.csv",  # multicentury run 2 (seed 11, 10 epochs)
    "trocr":       ROOT / "notebooks/kaggle_output_trocr_test/trocr_test_preds.csv",  # TrOCR fine-tune (MIT), pipeline conforme
    "y1":          ROOT / "notebooks/kaggle_output_qwen_lineage_y1_s2/qwen_y1_test_preds.csv",  # lignee y1, donnees completes
}
BASE7 = ["record", "stackmix_v1", "soup", "stackmix_v2", "round2", "smooth", "production"]
CANDIDATES = {}
OUT = None


def main():
    global CANDIDATES, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default="", help="candidats supplementaires (virgules) en plus des 7 de base")
    ap.add_argument("--pool", default="",
                    help="liste EXACTE et ORDONNEE de candidats (virgules) ; remplace BASE7+--extra. "
                         "L'ordre compte : a distance egale, le 1er de la liste gagne.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prev", default="submissions/vote4_qwen_arbitrated_7way_v29.csv")
    args = ap.parse_args()
    names = [n for n in args.pool.split(",") if n] or BASE7 + [n for n in args.extra.split(",") if n]
    CANDIDATES = {n: ALL_CANDIDATES[n] for n in names}
    OUT = ROOT / args.out
    for name, path in CANDIDATES.items():
        if not path.exists():
            sys.exit(f"manquant ({name}) : {path}")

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

    qwen_preds = {}
    for name, path in CANDIDATES.items():
        q = pd.read_csv(path)
        qwen_preds[name] = dict(zip(q.ID, q.Target.fillna("").astype(str)))
        print(f"{name} : {len(qwen_preds[name])} predictions chargees")

    crnn_names = ["stackmix", "h128", "v13"]
    cand_names = list(CANDIDATES.keys())
    common = [i for i in all_ids if all(i in preds[n] for n in crnn_names)
              and all(i in qwen_preds[n] for n in cand_names)]

    print(f"\narbitrage a {len(cand_names)} candidats sur {len(common)} lignes...")
    n_agree = 0
    n_chosen = {n: 0 for n in cand_names}
    qwen_selected = {}
    for i in common:
        texts = {n: qwen_preds[n][i] for n in cand_names}
        uniq = set(texts.values())
        if len(uniq) == 1:
            qwen_selected[i] = next(iter(uniq))
            n_agree += 1
            continue
        crnn_consensus = consensus_vote([preds[n][i] for n in crnn_names], weights=[1.0, 1.0, 1.0])
        best_name = min(cand_names, key=lambda n: edit_distance(list(texts[n]), list(crnn_consensus)))
        qwen_selected[i] = texts[best_name]
        n_chosen[best_name] += 1

    print(f"  lignes ou tous les candidats s'accordent : {n_agree} ({n_agree/len(common)*100:.1f}%)")
    for n in cand_names:
        print(f"  arbitrees en faveur de {n:10s} : {n_chosen[n]}")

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
    prev = pd.read_csv(ROOT / args.prev)
    m = sub.merge(prev, on="ID", suffixes=("_new", "_old"))
    diff = (m.Target_new.fillna("") != m.Target_old.fillna("")).sum()
    print(f"  differe de {args.prev} sur {diff}/{len(m)} "
          f"lignes ({diff/len(m)*100:.1f}%)")


if __name__ == "__main__":
    main()
