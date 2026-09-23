"""Inventaire complet des votants CRNN disponibles + recherche de la meilleure combinaison de
vote, avec protocole hold-out strict.

Motivation : v8, v9 et v10 sont des CRNN entraines, presents sur disque, jamais evalues ni
inclus dans un vote. Le vote a 3 (stackmix/h128/v13) puis a 4 (+Qwen) ont ete construits sans
eux. Il se peut donc qu'une combinaison meilleure existe deja, sans aucun GPU.

Piege a eviter : avec ~20 combinaisons testees sur 292 echantillons, la meilleure "sur le
papier" sera surajustee. On choisit donc la combinaison sur la moitie A et on ne rapporte que
son score sur la moitie B, jamais vu pendant la selection.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                   # noqa: E402
from split import split_train_val            # noqa: E402
from metrics import weighted_corpus_cer_wer  # noqa: E402
from decode_lm import beam_search_lm         # noqa: E402
from tta import consensus_vote               # noqa: E402

# alpha/beta connus pour les modeles deja regles ; les nouveaux (v8/v9/v10) sont regles ici meme
CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",     0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",      0.8, 0.0),
    "xheight":  ("notebooks/kaggle_output_xheight",  0.8, 0.0),
    "v8":       ("notebooks/kaggle_output_v8",       0.8, 0.5),
    "v9":       ("notebooks/kaggle_output_v9",       0.8, 0.5),
    "v10":      ("notebooks/kaggle_output_v10",      0.8, 0.5),
}


def main():
    clean = list(pd.read_csv(ROOT / "data/clean_eval_ids.csv").ID)
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    preds = {}
    for name, (d, alpha, beta) in CRNNS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "val_logits.npz")
        preds[name] = {i: beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                          beta=beta, beam_width=24, top_k=8)
                       for i in clean if i in data.files}
        print(f"  {name:9s} decode {len(preds[name])} ids", flush=True)
    q = pd.read_csv(ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv")
    preds["qwen"] = dict(zip(q.ID, q.Target.fillna("").astype(str)))

    ids = [i for i in clean if all(i in preds[n] for n in preds)]
    refs = {i: ref[i] for i in ids}
    print(f"\n{len(ids)} echantillons communs a TOUS les modeles\n")

    def score(idx, mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in idx], [refs[i] for i in idx])
        return 0.5 * c + 0.5 * w

    print("--- modeles seuls (sur tout le commun, indicatif) ---")
    singles = {}
    for n in preds:
        singles[n] = score(ids, preds[n])
        print(f"  {n:9s} {singles[n]:.4f}")

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(ids))
    A = [ids[k] for k in perm[:len(ids) // 2]]
    B = [ids[k] for k in perm[len(ids) // 2:]]

    crnn_names = list(CRNNS)
    cands = {}
    # tous les sous-ensembles impairs de CRNN (3,5,7), avec et sans Qwen pondere
    for r in (3, 5, 7):
        for combo in combinations(crnn_names, r):
            cands[("+".join(combo), None)] = ([*combo], [1.0] * r)
            for wq in (1.5, 2.5, 3.5):
                cands[("+".join(combo), wq)] = ([*combo, "qwen"], [1.0] * r + [wq])
    # sous-ensembles pairs de CRNN uniquement s'ils sont completes par Qwen (total impair)
    for r in (2, 4, 6):
        for combo in combinations(crnn_names, r):
            for wq in (1.0, 2.0):
                cands[("+".join(combo), wq)] = ([*combo, "qwen"], [1.0] * r + [wq])

    print(f"\n--- {len(cands)} combinaisons evaluees sur la moitie A ({len(A)}) ---")
    voted = {}
    for key, (names, wts) in cands.items():
        voted[key] = {i: consensus_vote([preds[n][i] for n in names], weights=wts) for i in ids}
    scoresA = {k: score(A, v) for k, v in voted.items()}

    ref3 = ("stackmix+h128+v13", None)
    ref4 = ("stackmix+h128+v13", 2.5)
    top = sorted(scoresA, key=lambda k: scoresA[k])[:10]
    for k in top:
        print(f"  A={scoresA[k]:.4f}  {k[0]} | qwen w={k[1]}")

    best = top[0]
    print(f"\n=== choisi sur A : {best[0]} (qwen w={best[1]}) ===")
    print(f"--- scores sur la moitie B ({len(B)}), jamais vue pendant la selection ---")
    sB_best, sB_3, sB_4 = score(B, voted[best]), score(B, voted[ref3]), score(B, voted[ref4])
    print(f"  vote3 CRNN      (public 0.885189) : {sB_3:.4f}")
    print(f"  vote4 +qwen2.5  (public 0.898340) : {sB_4:.4f}")
    print(f"  MEILLEUR sur A                    : {sB_best:.4f}")
    d = (sB_4 - sB_best) / sB_4 * 100
    print(f"\n  vs vote4 en production : {d:+.1f}%  -> {'GAIN' if sB_best < sB_4 else 'PAS DE GAIN'}")

    np.save(ROOT / "data/explore_votes_cache.npy",
            np.array([json.dumps({f"{k[0]}|{k[1]}": v for k, v in scoresA.items()})], dtype=object),
            allow_pickle=True)


if __name__ == "__main__":
    main()
