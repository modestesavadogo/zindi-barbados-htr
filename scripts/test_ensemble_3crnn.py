"""Ensemble de 3 CRNN distincts (stackmix h=96, h=128, v13) par vote positionnel.

Trois modèles réellement différents apportent une diversité d'erreurs supérieure à des
augmentations d'un seul modèle -- et à 3 votants, le vote positionnel peut trancher à la
majorité (contrairement à 2 votants, où toute égalité revient au premier).

ATTENTION méthodologique : stackmix et h128 ont été entraînés AVANT l'exclusion des bad IDs,
donc avec un split différent. 183 des 475 IDs du val figé sont dans LEUR train (39% de fuite).
L'évaluation se fait donc uniquement sur les 292 IDs communs aux deux validations.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                        # noqa: E402
from split import split_train_val                 # noqa: E402
from metrics import weighted_corpus_cer_wer        # noqa: E402
from decode_lm import beam_search_lm               # noqa: E402
from tta import consensus_vote                     # noqa: E402

BEAM, TOP_K, ORDER, BACKOFF = 24, 8, 6, 0.7
MODELS = {
    "stackmix_h96": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":         ("notebooks/kaggle_output_h128",      0.8, 0.5),
    "v13":          ("notebooks/kaggle_output_v13",       0.8, 0.0),
}


def main():
    clean_ids = [i for i in pd.read_csv(ROOT / "data/clean_eval_ids.csv").ID]
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref_by_id = dict(zip(va.ID, va.Target.astype(str)))
    lm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(tr.Target.astype(str).tolist())

    preds = {}
    for name, (d, alpha, beta) in MODELS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "val_logits.npz")
        avail = [i for i in clean_ids if i in data.files]
        print(f"{name:14s} : {len(avail)}/{len(clean_ids)} IDs disponibles (alpha={alpha}, beta={beta})")
        preds[name] = {i: beam_search_lm(data[i].astype(np.float32), vocab, lm=lm,
                                          alpha=alpha, beta=beta, beam_width=BEAM, top_k=TOP_K)
                        for i in avail}

    ids = [i for i in clean_ids if all(i in preds[n] for n in MODELS)]
    refs = [ref_by_id[i] for i in ids]
    print(f"\névaluation sur {len(ids)} IDs communs (sans fuite)\n")

    def report(label, p):
        c, w = weighted_corpus_cer_wer(p, refs)
        print(f"  {label:38s} CER {c:.4f}  WER {w:.4f}  final {0.5*c+0.5*w:.4f}")
        return 0.5 * c + 0.5 * w

    singles = {n: report(f"{n} seul", [preds[n][i] for i in ids]) for n in MODELS}

    print()
    vote3 = [consensus_vote([preds[n][i] for n in MODELS]) for i in ids]
    s_vote3 = report("vote 3 modèles", vote3)

    # TTA de v13 (depuis le cache) + les 2 autres modèles comme votants supplémentaires
    cache_path = ROOT / "notebooks/fusion_cache.pkl"
    s_mix = None
    if cache_path.exists():
        cache = pickle.load(open(cache_path, "rb"))
        tta_by_id = dict(zip(cache["ids"], cache["crnn_hyps"]))
        ids_tta = [i for i in ids if i in tta_by_id]
        refs_tta = [ref_by_id[i] for i in ids_tta]

        def report2(label, p):
            c, w = weighted_corpus_cer_wer(p, refs_tta)
            print(f"  {label:38s} CER {c:.4f}  WER {w:.4f}  final {0.5*c+0.5*w:.4f}")
            return 0.5 * c + 0.5 * w

        print(f"\n  (sous-ensemble avec TTA disponible : {len(ids_tta)} IDs)")
        report2("v13 + TTA seul", [consensus_vote(tta_by_id[i]) for i in ids_tta])
        # les 7 variantes TTA pèsent 1 chacune ; les 2 autres modèles pèsent 3.5 pour équilibrer
        mix = []
        for i in ids_tta:
            hyps = list(tta_by_id[i]) + [preds["stackmix_h96"][i], preds["h128"][i]]
            weights = [1.0] * len(tta_by_id[i]) + [3.5, 3.5]
            mix.append(consensus_vote(hyps, weights=weights))
        s_mix = report2("TTA v13 + stackmix + h128 (pondéré)", mix)

    best_single = min(singles.values())
    print(f"\nmeilleur modèle seul : {best_single:.4f}")
    for label, val in [("vote 3 modèles", s_vote3), ("TTA+2 modèles", s_mix)]:
        if val is not None:
            g = best_single - val
            print(f"  {label:24s} {val:.4f}  -> {'GAIN' if g>0 else 'perte'} {abs(g):.4f} "
                  f"({g/best_single*100:+.1f}%)")


if __name__ == "__main__":
    main()
