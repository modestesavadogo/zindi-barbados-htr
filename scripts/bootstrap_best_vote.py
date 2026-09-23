"""Bootstrap sur le gain de la meilleure combinaison trouvee par explore_votes_all.py, EXACTEMENT
comme pour le vote pondere par confiance : chercher parmi 354 combinaisons sur 146 echantillons
et rapporter le meilleur nombre brut est le piege classique de comparaisons multiples. Seul un
intervalle de confiance sur B tranche si le +0.3% est un vrai gain ou du bruit de selection.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                   # noqa: E402
from split import split_train_val            # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance  # noqa: E402
from decode_lm import beam_search_lm         # noqa: E402
from tta import consensus_vote               # noqa: E402

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",      0.8, 0.0),
    "xheight":  ("notebooks/kaggle_output_xheight",  0.8, 0.0),
    "v8":       ("notebooks/kaggle_output_v8",       0.8, 0.5),
    "v9":       ("notebooks/kaggle_output_v9",       0.8, 0.5),
}
BEST_NAMES = list(CRNNS) + ["qwen"]
BEST_WEIGHTS = [1.0, 1.0, 1.0, 1.0, 1.0, 2.5]

REF4_NAMES = ["stackmix", "h128", "v13", "qwen"]
REF4_WEIGHTS = [1.0, 1.0, 1.0, 2.5]


def main():
    clean = list(pd.read_csv(ROOT / "data/clean_eval_ids.csv").ID)
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    all_models = dict(CRNNS)
    all_models["h128"] = ("notebooks/kaggle_output_h128", 0.8, 0.5)
    preds = {}
    for name, (d, alpha, beta) in all_models.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "val_logits.npz")
        preds[name] = {i: beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                          beta=beta, beam_width=24, top_k=8)
                       for i in clean if i in data.files}
    q = pd.read_csv(ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv")
    preds["qwen"] = dict(zip(q.ID, q.Target.fillna("").astype(str)))

    ids = [i for i in clean if all(i in preds[n] for n in preds)]
    refs = {i: ref[i] for i in ids}

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(ids))
    B = [ids[k] for k in perm[len(ids) // 2:]]
    print(f"moitie B (hold-out, jamais vue pendant la selection) : {len(B)} echantillons")

    voted_best = {i: consensus_vote([preds[n][i] for n in BEST_NAMES], weights=BEST_WEIGHTS) for i in B}
    voted_ref4 = {i: consensus_vote([preds[n][i] for n in REF4_NAMES], weights=REF4_WEIGHTS) for i in B}

    def score(idx, mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in idx], [refs[i] for i in idx])
        return 0.5 * c + 0.5 * w

    s_best, s_ref4 = score(B, voted_best), score(B, voted_ref4)
    print(f"vote4 (production)     : {s_ref4:.4f}")
    print(f"meilleure combinaison  : {s_best:.4f}  ({(s_ref4-s_best)/s_ref4*100:+.2f}%)")

    # Bootstrap VECTORISE : la 1ere version recalculait edit_distance sur les CHAINES completes
    # a chaque tirage (2000 x 146 x 2 modeles x 2 metriques) -- des heures en Python pur pour
    # rien, puisque le meme ID revient dans beaucoup de tirages sans que sa distance ne change.
    # On calcule la distance d'edition UNE SEULE FOIS par ID, puis le bootstrap ne fait plus que
    # de l'indexation + sommation numpy sur des tableaux precalcules.
    def per_id_stats(mapping):
        char_ed = np.array([edit_distance(list(mapping[i]), list(refs[i])) for i in B])
        char_len = np.array([max(len(refs[i]), 1) for i in B])
        word_ed = np.array([edit_distance(mapping[i].split(), refs[i].split()) for i in B])
        word_len = np.array([max(len(refs[i].split()), 1) for i in B])
        return char_ed, char_len, word_ed, word_len

    ce_best, cl_best, we_best, wl_best = per_id_stats(voted_best)
    ce_ref4, cl_ref4, we_ref4, wl_ref4 = per_id_stats(voted_ref4)

    def score_vec(idx):
        def final(ce, cl, we, wl):
            c = ce[idx].sum() / cl[idx].sum()
            w = we[idx].sum() / wl[idx].sum()
            return 0.5 * c + 0.5 * w
        return final(ce_ref4, cl_ref4, we_ref4, wl_ref4), final(ce_best, cl_best, we_best, wl_best)

    # Sanity check : la version vectorisee (sans re-echantillonnage, idx = tout B dans l'ordre)
    # doit reproduire EXACTEMENT s_ref4/s_best deja calcules plus haut via score() sur les
    # chaines completes, avant de lui faire confiance pour 2000 tirages bootstrap.
    _s_ref4_check, _s_best_check = score_vec(np.arange(len(B)))
    assert abs(_s_ref4_check - s_ref4) < 1e-9, (_s_ref4_check, s_ref4)
    assert abs(_s_best_check - s_best) < 1e-9, (_s_best_check, s_best)
    print("sanity check vectorisation : OK (memes scores que le calcul direct)")

    n_boot = 2000
    diffs = np.empty(n_boot)
    rng2 = np.random.default_rng(7)
    n = len(B)
    for b in range(n_boot):
        idx = rng2.integers(0, n, size=n)
        s_ref4_b, s_best_b = score_vec(idx)
        diffs[b] = s_ref4_b - s_best_b  # positif = gain

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_no_gain = float((diffs <= 0).mean())
    print(f"\ngain observe (ref4 - meilleure) : {(s_ref4 - s_best):+.4f}")
    print(f"IC95% (bootstrap, n={n_boot}) : [{lo:+.4f}, {hi:+.4f}]")
    print(f"P(pas de gain ou pire) : {p_no_gain:.3f}")
    print(">>> SIGNIFICATIF" if lo > 0 else ">>> NON significatif (0 dans l'IC95%)")


if __name__ == "__main__":
    main()
