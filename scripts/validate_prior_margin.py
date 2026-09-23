"""Un a priori sur la qualite des candidats dans l'arbitrage (jamais teste). Sur le VAL propre (292 lignes,
7 candidats non contamines), compare la regle actuelle (candidat le plus proche du consensus des 3 CRNN) a :
  M : « marge » -- on garde un candidat PAR DEFAUT (le meilleur seul) et on ne le quitte que si une alternative est
      plus proche du consensus d'au moins m (distance d'edition normalisee par la longueur du consensus) ;
  P : « penalite » -- cout = distance + mu * (erreur seule du candidat - erreur seule du meilleur).
Protocole : parametre choisi sur la moitie A, confirme sur la moitie B (bootstrap). Reutilise le cache CRNN.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from split import split_train_val                            # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance   # noqa: E402
from tta import consensus_vote                               # noqa: E402

CRNNS = ["stackmix", "h128", "v13"]
CANDS = {
    "production":  "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv",
    "qwen7b":      "notebooks/kaggle_output_qwen7b_finetune/qwen7b_val_preds.csv",
    "pseudolabel": "notebooks/kaggle_output_qwen_pseudolabel/qwen_val_preds.csv",
    "qwen_old":    "notebooks/kaggle_output_qwen/qwen_val_preds.csv",
    "grpo":        "notebooks/kaggle_output_grpo_eval_r2/qwen_val_preds.csv",
    "tridis":      "notebooks/kaggle_output_tridis_recover/tridis_val_preds.csv",
    "trocr":       "notebooks/kaggle_output_trocr_final/trocr_val_preds.csv",
}


def load(p):
    df = pd.read_csv(ROOT / p); df.columns = [c.strip() for c in df.columns]
    return dict(zip(df.ID, df.Target.fillna("").astype(str)))


def main():
    _, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    crnn = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
    cand = {k: load(p) for k, p in CANDS.items()}
    common = [i for i in crnn["v13"] if all(i in c for c in cand.values())]
    names = list(CANDS)
    cons = {i: consensus_vote([crnn[n][i] for n in CRNNS], weights=[1, 1, 1]) for i in common}
    sref = {i: {k: edit_distance(list(cand[k][i]), list(cons[i])) / max(len(cons[i]), 1) for k in names} for i in common}

    def score(m, idx):
        c, w = weighted_corpus_cer_wer([m[i] for i in idx], [ref[i] for i in idx])
        return 0.5 * c + 0.5 * w

    solo = {k: score({i: cand[k][i] for i in common}, common) for k in names}
    default = min(solo, key=solo.get)
    print("erreur seule par candidat :", {k: round(v, 4) for k, v in sorted(solo.items(), key=lambda x: x[1])})
    print("candidat par defaut :", default)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common))
    A = [common[k] for k in perm[: len(common) // 2]]
    B = [common[k] for k in perm[len(common) // 2:]]

    def final(pick):
        return {i: consensus_vote([crnn[n][i] for n in CRNNS] + [cand[pick(i)][i]], weights=[1, 1, 1, 2.5])
                for i in common}

    rules = {"0 actuelle": lambda i: min(names, key=lambda k: sref[i][k])}
    for m in (0.02, 0.05, 0.10, 0.20):
        def mk(m):
            def pick(i):
                best = min(names, key=lambda k: sref[i][k])
                return default if sref[i][default] <= sref[i][best] + m else best
            return pick
        rules[f"M marge {m}"] = mk(m)
    best_solo = min(solo.values())
    for mu in (0.5, 1.0, 2.0, 4.0):
        rules[f"P penalite {mu}"] = (lambda mu: lambda i: min(
            names, key=lambda k: sref[i][k] + mu * (solo[k] - best_solo)))(mu)

    outs, res = {}, {}
    print(f"\n{'regle':18s} {'tout':>7s} {'moitie A':>9s} {'moitie B':>9s}")
    for rn, pick in rules.items():
        outs[rn] = final(pick)
        res[rn] = (score(outs[rn], common), score(outs[rn], A), score(outs[rn], B))
        print(f"{rn:18s} {res[rn][0]:7.4f} {res[rn][1]:9.4f} {res[rn][2]:9.4f}")

    usable = [r for r in rules if not r.startswith("0")]
    best = min(usable, key=lambda r: res[r][1])
    print(f"\nmeilleure regle sur A : {best}")

    def per_id(m, idx):
        return (np.array([edit_distance(list(m[i]), list(ref[i])) for i in idx]),
                np.array([max(len(ref[i]), 1) for i in idx]),
                np.array([edit_distance(m[i].split(), ref[i].split()) for i in idx]),
                np.array([max(len(ref[i].split()), 1) for i in idx]))

    def fin(t, ix):
        ce, cl, we, wl = t
        return 0.5 * ce[ix].sum() / cl[ix].sum() + 0.5 * we[ix].sum() / wl[ix].sum()

    base_t, new_t = per_id(outs["0 actuelle"], B), per_id(outs[best], B)
    r2, n = np.random.default_rng(7), len(B)
    d = np.array([fin(base_t, ix) - fin(new_t, ix) for ix in (r2.integers(0, n, n) for _ in range(2000))])
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"gain sur B (jamais vue) : {res['0 actuelle'][2] - res[best][2]:+.4f}   IC95% [{lo:+.4f}, {hi:+.4f}]   "
          f"P(pas de gain) = {(d <= 0).mean():.3f}")
    print(">>> SIGNIFICATIF" if lo > 0 else ">>> non significatif")


if __name__ == "__main__":
    main()
