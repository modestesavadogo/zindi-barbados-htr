"""Le juge 7B bat-il l'arbitre actuel ? Valide sur le VAL propre avec les scores de vraisemblance du juge
(notebooks/qwen7b_judge -> judge_val.csv). Le juge (7B round 1) n'a jamais vu le val ; les 8 candidats non plus.

Regles de selection comparees (candidat choisi ligne par ligne) :
  A   referent CRNN (actuelle) : distance d'edition au consensus des 3 CRNN
  J1  -log P(texte | image) total (probabilite de sequence)
  J2  NLL moyenne par jeton du texte (sans les 2 jetons de fin)
  Cb  A + b * (NLL totale / longueur du consensus)   [combinaison, b choisi sur la moitie A]
  D   ORACLE (plafond)

Deux mesures :
  (1) SELECTION SEULE sur les 475 lignes (aucun CRNN, texte choisi brut) : puissance propre du juge ;
  (2) pipeline complet (vote 3 CRNN + candidat choisi, poids 2.5) sur les 292 lignes propres, moitie A pour choisir,
      moitie B (jamais vue) pour confirmer par bootstrap.
Diagnostic : la REFERENCE a-t-elle une NLL inferieure a tout candidat ? (le juge « reconnait-il » la verite ?)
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
    "pseudolabel": "notebooks/kaggle_output_qwen_pseudolabel/qwen_val_preds.csv",
    "grpo":        "notebooks/kaggle_output_grpo_eval_r2/qwen_val_preds.csv",
    "qwen_old":    "notebooks/kaggle_output_qwen/qwen_val_preds.csv",
    "qwen7b_r1":   "notebooks/kaggle_output_qwen7b_finetune/qwen7b_val_preds.csv",
    "qwen7b_r2":   "notebooks/kaggle_output_qwen7b_round2/qwen7b_val_preds.csv",
    "tridis":      "notebooks/kaggle_output_tridis_recover/tridis_val_preds.csv",
    "trocr":       "notebooks/kaggle_output_trocr_final/trocr_val_preds.csv",
}


def load(p):
    df = pd.read_csv(ROOT / p); df.columns = [c.strip() for c in df.columns]
    return dict(zip(df.ID, df.Target.fillna("").astype(str)))


def main(judge_path):
    _, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    cand = {k: load(p) for k, p in CANDS.items()}
    names = list(CANDS)
    ids_all = [i for i in ref if all(i in c for c in cand.values())]

    j = pd.read_csv(judge_path).fillna("")
    j = j[j.split == "val"]
    J = {(r.ID, r.text): (r.nll_all, r.nll_end, r.ntok) for r in j.itertuples()}
    miss = sum(1 for i in ids_all for k in names if (i, cand[k][i]) not in J)
    print(f"{len(ids_all)} lignes val, {len(J)} textes notes, {miss} (ligne,candidat) sans note")
    ids_all = [i for i in ids_all if all((i, cand[k][i]) in J for k in names)]

    def nll(i, k):   return J[(i, cand[k][i])][0]
    def nll_t(i, k): a, e, n = J[(i, cand[k][i])]; return (a - e) / max(n - 2, 1)
    dist = {i: {k: edit_distance(list(cand[k][i]), list(ref[i])) for k in names} for i in ids_all}

    def raw_score(pick, idx):
        c, w = weighted_corpus_cer_wer([cand[pick(i)][i] for i in idx], [ref[i] for i in idx])
        return 0.5 * c + 0.5 * w

    print("\n=== (1) SELECTION SEULE, texte brut, toutes les lignes val ===")
    best_single = min(raw_score((lambda k: lambda i: k)(k), ids_all) for k in names)
    print(f"meilleur candidat seul : {best_single:.4f}")
    for rn, pick in {"J1 NLL totale": lambda i: min(names, key=lambda k: nll(i, k)),
                     "J2 NLL/jeton": lambda i: min(names, key=lambda k: nll_t(i, k)),
                     "ORACLE": lambda i: min(names, key=lambda k: dist[i][k])}.items():
        print(f"  {rn:16s} {raw_score(pick, ids_all):.4f}")
    # la reference est-elle « reconnue » ?
    refs = {(r.ID): (r.nll_all) for r in j.itertuples() if r.text == ref.get(r.ID)}
    ok = [i for i in ids_all if i in refs and refs[i] <= min(nll(i, k) for k in names) + 1e-9]
    print(f"  la REFERENCE a la NLL la plus basse (<= tout candidat) sur {len(ok)}/{len(ids_all)} lignes "
          f"({100*len(ok)/max(len(ids_all),1):.1f}%)")
    sel = {i: min(names, key=lambda k: nll(i, k)) for i in ids_all}
    best_i = {i: min(dist[i].values()) for i in ids_all}
    print(f"  J1 choisit un candidat de distance minimale a la verite sur "
          f"{100*np.mean([dist[i][sel[i]] == best_i[i] for i in ids_all]):.1f}% des lignes")

    print("\n=== (2) PIPELINE COMPLET sur les lignes propres (vote 3 CRNN + candidat choisi, w=2.5) ===")
    crnn = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
    ids = [i for i in ids_all if all(i in crnn[n] for n in CRNNS)]
    cons = {i: consensus_vote([crnn[n][i] for n in CRNNS], weights=[1, 1, 1]) for i in ids}
    sref = {i: {k: edit_distance(list(cand[k][i]), list(cons[i])) / max(len(cons[i]), 1) for k in names} for i in ids}
    z = {i: {k: nll(i, k) / max(len(cons[i]), 1) for k in names} for i in ids}
    print(f"{len(ids)} lignes propres")

    def fscore(m, idx):
        c, w = weighted_corpus_cer_wer([m[i] for i in idx], [ref[i] for i in idx])
        return 0.5 * c + 0.5 * w

    rules = {"A referent (actuelle)": lambda i: min(names, key=lambda k: sref[i][k]),
             "J1 NLL totale": lambda i: min(names, key=lambda k: z[i][k]),
             "J2 NLL/jeton": lambda i: min(names, key=lambda k: nll_t(i, k))}
    for b in (0.25, 0.5, 1.0, 2.0, 4.0):
        rules[f"C  A + {b}*NLL"] = (lambda b: lambda i: min(names, key=lambda k: sref[i][k] + b * z[i][k]))(b)
    rules["D ORACLE"] = lambda i: min(names, key=lambda k: dist[i][k])

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(ids))
    A = [ids[k] for k in perm[: len(ids) // 2]]
    B = [ids[k] for k in perm[len(ids) // 2:]]
    outs, res = {}, {}
    print(f"{'regle':24s} {'tout':>7s} {'moitie A':>9s} {'moitie B':>9s}")
    for rn, pick in rules.items():
        outs[rn] = {i: consensus_vote([crnn[n][i] for n in CRNNS] + [cand[pick(i)][i]], weights=[1, 1, 1, 2.5])
                    for i in ids}
        res[rn] = (fscore(outs[rn], ids), fscore(outs[rn], A), fscore(outs[rn], B))
        print(f"{rn:24s} {res[rn][0]:7.4f} {res[rn][1]:9.4f} {res[rn][2]:9.4f}")

    usable = [r for r in rules if not r.startswith(("A", "D"))]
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

    base_t, new_t = per_id(outs["A referent (actuelle)"], B), per_id(outs[best], B)
    r2, n = np.random.default_rng(7), len(B)
    d = np.array([fin(base_t, ix) - fin(new_t, ix) for ix in (r2.integers(0, n, n) for _ in range(2000))])
    lo, hi = np.percentile(d, [2.5, 97.5])
    gain = res["A referent (actuelle)"][2] - res[best][2]
    print(f"gain sur B (jamais vue) : {gain:+.4f}   IC95% [{lo:+.4f}, {hi:+.4f}]   P(pas de gain) = {(d <= 0).mean():.3f}")
    print(">>> SIGNIFICATIF (meilleur que l'arbitre actuel)" if lo > 0
          else (">>> PIRE de facon significative" if hi < 0 else ">>> non significatif"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "notebooks/kaggle_output_qwen7b_judge/judge_val.csv")
