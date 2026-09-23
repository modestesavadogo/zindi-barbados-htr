"""Rétro-ingénierie de NOS sorties, en confrontant nos données aux affirmations d'un post Zindi (thread « Five
things that DON'T work », 2026-09-17) : formule de score exacte, plancher de lignes mal étiquetées, budget d'erreurs
par type (casse, balisage, vocabulaire), ratios de balisage, et sélection alignée sur la vraie métrique.

Formule annoncée dans le post (à vérifier avec les colonnes WER/CER du classement, qui seraient des MOYENNES
D'EDITIONS PAR LIGNE, pas des taux) :
    public = 0.5 * (1 - word_edits_per_line / 12) + 0.5 * (1 - char_edits_per_line / 55)
=> une édition de mot vaut 55/12 = 4.58 éditions de caractères. Nous optimisions jusqu'ici 0.5*CER + 0.5*WER en
micro-moyenne (rapport ~5.6 pour nos longueurs) : proche, pas identique.

Tout est mesuré sur le VAL propre (candidats non contaminés). 292 lignes pour le pipeline (CRNN propres), 475 pour
les analyses sans CRNN.
"""
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from split import split_train_val                            # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance   # noqa: E402
from tta import consensus_vote, _nw_align, GAP               # noqa: E402

CRNNS = ["stackmix", "h128", "v13"]
CANDS = {
    "production":  "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv",
    "pseudolabel": "notebooks/kaggle_output_qwen_pseudolabel/qwen_val_preds.csv",
    "grpo":        "notebooks/kaggle_output_grpo_eval_r2/qwen_val_preds.csv",
    "qwen_old":    "notebooks/kaggle_output_qwen/qwen_val_preds.csv",
    "qwen7b":      "notebooks/kaggle_output_qwen7b_finetune/qwen7b_val_preds.csv",
    "tridis":      "notebooks/kaggle_output_tridis_recover/tridis_val_preds.csv",
    "trocr":       "notebooks/kaggle_output_trocr_final/trocr_val_preds.csv",
}


def load(p):
    df = pd.read_csv(ROOT / p); df.columns = [c.strip() for c in df.columns]
    return dict(zip(df.ID, df.Target.fillna("").astype(str)))


def lb_score(preds, refs):
    ce = np.mean([edit_distance(list(p), list(r)) for p, r in zip(preds, refs)])
    we = np.mean([edit_distance(p.split(), r.split()) for p, r in zip(preds, refs)])
    return 0.5 * (1 - we / 12) + 0.5 * (1 - ce / 55), we, ce


def micro(preds, refs):
    c, w = weighted_corpus_cer_wer(list(preds), list(refs))
    return 1 - (0.5 * c + 0.5 * w)


def main():
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    train_vocab = Counter(w for t in tr.Target.astype(str) for w in t.split())
    P = {k: load(p) for k, p in CANDS.items()}
    names = list(P)
    crnn = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
    ids = [i for i in crnn["v13"] if all(i in p for p in P.values())]
    cons = {i: consensus_vote([crnn[n][i] for n in CRNNS], weights=[1, 1, 1]) for i in ids}

    def pipeline(pick_cost):
        out = {}
        for i in ids:
            best = min(names, key=lambda k: pick_cost(P[k][i], cons[i]))
            out[i] = consensus_vote([crnn[n][i] for n in CRNNS] + [P[best][i]], weights=[1, 1, 1, 2.5])
        return out

    O = pipeline(lambda a, b: edit_distance(list(a), list(b)))
    R = [ref[i] for i in ids]
    s_lb, we, ce = lb_score([O[i] for i in ids], R)
    print(f"=== 1. SCORE DU PIPELINE (val propre, {len(ids)} lignes) selon deux formules ===")
    print(f"  formule micro 0.5*CER+0.5*WER (la notre) : score = {micro([O[i] for i in ids], R):.4f}")
    print(f"  formule du post (edits/ligne, 12 et 55)   : score = {s_lb:.4f}   "
          f"[mots modifies/ligne {we:.3f}, caracteres modifies/ligne {ce:.2f}]")
    print(f"  part de l'erreur : mots {0.5*we/12:.4f} | caracteres {0.5*ce/55:.4f}  (erreur totale {1-s_lb:.4f})")
    L_c = np.mean([len(r) for r in R]); L_w = np.mean([len(r.split()) for r in R])
    print(f"  longueur moyenne des references val : {L_c:.1f} caracteres, {L_w:.1f} mots par ligne "
          f"(la formule divise par 55 et 12 : constantes)")

    print("\n=== 2. LIGNES ABIMEES : quelle part des erreurs portent les pires lignes ? ===")
    per = np.array([edit_distance(list(O[i]), list(ref[i])) for i in ids])
    order = np.argsort(-per); tot = per.sum()
    for frac in (0.015, 0.03, 0.05, 0.10):
        k = max(1, int(round(frac * len(ids))))
        print(f"  pires {100*frac:4.1f}% des lignes ({k:3d}) : {100*per[order[:k]].sum()/tot:5.1f}% de toutes les editions de caracteres")

    print("\n=== 3. LIGNES PROBABLEMENT MAL ETIQUETEES (475 lignes, sans CRNN) ===")
    ids5 = [i for i in ref if all(i in p for p in P.values())]
    rows = []
    for i in ids5:
        texts = [P[k][i] for k in names]
        pair = [edit_distance(list(a), list(b)) / max(len(a), len(b), 1)
                for x, a in enumerate(texts) for b in texts[x + 1:]]
        med = min(texts, key=lambda t: sum(edit_distance(list(t), list(o)) for o in texts))
        rows.append((i, float(np.mean(pair)), edit_distance(list(med), list(ref[i])) / max(len(ref[i]), 1), med))
    df = pd.DataFrame(rows, columns=["ID", "desacc_modeles", "dist_label", "med"])
    sus = df[(df.desacc_modeles < 0.35) & (df.dist_label > 0.6)]
    med_all = df.dist_label.mean()
    tot5 = sum(edit_distance(list(m), list(ref[i])) for i, m in zip(df.ID, df.med))
    sus_e = sum(edit_distance(list(m), list(ref[i])) for i, m in zip(sus.ID, sus.med))
    print(f"  modeles d'accord entre eux (desaccord moyen < 0.35) MAIS tres loin du label (> 60%) : "
          f"{len(sus)}/{len(df)} lignes ({100*len(sus)/len(df):.1f}%)")
    print(f"  elles portent {100*sus_e/tot5:.1f}% des editions de caracteres du candidat median")
    for r in sus.head(6).itertuples():
        print(f"    label  : {ref[r.ID][:80]!r}\n    modeles: {r.med[:80]!r}")

    print("\n=== 4. BUDGET D'ERREURS PAR TYPE (mots modifies du pipeline, val propre) ===")
    cat = Counter()
    for i in ids:
        a, b = _nw_align(ref[i].split(), O[i].split())
        for x, y in zip(a, b):
            if x == y:
                continue
            if x == GAP or y == GAP:
                cat["mot insere ou supprime (segmentation)"] += 1
            elif x.lower() == y.lower():
                cat["casse seule"] += 1
            elif "".join(ch for ch in x if ch.isalnum()).lower() == "".join(ch for ch in y if ch.isalnum()).lower():
                cat["balisage / ponctuation seuls (^ : & , ...)"] += 1
            elif train_vocab[x] > 0 and train_vocab[y] > 0:
                cat["les DEUX mots sont du vocabulaire courant"] += 1
            elif train_vocab[x] == 0:
                cat["verite hors vocabulaire d'entrainement"] += 1
            else:
                cat["mot predit hors vocabulaire"] += 1
    tw = sum(cat.values())
    for k, v in cat.most_common():
        print(f"  {v:4d}  {100*v/tw:5.1f}%  {k}")

    print("\n=== 5. RATIOS DE BALISAGE (nombre dans la prediction / nombre dans la reference) ===")
    def ratio(ch, m): return sum(m[i].count(ch) for i in ids) / max(1, sum(ref[i].count(ch) for i in ids))
    print(f"  {'':12s} {'&':>6s} {'^':>6s} {':':>6s} {'longueur':>9s}")
    for nm, m in list(P.items()) + [("PIPELINE", O)]:
        lr = sum(len(m[i]) for i in ids) / sum(len(ref[i]) for i in ids)
        print(f"  {nm:12s} {ratio('&', m):6.2f} {ratio('^', m):6.2f} {ratio(':', m):6.2f} {lr:9.3f}")

    print("\n=== 6. SELECTION ALIGNEE SUR LA METRIQUE (cout = car/55 + mots/12, mesure sur le consensus CRNN) ===")
    def cost_lb(a, b): return edit_distance(list(a), list(b)) / 55 + edit_distance(a.split(), b.split()) / 12
    def cost_w(a, b): return edit_distance(a.split(), b.split()) + 0.05 * edit_distance(list(a), list(b))
    for nm, fn in (("distance caracteres (actuelle)", lambda a, b: edit_distance(list(a), list(b))),
                   ("cout metrique car/55 + mots/12", cost_lb), ("mots d'abord (+0.05*car)", cost_w)):
        out = O if nm.startswith("distance") else pipeline(fn)
        s, w_, c_ = lb_score([out[i] for i in ids], R)
        print(f"  {nm:34s} score post {s:.4f} | micro {micro([out[i] for i in ids], R):.4f} | mots/ligne {w_:.3f} car/ligne {c_:.2f}")


if __name__ == "__main__":
    main()
