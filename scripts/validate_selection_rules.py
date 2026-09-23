"""Valide sur le VAL (candidats NON contamines) plusieurs REGLES DE SELECTION pour l'arbitrage
par ligne, avant d'en soumettre une sur le test.

Regle actuelle (A) : candidat le plus proche (distance d'edition) du consensus des 3 CRNN.
Nouvelles regles :
  B  medoide : candidat le plus proche de TOUS les autres candidats (accord entre systemes
     independants, esprit ROVER/MBR). Le MBR sur N-best d'UN modele avait echoue ; ici on fait
     voter des systemes independants, ce qui est different.
  C  A + lambda*B
  F  vraisemblance CTC : -log P(candidat | image) sous les logits des 3 CRNN (garde toute la
     distribution de probabilite, pas seulement le meilleur texte decode).
  H  F + mu*B
  D  ORACLE (meilleur choix possible) : plafond, pas une regle utilisable.

Protocole : moitie A pour choisir la regle/param, moitie B (jamais vue) pour confirmer, bootstrap
de la difference vs la regle actuelle. Metrique : 0.5*CER + 0.5*WER micro-moyennes (officielle).
Candidats non contamines seulement (les checkpoints fulldata ont vu le val).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                                   # noqa: E402
from split import split_train_val                            # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance   # noqa: E402
from decode_lm import beam_search_lm                         # noqa: E402
from tta import consensus_vote                               # noqa: E402

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",      0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",       0.8, 0.0),
}
CANDS = {
    "production":  "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv",
    "qwen7b":      "notebooks/kaggle_output_qwen7b_finetune/qwen7b_val_preds.csv",
    "pseudolabel": "notebooks/kaggle_output_qwen_pseudolabel/qwen_val_preds.csv",
    "qwen_old":    "notebooks/kaggle_output_qwen/qwen_val_preds.csv",
    "grpo":        "notebooks/kaggle_output_grpo_eval_r2/qwen_val_preds.csv",
    "tridis":      "notebooks/kaggle_output_tridis_recover/tridis_val_preds.csv",
    "trocr":       "notebooks/kaggle_output_trocr_final/trocr_val_preds.csv",
}
CACHE = ROOT / "scratchpad_cache_val_crnn.pkl"
BIG = 1e4


def ctc_nll(logits, c2i, text):
    ids = [c2i[c] for c in text if c in c2i]
    dropped = len(text) - len(ids)
    if not ids:
        return BIG
    lp = F.log_softmax(torch.from_numpy(logits.astype(np.float32)), dim=-1).unsqueeze(1)
    T = lp.shape[0]
    loss = F.ctc_loss(lp, torch.tensor([ids]), torch.tensor([T]), torch.tensor([len(ids)]),
                      blank=0, reduction="sum", zero_infinity=False)
    v = loss.item()
    if not np.isfinite(v):
        v = BIG
    return v + 5.0 * dropped


def main():
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    clean = set(pd.read_csv(ROOT / "data/clean_eval_ids.csv").ID)

    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())
    ids = None
    crnn_txt, crnn_logits, vocabs = {}, {}, {}
    if CACHE.exists():
        crnn_txt = pickle.load(open(CACHE, "rb"))
    for name, (d, alpha, beta) in CRNNS.items():
        vocabs[name] = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        z = np.load(ROOT / d / "val_logits.npz")
        crnn_logits[name] = {i: z[i] for i in z.files}
    common = [i for i in ref if i in clean and all(i in crnn_logits[n] for n in CRNNS)]
    cand_txt = {}
    for k, p in CANDS.items():
        df = pd.read_csv(ROOT / p); df.columns = [c.strip() for c in df.columns]
        cand_txt[k] = dict(zip(df.ID, df.Target.fillna("").astype(str)))
    common = [i for i in common if all(i in cand_txt[k] for k in CANDS)]
    print(f"{len(common)} lignes val propres communes, {len(CANDS)} candidats non contamines")

    if not crnn_txt:
        for name, (d, alpha, beta) in CRNNS.items():
            print("decodage", name, flush=True)
            crnn_txt[name] = {i: beam_search_lm(crnn_logits[name][i].astype(np.float32), vocabs[name], lm=lm,
                                                 alpha=alpha, beta=beta, beam_width=24, top_k=8)
                              for i in common}
        pickle.dump(crnn_txt, open(CACHE, "wb"))
    c2i = {n: {c: k for k, c in enumerate(vocabs[n]) if k > 0} for n in CRNNS}

    names = list(CANDS)
    feats = {}
    for i in common:
        cons = consensus_vote([crnn_txt[n][i] for n in CRNNS], weights=[1.0, 1.0, 1.0])
        texts = {k: cand_txt[k][i] for k in names}
        L = max(len(cons), 1)
        s_ref = {k: edit_distance(list(texts[k]), list(cons)) / L for k in names}
        s_med = {k: np.mean([edit_distance(list(texts[k]), list(texts[j])) for j in names if j != k]) / L
                 for k in names}
        s_ctc = {k: np.mean([ctc_nll(crnn_logits[n][i], c2i[n], texts[k]) for n in CRNNS]) / max(len(texts[k]), 1)
                 for k in names}
        s_gt = {k: edit_distance(list(texts[k]), list(ref[i])) for k in names}
        feats[i] = dict(texts=texts, s_ref=s_ref, s_med=s_med, s_ctc=s_ctc, s_gt=s_gt)

    rules = {"A_referent(actuelle)": lambda f, k: f["s_ref"][k],
             "B_medoide": lambda f, k: f["s_med"][k],
             "F_ctc": lambda f, k: f["s_ctc"][k]}
    for lam in (0.5, 1.0, 2.0):
        rules[f"C_A+{lam}B"] = (lambda l: lambda f, k: f["s_ref"][k] + l * f["s_med"][k])(lam)
    for mu in (1.0, 3.0, 10.0):
        rules[f"H_F+{mu}B"] = (lambda m: lambda f, k: f["s_ctc"][k] + m * f["s_med"][k])(mu)
    rules["D_ORACLE"] = lambda f, k: f["s_gt"][k]

    def final_text(i, rule):
        f = feats[i]
        best = min(names, key=lambda k: rule(f, k))
        return consensus_vote([crnn_txt[n][i] for n in CRNNS] + [f["texts"][best]], weights=[1, 1, 1, 2.5]), f["texts"][best]

    refs = {i: ref[i] for i in common}

    def score(idx, mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in idx], [refs[i] for i in idx])
        return 0.5 * c + 0.5 * w

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common))
    A = [common[k] for k in perm[: len(common) // 2]]
    B = [common[k] for k in perm[len(common) // 2:]]

    print("\n--- candidats seuls (texte brut) sur toutes les lignes ---")
    for k in names:
        print(f"  {k:12s} {score(common, {i: feats[i]['texts'][k] for i in common}):.4f}")

    results, outs = {}, {}
    print("\n--- regles de selection : vote final (3 CRNN + candidat choisi, w=2.5) ---")
    print(f"{'regle':22s} {'tout':>8s} {'moitie A':>9s} {'moitie B':>9s}   texte choisi seul (tout)")
    for rn, rule in rules.items():
        fin, raw = {}, {}
        for i in common:
            fin[i], raw[i] = final_text(i, rule)
        outs[rn] = fin
        results[rn] = (score(common, fin), score(A, fin), score(B, fin))
        print(f"{rn:22s} {results[rn][0]:8.4f} {results[rn][1]:9.4f} {results[rn][2]:9.4f}   {score(common, raw):.4f}")

    usable = [r for r in rules if r != "D_ORACLE"]
    best = min(usable, key=lambda r: results[r][1])
    print(f"\nmeilleure regle sur A : {best}")
    if best == "A_referent(actuelle)":
        print(">>> La regle actuelle reste la meilleure sur A : rien a changer.")
        return

    def per_id(mapping):
        ce = np.array([edit_distance(list(mapping[i]), list(refs[i])) for i in B])
        cl = np.array([max(len(refs[i]), 1) for i in B])
        we = np.array([edit_distance(mapping[i].split(), refs[i].split()) for i in B])
        wl = np.array([max(len(refs[i].split()), 1) for i in B])
        return ce, cl, we, wl

    base, new = per_id(outs["A_referent(actuelle)"]), per_id(outs[best])

    def fin(t, idx):
        ce, cl, we, wl = t
        return 0.5 * ce[idx].sum() / cl[idx].sum() + 0.5 * we[idx].sum() / wl[idx].sum()

    r2, n = np.random.default_rng(7), len(B)
    diffs = np.array([fin(base, ix) - fin(new, ix) for ix in (r2.integers(0, n, n) for _ in range(2000))])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"\ngain sur B (jamais vue) de {best} vs regle actuelle : {results['A_referent(actuelle)'][2] - results[best][2]:+.4f}")
    print(f"IC95% bootstrap : [{lo:+.4f}, {hi:+.4f}]   P(pas de gain) = {(diffs <= 0).mean():.3f}")
    print(">>> SIGNIFICATIF" if lo > 0 else ">>> non significatif")


if __name__ == "__main__":
    main()
