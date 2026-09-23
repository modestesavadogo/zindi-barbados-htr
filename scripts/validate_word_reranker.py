"""Validation croisee (PAR LIGNE) du reranker de mot v2 (scripts/word_reranker_lib.py : substitutions +
insertions + suppressions, un GradientBoostingClassifier par type de case) au-dessus du meilleur pipeline
connu (reranker de ligne rerank_lib10, base = v40/v41/v42).

Sorties : plafond (oracle, toutes cases confondues), score de base (sans correction), score du reranker de mot
en CV pour plusieurs marges, decompte des cases par type.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from split import split_train_val               # noqa: E402
from metrics import edit_distance                # noqa: E402
from tta import consensus_vote                   # noqa: E402
import analyze_error_budget as E                 # noqa: E402
import rerank_lib10 as LR                         # noqa: E402
import word_reranker_lib as W                     # noqa: E402


def lb_score(preds, refs):
    w = np.array([edit_distance(p.split(), r.split()) for p, r in zip(preds, refs)])
    c = np.array([edit_distance(list(p), list(r)) for p, r in zip(preds, refs)])
    return 0.5 * (1 - w.mean() / 12) + 0.5 * (1 - c.mean() / 55)


def oracle_line(ld):
    words = list(ld["base_words"])
    decisions = []
    for kind in ("sub", "del", "ins"):
        for pos, slot in ld["slots"][kind].items():
            t = W._correct_option(kind, ld["truth"], pos, slot)
            options = W._options(kind, slot)
            if isinstance(t, set):
                hit = next((o for o in options if o in t), None)
            else:
                hit = t if t in options else None
            if hit is not None:
                noop = slot["base"] if kind != "ins" else ""
                if hit != noop:
                    decisions.append((pos, kind, hit))
    for pos, kind, val in decisions:
        if kind == "sub": words[pos] = val
        elif kind == "del": words[pos] = None
    for pos, kind, val in sorted([d for d in decisions if d[1] == "ins"], key=lambda d: -d[0]):
        words.insert(pos, val)
    return " ".join(w for w in words if w is not None)


def main():
    _, va = split_train_val(str(ROOT / "data/raw/Train.csv")); ref = dict(zip(va.ID, va.Target.astype(str)))
    P = {k: E.load(p) for k, p in LR.VAL.items()}
    crnn = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
    ids = [i for i in crnn["v13"] if all(i in P[k] for k in LR.NAMES)]
    print(f"{len(ids)} lignes propres", flush=True)

    line_models = LR.train()
    cons = {i: consensus_vote([crnn[n][i] for n in W.CRNNS], weights=[1, 1, 1]) for i in ids}
    TL_val = {n: np.load(ROOT / f"notebooks/kaggle_output_{n}/val_logits.npz") for n in LR.CRALL}
    base_text = {}
    for i in ids:
        texts = {k: P[k][i] for k in LR.NAMES}
        crn = {n: crnn[n][i] for n in W.CRNNS}
        lps = {n: LR.lsm(TL_val[n][i]) for n in LR.CRALL if i in TL_val[n].files}
        k = LR.pick(line_models, texts, crn, cons[i], lps) if len(lps) == len(LR.CRALL) else min(
            LR.NAMES, key=lambda n: W._nd(texts[n], cons[i]))
        base_text[i] = consensus_vote([crnn[n][i] for n in W.CRNNS] + [texts[k]], weights=[1, 1, 1, 2.5])
    R = [ref[i] for i in ids]
    s_base = lb_score([base_text[i] for i in ids], R)
    print(f"score de BASE (pipeline actuel, sans correction de mot) : {s_base:.5f}", flush=True)

    vocab = W._load_train_vocab()
    lines = W.build_lines(ids, base_text, P, crnn, ref_texts=ref)
    val_logits_word = {n: np.load(W._LR10.CRDIR[n] / "val_logits.npz") for n in W.WORD_CTC_CRNNS}
    W.attach_ctc_lines(lines, val_logits_word)
    print("caracteristiques CTC attachees (substitutions)", flush=True)
    for kind in ("sub", "del", "ins"):
        n = sum(len(ld["slots"][kind]) for ld in lines.values())
        print(f"  cases '{kind}' : {n} ({n/len(ids):.2f}/ligne)")

    s_oracle = lb_score([oracle_line(lines[i]) for i in ids], R)
    print(f"PLAFOND (oracle, toutes cases) : {s_oracle:.5f}  (gain max possible : {s_oracle - s_base:+.5f})", flush=True)

    # --- CV par ligne : un jeu de modeles (sub/del/ins) par pli, reutilise pour tous les reglages de marge
    def fit_fold_models(kinds, seeds=(0, 1, 2), folds=8):
        cache = {}
        for sd in seeds:
            perm = np.random.default_rng(sd).permutation(len(ids))
            for f in range(folds):
                te_ids = [ids[j] for j in perm[f::folds]]; te = set(te_ids); tr_ids = [i for i in ids if i not in te]
                models = W.train_models({i: lines[i] for i in tr_ids}, vocab, kinds=kinds)
                cache[(sd, tuple(te_ids))] = models
        return cache

    def cv(kinds, margin, fold_models):
        seeds = sorted({sd for sd, _ in fold_models})
        out = []
        for sd in seeds:
            fin = {}
            for (sd2, te_ids), models in fold_models.items():
                if sd2 != sd:
                    continue
                for i in te_ids:
                    fin[i] = W.apply_line(lines[i], models, vocab, margin=margin, kinds=kinds)
            out.append(lb_score([fin[i] for i in ids], R))
        return float(np.mean(out)), float(np.std(out))

    print("\n--- reference : substitutions seules (comme la version validee, v42) ---", flush=True)
    fm_sub = fit_fold_models(("sub",))
    for margin in (0.3, 0.4, 0.5):
        m, s = cv(("sub",), margin, fm_sub)
        print(f"  sub seule, marge {margin:.1f} : {m:.5f} +-{s:.5f}  (gain vs base : {m - s_base:+.5f})", flush=True)

    print("\n--- + suppressions ---", flush=True)
    fm_subdel = fit_fold_models(("sub", "del"))
    for margin in (0.3, 0.4, 0.5):
        m, s = cv(("sub", "del"), margin, fm_subdel)
        print(f"  sub+del, marge {margin:.1f} : {m:.5f} +-{s:.5f}  (gain vs base : {m - s_base:+.5f})", flush=True)

    print("\n--- + insertions (sans suppressions, inactives) ---", flush=True)
    fm_subins = fit_fold_models(("sub", "ins"))
    best = None
    for margin in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
        m, s = cv(("sub", "ins"), margin, fm_subins)
        print(f"  sub+ins, marge {margin:.2f} : {m:.5f} +-{s:.5f}  (gain vs base : {m - s_base:+.5f})", flush=True)
        if best is None or m > best[1]:
            best = (margin, m)

    print("\n--- + insertions + suppressions (pour comparaison) ---", flush=True)
    fm_all = fit_fold_models(("sub", "del", "ins"))
    for margin in (0.0, 0.05, 0.1):
        m, s = cv(("sub", "del", "ins"), margin, fm_all)
        print(f"  sub+del+ins, marge {margin:.2f} : {m:.5f} +-{s:.5f}  (gain vs base : {m - s_base:+.5f})", flush=True)
        if m > best[1]:
            best = (margin, m)

    print(f"\nmeilleure config : marge {best[0]} -> {best[1]:.5f} "
          f"(gain {best[1]-s_base:+.5f}) | plafond {s_oracle:.5f}")
    if best[1] - s_base >= 0.002:
        print(">>> GAIN SUFFISANT (>= +0.002)")
    else:
        print(">>> gain insuffisant")


if __name__ == "__main__":
    main()
