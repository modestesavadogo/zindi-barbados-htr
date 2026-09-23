"""Reranker de mot entraine sur les 475 lignes du val fige (au lieu de 292), en respectant strictement la
contamination des CRNN : stackmix/h128/v9/v8 ont fuite sur 183/475 lignes (entraines avant l'exclusion finale
des mauvais IDs, cf. scripts/test_ensemble_3crnn.py) -- ils ne sont JAMAIS utilises comme source (vote ou CTC)
sur ces 183 lignes. v13 et xheight, propres sur les 475, servent de base commune partout.

  - 292 lignes "propres" (data/clean_eval_ids.csv)      : 4 votants texte (stackmix,h128,v13,xheight) + CTC sur 6 CRNN
  - 183 lignes restantes (475 - 292)                     : 2 votants texte (v13,xheight)              + CTC sur 2 CRNN

Necessite scripts/build_extended_val.py execute au prealable (decode v13/xheight/stackmix/h128 sur les 475).
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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


def main():
    _, va = split_train_val(str(ROOT / "data/raw/Train.csv")); ref = dict(zip(va.ID, va.Target.astype(str)))
    P = {k: E.load(p) for k, p in LR.VAL.items()}
    clean_292 = set(pd.read_csv(ROOT / "data/clean_eval_ids.csv").ID)
    ids = [i for i in va.ID if all(i in P[k] for k in LR.NAMES)]
    print(f"{len(ids)} lignes val au total ({len([i for i in ids if i in clean_292])} propres, "
          f"{len([i for i in ids if i not in clean_292])} supplementaires)", flush=True)

    # ---------- CRNN texte : v13/xheight fraichement decodes sur les 475 (couvrent tout le val fige).
    # stackmix/h128 : PAS de logits pour les 183 lignes supplementaires (evalues sur un decoupage plus ancien) --
    # cache existant (292 lignes) reutilise tel quel, jamais etendu au-dela de ce qu'il couvre reellement. ----------
    crnn_full = {}
    for n in ("v13", "xheight"):
        d = pd.read_csv(ROOT / f"data/ext_val_{n}.csv")
        crnn_full[n] = dict(zip(d.ID, d.Target.fillna("").astype(str)))
        assert all(i in crnn_full[n] for i in ids), f"{n} incomplet"
    crnn_pkl_texts = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
    for n in ("stackmix", "h128"):
        crnn_full[n] = dict(crnn_pkl_texts[n])   # 292 lignes seulement -- .get() plus bas gere l'absence

    # ---------- base text : pipeline deploye (3 CRNN stackmix/h128/v13) sur les 292 lignes propres, ou ce
    # mecanisme est calculable a l'identique de la production. Sur les 183 lignes supplementaires, stackmix/h128
    # n'existent pas (pas seulement contamines -- absents, cf. plus haut) : repli sur v13+xheight seuls (meme
    # poids 2.5 pour le candidat choisi), repli EXPLICITE et documente, pas une extrapolation silencieuse. ----------
    line_models = LR.train()
    cons3 = {i: consensus_vote([crnn_full[n][i] for n in W.CRNNS], weights=[1, 1, 1]) for i in ids if i in clean_292}
    cons2 = {i: consensus_vote([crnn_full["v13"][i], crnn_full["xheight"][i]], weights=[1, 1]) for i in ids if i not in clean_292}
    TL_val = {n: np.load(ROOT / f"notebooks/kaggle_output_{n}/val_logits.npz") for n in LR.CRALL}
    base_text = {}
    for i in clean_292 & set(ids):
        texts = {k: P[k][i] for k in LR.NAMES}
        crn = {n: crnn_full[n][i] for n in W.CRNNS}
        lps = {n: LR.lsm(TL_val[n][i]) for n in LR.CRALL if i in TL_val[n].files}
        k = LR.pick(line_models, texts, crn, cons3[i], lps) if len(lps) == len(LR.CRALL) else min(
            LR.NAMES, key=lambda n: W._nd(texts[n], cons3[i]))
        base_text[i] = consensus_vote([crnn_full[n][i] for n in W.CRNNS] + [texts[k]], weights=[1, 1, 1, 2.5])
    for i in [j for j in ids if j not in clean_292]:
        texts = {k: P[k][i] for k in LR.NAMES}
        k = min(LR.NAMES, key=lambda n: W._nd(texts[n], cons2[i]))
        base_text[i] = consensus_vote([crnn_full["v13"][i], crnn_full["xheight"][i], texts[k]], weights=[1, 1, 2.5])
    R = [ref[i] for i in ids]
    s_base = lb_score([base_text[i] for i in ids], R)
    print(f"score de BASE (475 lignes) : {s_base:.5f}", flush=True)

    # ---------- sources par ligne : riches sur les 292 propres, reduites (v13+xheight) ailleurs ----------
    crnn_by_line = {i: (["stackmix", "h128", "v13", "xheight"] if i in clean_292 else ["v13", "xheight"]) for i in ids}
    ctc_by_line = {i: (list(LR.CRALL) if i in clean_292 else ["v13", "xheight"]) for i in ids}
    ctc_logits = {n: np.load(W._LR10.CRDIR[n] / "val_logits.npz") for n in LR.CRALL}

    vocab = W._load_train_vocab()
    import sys as _s; USE_LM = '--lm' in _s.argv
    if USE_LM:
        W.WORD_LM = W._load_word_lm(); print('modele de langage mot charge (bigramme, stupid backoff)', flush=True)
    lines = W.build_lines(ids, base_text, P, crnn_full, ref_texts=ref, crnn_sources_by_line=crnn_by_line)
    W.attach_ctc_lines(lines, ctc_logits, ctc_sources_by_line=ctc_by_line)
    for kind in ("sub", "del", "ins"):
        n = sum(len(ld["slots"][kind]) for ld in lines.values())
        print(f"  cases '{kind}' : {n} ({n/len(ids):.2f}/ligne)")

    def oracle_line(ld):
        words = list(ld["base_words"]); decisions = []
        for kind in ("sub", "del", "ins"):
            for pos, slot in ld["slots"][kind].items():
                t = W._correct_option(kind, ld["truth"], pos, slot)
                options = W._options(kind, slot)
                hit = (next((o for o in options if o in t), None) if isinstance(t, set)
                       else (t if t in options else None))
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

    s_oracle = lb_score([oracle_line(lines[i]) for i in ids], R)
    print(f"PLAFOND (475 lignes) : {s_oracle:.5f}  (gain max : {s_oracle - s_base:+.5f})", flush=True)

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
        seeds = sorted({sd for sd, _ in fold_models}); out = []
        for sd in seeds:
            fin = {}
            for (sd2, te_ids), models in fold_models.items():
                if sd2 != sd: continue
                for i in te_ids:
                    fin[i] = W.apply_line(lines[i], models, vocab, margin=margin, kinds=kinds)
            out.append(lb_score([fin[i] for i in ids], R))
        return float(np.mean(out)), float(np.std(out))

    print("\n--- 475 lignes, sub+ins ---", flush=True)
    fm = fit_fold_models(("sub", "ins"))
    best = None
    for margin in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
        m, s = cv(("sub", "ins"), margin, fm)
        print(f"  marge {margin:.2f} : {m:.5f} +-{s:.5f}  (gain vs base : {m - s_base:+.5f})", flush=True)
        if best is None or m > best[1]:
            best = (margin, m)
    print(f"\nmeilleure config (475 lignes) : marge {best[0]} -> {best[1]:.5f} "
          f"(gain {best[1]-s_base:+.5f}) | plafond {s_oracle:.5f}")
    print(">>> reference (292 lignes, v43 deploye) : gain CV +0.0037 (score 0.92200)")
    if best[1] - s_base >= 0.002:
        print(">>> GAIN SUFFISANT (>= +0.002)")
    else:
        print(">>> gain insuffisant")


if __name__ == "__main__":
    main()
