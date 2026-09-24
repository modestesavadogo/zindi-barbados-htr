"""Pseudo-labels for the WHOLE test set with a calibrated per-line confidence.

Label source : the best submission (v43d) on the test lines.
Confidence   : a gradient-boosting regressor predicting the TRUE loss (words/12 + chars/55) of the final pipeline output from
               label-free features (agreement with the 8 candidates and 3 CRNN, CTC likelihood of the final text under 6 CRNN,
               length, changed-by-word-reranker flag). It is fitted on the 292 clean val lines with out-of-fold predictions,
               so the retained-fraction / label-noise table below is measured on lines the selector never saw.
Outputs      : data/pseudo_full_test.csv (all 1374 test lines with predicted loss and usefulness flags)
               scratchpad_pseudo_val_table.csv (val: prediction vs truth)
Usage        : python scripts/build_pseudo_labels_full.py
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from split import split_train_val                      # noqa: E402
from metrics import edit_distance                       # noqa: E402
from tta import consensus_vote                          # noqa: E402
from lm import CharNgramLM                              # noqa: E402
from decode_lm import beam_search_lm                    # noqa: E402
import analyze_error_budget as E                        # noqa: E402
import rerank_lib10 as LR                               # noqa: E402
import word_reranker_lib as W                           # noqa: E402
from decode_test_vote_qwen_arbitrated_nway import ALL_CANDIDATES, MODELS, BEAM, TOP_K, ORDER, BACKOFF, BAD_IDS  # noqa: E402

nd = lambda a, b: edit_distance(list(a), list(b)) / max(len(a), len(b), 1)
nw = lambda a, b: edit_distance(a.split(), b.split()) / max(len(a.split()), len(b.split()), 1)
lb_loss = lambda t, r: edit_distance(t.split(), r.split()) / 12 + edit_distance(list(t), list(r)) / 55


def line_features(final, cands, crnns, lps):
    dc = np.array([nd(final, cands[k]) for k in LR.NAMES]); dw = np.array([nw(final, cands[k]) for k in LR.NAMES])
    dr = np.array([nd(final, crnns[n]) for n in LR.CRNNS])
    ctc = []
    for n in LR.CRALL:
        idl = [LR.VOC[n][c] for c in final if c in LR.VOC[n]]
        ctc.append(LR.ctc_nll(lps[n], idl) / (len(idl) + 1))
    ctc = np.array(ctc)
    return [dc.mean(), dc.min(), np.median(dc), float((dc < 0.05).sum()), float((dc < 0.15).sum()), dw.mean(), dw.min(),
            float((dw < 0.001).sum()), dr.mean(), dr.min(), dr.max(), ctc.mean(), ctc.min(), ctc.max(), len(final), len(final.split())]


def main():
    W.WORD_CTC_CRNNS = LR.CRALL
    # ---------------- validation side : final output out-of-fold (word stage), true loss known ----------------
    _, va = split_train_val(str(ROOT / "data/raw/Train.csv")); ref = dict(zip(va.ID, va.Target.astype(str)))
    P = {k: E.load(p) for k, p in LR.VAL.items()}
    crnn = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
    ids = [i for i in crnn["v13"] if all(i in P[k] for k in LR.NAMES)]
    line_models = LR.train()
    cons = {i: consensus_vote([crnn[n][i] for n in W.CRNNS], weights=[1, 1, 1]) for i in ids}
    TL = {n: np.load(ROOT / f"notebooks/kaggle_output_{n}/val_logits.npz") for n in LR.CRALL}
    base_val = {}
    for i in ids:
        texts = {k: P[k][i] for k in LR.NAMES}; crn = {n: crnn[n][i] for n in W.CRNNS}
        lps = {n: LR.lsm(TL[n][i]) for n in LR.CRALL}
        k = LR.pick(line_models, texts, crn, cons[i], lps)
        base_val[i] = consensus_vote([crnn[n][i] for n in W.CRNNS] + [texts[k]], weights=[1, 1, 1, 2.5])
    vocab = W._load_train_vocab()
    lines = W.build_lines(ids, base_val, P, crnn, ref_texts=ref)
    W.attach_ctc_lines(lines, {n: np.load(W._LR10.CRDIR[n] / "val_logits.npz") for n in LR.CRALL})
    perm = np.random.default_rng(0).permutation(len(ids)); final_val = {}
    for f in range(8):
        te_ids = [ids[j] for j in perm[f::8]]; te = set(te_ids)
        models = W.train_models({i: lines[i] for i in ids if i not in te}, vocab, kinds=("sub", "ins"))
        for i in te_ids:
            final_val[i] = W.apply_line(lines[i], models, vocab, margin=0.05, kinds=("sub", "ins"))
    Xv, Yv, crnn_wrong_v = [], [], []
    for i in ids:
        lps = {n: LR.lsm(TL[n][i]) for n in LR.CRALL}
        Xv.append(line_features(final_val[i], {k: P[k][i] for k in LR.NAMES}, {n: crnn[n][i] for n in LR.CRNNS}, lps) + [float(final_val[i] != base_val[i])])
        Yv.append(lb_loss(final_val[i], ref[i]))
        crnn_wrong_v.append(crnn["v13"][i] != ref[i])
    Xv, Yv = np.array(Xv), np.array(Yv)
    print(f"val: {len(ids)} lines, true loss of the final output {Yv.mean():.4f}", flush=True)

    # out-of-fold confidence on val
    oof = np.zeros(len(ids)); perm2 = np.random.default_rng(1).permutation(len(ids))
    for f in range(8):
        te = perm2[f::8]; tr = np.setdiff1d(np.arange(len(ids)), te)
        m = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=0).fit(Xv[tr], Yv[tr])
        oof[te] = m.predict(Xv[te])
    from scipy.stats import spearmanr
    print(f"confidence model: Spearman(pred loss, true loss) on held-out folds = {spearmanr(oof, Yv)[0]:+.3f}", flush=True)
    final_model = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=0).fit(Xv, Yv)

    refchars = np.array([len(ref[i]) for i in ids]); refwords = np.array([len(ref[i].split()) for i in ids])
    cerv = np.array([edit_distance(list(final_val[i]), list(ref[i])) for i in ids]); werv = np.array([edit_distance(final_val[i].split(), ref[i].split()) for i in ids])
    exact = np.array([final_val[i] == ref[i] for i in ids])
    order = np.argsort(oof); rows = []
    print("\nkeep the k% most confident val lines (out-of-fold) -> label noise of the KEPT lines", flush=True)
    print(" keep%  lines  char-err%  word-err%  exact%  | of kept: CRNN v13 wrong (= informative)")
    for pct in (20, 30, 40, 50, 60, 70, 80, 90, 100):
        k = int(round(len(ids) * pct / 100)); sel = order[:k]
        print(f" {pct:4d}  {k:5d}  {100*cerv[sel].sum()/refchars[sel].sum():8.2f}  {100*werv[sel].sum()/refwords[sel].sum():9.2f}  "
              f"{100*exact[sel].mean():6.1f}  | {int(np.array(crnn_wrong_v)[sel].sum())} lines ({100*np.array(crnn_wrong_v)[sel].mean():.0f}%)", flush=True)
    pd.DataFrame({"id": ids, "pred_loss": oof, "true_loss": Yv, "exact": exact, "crnn_v13_wrong": crnn_wrong_v}).to_csv(ROOT / "scratchpad_pseudo_val_table.csv", index=False)

    # ---------------- test side : label = v43d, features from candidates / CRNN / logits ----------------
    sub = pd.read_csv(ROOT / "submissions/vote4_word_reranker_v43d.csv"); sub.columns = [c.strip() for c in sub.columns]
    final_test = dict(zip(sub.ID, sub.Target.fillna("").astype(str)))
    v41 = pd.read_csv(ROOT / "submissions/vote4_compliant_rerank_ctc8_v41.csv"); v41.columns = [c.strip() for c in v41.columns]
    base_test = dict(zip(v41.ID, v41.Target.fillna("").astype(str)))
    cand_test = {k: E.load(str(ALL_CANDIDATES[k])) for k in LR.NAMES}
    train_full = pd.read_csv(ROOT / "data/raw/Train.csv"); train_full = train_full[~train_full.ID.isin(BAD_IDS)]
    lmm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(train_full.Target.astype(str).tolist())
    crnn_test = {}
    for name, (d, alpha, beta) in MODELS.items():
        vc = json.load(open(ROOT / d / "vocab.json", encoding="utf-8")); data = np.load(ROOT / d / "test_logits.npz")
        crnn_test[name] = {t: beam_search_lm(data[t].astype(np.float32), vc, lm=lmm, alpha=alpha, beta=beta, beam_width=BEAM, top_k=TOP_K) for t in data.files}
    v13_test = crnn_test["v13"]
    TT = {n: np.load(ROOT / f"notebooks/kaggle_output_{n}/test_logits.npz") for n in LR.CRALL}
    tids = [i for i in final_test if all(i in cand_test[k] for k in LR.NAMES) and all(i in crnn_test[n] for n in LR.CRNNS)]
    Xt = []
    for i in tids:
        lps = {n: LR.lsm(TT[n][i]) for n in LR.CRALL}
        Xt.append(line_features(final_test[i], {k: cand_test[k][i] for k in LR.NAMES}, {n: crnn_test[n][i] for n in LR.CRNNS}, lps) + [float(final_test[i] != base_test[i])])
    pred = final_model.predict(np.array(Xt))
    out = pd.DataFrame({"ID": tids, "Target": [final_test[i] for i in tids], "pred_loss": pred, "crnn_v13_differs": [v13_test[i] != final_test[i] for i in tids]})
    out.to_csv(ROOT / "data/pseudo_full_test.csv", index=False)
    print(f"\ntest: {len(out)} lines scored -> data/pseudo_full_test.csv", flush=True)
    print(" keep%  lines  (same fraction thresholds as on val: pred-loss quantiles of val)")
    for pct in (20, 30, 40, 50, 60, 70, 80, 90):
        thr = np.quantile(oof, pct / 100); n = int((pred <= thr).sum())
        inf = int(((pred <= thr) & out.crnn_v13_differs.values).sum())
        print(f" {pct:4d}  {n:5d}  (threshold pred_loss <= {thr:.4f}; CRNN v13 disagrees with the label on {inf} of them)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
