"""Reranker v39 : rerank_lib7 (distances, 7 candidats) + vraisemblance CTC de chaque candidat sous 6 CRNN (stackmix, h128, v13, v9, v8, xheight),
calculee sur les logits sauvegardes (val_logits.npz / test_logits.npz). CV (292 lignes propres, 4 tirages) : v38 0.9140 -> 0.9152.
Le vote final (3 CRNN + candidat choisi, w=2.5) est inchange."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import rerank_lib8 as L7                        # noqa: E402
from split import split_train_val               # noqa: E402
from metrics import edit_distance               # noqa: E402
from tta import consensus_vote                  # noqa: E402
import analyze_error_budget as E                # noqa: E402

NAMES, CRNNS, VAL = L7.NAMES, L7.CRNNS, L7.VAL   # 8 candidats (dont mc2)
CRALL = ["stackmix", "h128", "v13", "v9", "v8", "xheight"]
CRDIR = {n: ROOT / f"notebooks/kaggle_output_{n}" for n in CRALL}
VOC = {n: {c: j for j, c in enumerate(json.load(open(CRDIR[n] / "vocab.json", encoding="utf-8")))} for n in CRALL}
NEG = -1e30


def lsm(z):
    z = z.astype(np.float32); m = z.max(1, keepdims=True); s = z - m
    return s - np.log(np.exp(s).sum(1, keepdims=True))


def ctc_nll(lp, ids_):
    if not ids_:
        return 50.0
    L = len(ids_); S = 2 * L + 1; ext = np.zeros(S, dtype=int); ext[1::2] = ids_
    skip = np.zeros(S, dtype=bool); skip[2:] = (ext[2:] != 0) & (ext[2:] != ext[:-2])
    a = np.full(S, NEG, dtype=np.float64); a[0] = lp[0, 0]
    if S > 1:
        a[1] = lp[0, ext[1]]
    for t in range(1, lp.shape[0]):
        s1 = np.concatenate(([NEG], a[:-1])); s2 = np.concatenate(([NEG, NEG], a[:-2])); s2 = np.where(skip, s2, NEG)
        a = np.logaddexp(np.logaddexp(a, s1), s2) + lp[t, ext]
    f = np.logaddexp(a[-1], a[-2]) if S > 1 else a[-1]
    return float(min(-f, 200.0))


def line_ct(texts, lps):
    """texts {candidat: texte}, lps {crnn: log-softmax (T,V)} -> {candidat: [nll/car pour chaque CRNN de CRALL]}"""
    out = {}
    for k in NAMES:
        row = []
        for n in CRALL:
            idl = [VOC[n][c] for c in texts[k] if c in VOC[n]]
            row.append(ctc_nll(lps[n], idl) / (len(idl) + 1))
        out[k] = row
    return out


def ctfeat(ct, k):
    r = np.array(ct[k]); allr = np.array([ct[j] for j in NAMES]); rel = r - allr.min(0)
    return list(r) + [r.mean(), r.min(), r.max(), rel.mean(), rel.max(), float((allr.mean(1) < r.mean()).sum())]


def open_logits(split):
    return {n: np.load(CRDIR[n] / f"{split}_logits.npz") for n in CRALL}


def train(n_seeds=5):
    _, va = split_train_val(str(ROOT / "data/raw/Train.csv")); ref = dict(zip(va.ID, va.Target.astype(str)))
    P = {k: E.load(p) for k, p in VAL.items()}
    crnn = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
    ids = [i for i in crnn["v13"] if all(i in P[k] for k in NAMES)]
    VL = open_logits("val")
    X, Y, meta = [], [], []
    for i in ids:
        texts = {k: P[k][i] for k in NAMES}; cr = {n: crnn[n][i] for n in CRNNS}
        cons = consensus_vote([cr[n] for n in CRNNS], weights=[1, 1, 1])
        ct = line_ct(texts, {n: lsm(VL[n][i]) for n in CRALL})
        for k in NAMES:
            X.append(L7.feats(texts, cr, cons, k) + ctfeat(ct, k))
            Y.append(edit_distance(texts[k].split(), ref[i].split()) / 12 + edit_distance(list(texts[k]), list(ref[i])) / 55)
        meta.append(i)
    X, Y = np.array(X), np.array(Y); nk = len(NAMES)
    # controle : CV 8 plis (1 graine) avec CES caracteristiques -- doit retrouver ~0.915 (v38 : ~0.914)
    perm = np.random.default_rng(0).permutation(len(ids)); fin = {}
    for f in range(8):
        te = set(perm[f::8].tolist()); tr = [j for j in range(len(ids)) if j not in te]
        m = GradientBoostingRegressor(n_estimators=60, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)
        m.fit(np.vstack([X[j * nk:(j + 1) * nk] for j in tr]), np.concatenate([Y[j * nk:(j + 1) * nk] for j in tr]))
        for j in te:
            k = NAMES[int(np.argmin(m.predict(X[j * nk:(j + 1) * nk])))]
            fin[ids[j]] = consensus_vote([crnn[n][ids[j]] for n in CRNNS] + [P[k][ids[j]]], weights=[1, 1, 1, 2.5])
    cvs = E.lb_score([fin[i] for i in ids], [ref[i] for i in ids])[0]
    print(f"controle CV rerank_lib9 ({len(ids)} lignes, 1 graine) : {cvs:.4f}  (attendu ~0.917 (8 candidats, meilleure config trouvee : 150 arbres, lr 0.03))", flush=True)
    assert cvs > 0.9145 or len(NAMES) < 8, "controle CV insuffisant : arret"   # seuil calibre pour 8 candidats
    ms = [GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=s).fit(X, Y)
          for s in range(n_seeds)]
    print(f"reranker v41 entraine sur {len(ids)} lignes val x {nk} candidats ({n_seeds} graines)", flush=True)
    return ms


def pick(models, texts, crnn, cons, lps):
    ct = line_ct(texts, lps)
    x = np.array([L7.feats(texts, crnn, cons, k) + ctfeat(ct, k) for k in NAMES])
    p = np.mean([m.predict(x) for m in models], axis=0)
    return NAMES[int(np.argmin(p))]
