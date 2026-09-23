"""Validate the WORD-LEVEL judge on the clean val (292 lines). Input: wordjudge_val.csv from the word-judge kernel
(split, ID, text, nll_all, nll_end, ntok) for the base line and its single-edit variants.

Rule: each variant is one edit of the base (found by common prefix/suffix at word level). An edit is ACCEPTED if
judge NLL(variant) < NLL(base) - margin. Accepted edits of one line are composed (conflicting edits at the same
position: keep the largest gain). The composed text is NOT re-scored here (a second GPU pass would do that), so
the composition assumes edits at different positions are independent.
Variants of the rule: margin m (chosen on half A), 'best only' (apply only the single best edit per line).
Metric: exact leaderboard formula, 0.5*(1-W/12)+0.5*(1-C/55); halves A/B and bootstrap on B (never used to choose).
Usage: python scripts/validate_word_judge.py [notebooks/kaggle_output_qwen7b_word_judge/wordjudge_val.csv]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from split import split_train_val   # noqa: E402
from metrics import edit_distance   # noqa: E402


def diff_edit(base, var):
    """(position, n words removed, replacement words) turning base into var (word level)."""
    b, v = base.split(), var.split()
    p = 0
    while p < min(len(b), len(v)) and b[p] == v[p]:
        p += 1
    s = 0
    while s < min(len(b), len(v)) - p and b[-1 - s] == v[-1 - s]:
        s += 1
    return p, len(b) - p - s, v[p:len(v) - s]


def apply(base, edits):
    """edits: list of (pos, nrem, new, gain); overlapping edits are dropped, largest gain first."""
    b = base.split()
    taken, keep = [], []
    for e in sorted(edits, key=lambda e: -e[3]):
        lo, hi = e[0], e[0] + max(e[1], 1)
        if all(hi <= t0 or lo >= t1 for t0, t1 in taken):
            taken.append((lo, hi)); keep.append(e)
    for pos, nrem, new, _ in sorted(keep, key=lambda e: -e[0]):
        b[pos:pos + nrem] = new
    return " ".join(b)


def lb(preds, refs):
    w = np.array([edit_distance(p.split(), r.split()) for p, r in zip(preds, refs)])
    c = np.array([edit_distance(list(p), list(r)) for p, r in zip(preds, refs)])
    return 0.5 * (1 - w.mean() / 12) + 0.5 * (1 - c.mean() / 55), w, c


def main(path):
    _, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    j = pd.read_csv(path).fillna(""); j = j[j.split == "val"]
    src = pd.read_csv(ROOT / "data/judge_inputs/word_variants.csv").fillna("")
    src = src[src.split == "val"]
    base = dict(zip(src[src.sources == "base"].ID, src[src.sources == "base"].text))
    nll = {(r.ID, r.text): r.nll_all for r in j.itertuples()}
    ids = [i for i in base if (i, base[i]) in nll and i in ref]
    print(f"{len(ids)} lignes, {len(j)} textes notes")
    cand = {i: [] for i in ids}
    for r in src[src.sources != "base"].itertuples():
        if r.ID in cand and (r.ID, r.text) in nll:
            p, n, new = diff_edit(base[r.ID], r.text)
            cand[r.ID].append((p, n, new, nll[(r.ID, base[r.ID])] - nll[(r.ID, r.text)]))   # gain = NLL drop

    def build(margin, best_only=False):
        out = {}
        for i in ids:
            acc = [e for e in cand[i] if e[3] > margin]
            if best_only and acc:
                acc = [max(acc, key=lambda e: e[3])]
            out[i] = apply(base[i], acc)
        return out

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(ids))
    A = [ids[k] for k in perm[: len(ids) // 2]]
    B = [ids[k] for k in perm[len(ids) // 2:]]
    R = lambda idx: [ref[i] for i in idx]
    s0 = {n: lb([base[i] for i in idx], R(idx))[0] for n, idx in (("tout", ids), ("A", A), ("B", B))}
    print(f"\nBASE (pipeline actuel) : tout {s0['tout']:.5f} | A {s0['A']:.5f} | B {s0['B']:.5f}")
    rows = []
    for best_only in (False, True):
        for m in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0):
            o = build(m, best_only)
            n_ch = sum(o[i] != base[i] for i in ids)
            rows.append((best_only, m, n_ch, lb([o[i] for i in ids], R(ids))[0],
                         lb([o[i] for i in A], R(A))[0], lb([o[i] for i in B], R(B))[0]))
            print(f"  {'meilleure seule' if best_only else 'toutes'} marge {m:3.1f} : {n_ch:3d} lignes modifiees | "
                  f"tout {rows[-1][3]:.5f} | A {rows[-1][4]:.5f} | B {rows[-1][5]:.5f}")
    best = max(rows, key=lambda r: r[4])           # chosen on A only
    bo, bm = best[0], best[1]
    print(f"\nregle choisie sur A : {'meilleure seule' if bo else 'toutes'}, marge {bm}")
    o = build(bm, bo)
    _, wb, cb = lb([base[i] for i in B], R(B)); _, wn, cn = lb([o[i] for i in B], R(B))
    r2, n = np.random.default_rng(7), len(B)
    d = []
    for _ in range(2000):
        ix = r2.integers(0, n, n)
        d.append((0.5 * (wb[ix].mean() - wn[ix].mean()) / 12) + 0.5 * (cb[ix].mean() - cn[ix].mean()) / 55)
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"gain sur B (jamais vue) : {best[5] - s0['B']:+.5f}   IC95% [{lo:+.5f}, {hi:+.5f}]   P(pas de gain) = {(d <= 0).mean():.3f}")
    print(f"mots/ligne B : base {wb.mean():.3f} -> {wn.mean():.3f} | car/ligne : {cb.mean():.2f} -> {cn.mean():.2f}")
    print(">>> SIGNIFICATIF" if lo > 0 else (">>> PIRE" if hi < 0 else ">>> non significatif"))
    orc = {i: min([base[i]] + [apply(base[i], [e]) for e in cand[i]], key=lambda t: edit_distance(t.split(), ref[i].split()))
           for i in ids}
    print(f"plafond (meilleure variante unique par ligne, oracle) : {lb([orc[i] for i in ids], R(ids))[0]:.5f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "notebooks/kaggle_output_qwen7b_word_judge/wordjudge_val.csv")
