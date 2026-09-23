"""Prepare the WORD-LEVEL judge inputs (nothing is launched here).

For each line, the base text is the current pipeline output (val: rebuilt on the 292 clean lines with the
CRNN-referee rule; test: submissions/vote4_qwen_arbitrated_11way_v30.csv). Each VLM candidate is aligned to the
base at word level (Needleman-Wunsch); every disagreement (substitution, deletion, insertion) becomes ONE
single-edit variant of the base. The variants (plus the base) are written in the cand_texts.csv format so the
existing judge notebook can score them unchanged (nll_all = -log P(text | image)).

Selection afterwards (validated on val half A / half B like the line-level judge): coordinate ascent, i.e. apply an
edit if it lowers the judge NLL, re-score, repeat over disagreeing positions.
Output: data/judge_inputs/word_variants.csv  (split, ID, text, sources) + size report.
"""
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from split import split_train_val                            # noqa: E402
from metrics import edit_distance                            # noqa: E402
from tta import consensus_vote, _nw_align, GAP               # noqa: E402

CRNNS = ["stackmix", "h128", "v13"]
VAL = {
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


def variants(base, alts):
    """Single-edit variants of `base` (word lists) suggested by the alternative texts `alts`."""
    bw = base.split()
    out = {}
    for src, alt in alts.items():
        a, b = _nw_align(bw, alt.split())
        pos = 0                                  # index in bw of the next base word
        for x, y in zip(a, b):
            if x == y:
                pos += 1
                continue
            if x == GAP:                         # alt inserts a word before bw[pos]
                new = bw[:pos] + [y] + bw[pos:]
            elif y == GAP:                       # alt deletes bw[pos]
                new = bw[:pos] + bw[pos + 1:]; pos += 1
            else:                                # substitution
                new = bw[:pos] + [y] + bw[pos + 1:]; pos += 1
            t = " ".join(new)
            out.setdefault(t, set()).add(src)
    out.pop(base, None)
    return out


def main():
    _, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    cand = {k: load(p) for k, p in VAL.items()}
    crnn = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
    ids = [i for i in va.ID if all(i in c for c in cand.values()) and all(i in crnn[n] for n in CRNNS)]
    rows = []
    for i in ids:
        cons = consensus_vote([crnn[n][i] for n in CRNNS], weights=[1, 1, 1])
        best = min(cand, key=lambda k: edit_distance(list(cand[k][i]), list(cons)))
        base = consensus_vote([crnn[n][i] for n in CRNNS] + [cand[best][i]], weights=[1, 1, 1, 2.5])
        rows.append(("val", i, base, "base"))
        for t, s in variants(base, {k: cand[k][i] for k in cand}).items():
            rows.append(("val", i, t, "+".join(sorted(s))))
    nval = len(rows)

    # test: base = v30 submission; alternatives = the test predictions of the pool candidates that exist
    v30 = pd.read_csv(ROOT / "submissions/vote4_qwen_arbitrated_11way_v30.csv"); v30.columns = [c.strip() for c in v30.columns]
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_qwen7b_judge_notebook import TEST                      # noqa: E402
    pool = ["record", "stackmix_v1", "soup", "stackmix_v2", "round2", "smooth", "production", "qwen7b",
            "pseudolabel", "qwen_old", "grpo"]                        # pool of v30
    tests = {k: load(TEST[k]) for k in pool}
    for i, base in zip(v30.ID, v30.Target.fillna("").astype(str)):
        rows.append(("test", i, base, "base"))
        for t, s in variants(base, {k: c[i] for k, c in tests.items() if i in c}).items():
            rows.append(("test", i, t, "+".join(sorted(s))))

    df = pd.DataFrame(rows, columns=["split", "ID", "text", "sources"])
    out = ROOT / "data/judge_inputs/word_variants.csv"
    df.to_csv(out, index=False)
    nb = (df.sources == "base").groupby(df.split).sum()
    print(f"val : {len(ids)} lignes, {(df.split == 'val').sum()} textes (dont {nb.get('val', 0)} bases)")
    print(f"test: {(df.split == 'test').sum()} textes (dont {nb.get('test', 0)} bases)")
    print(f"variantes par ligne : val {(df.split == 'val').sum() / max(len(ids), 1) - 1:.1f}  "
          f"test {(df.split == 'test').sum() / max(nb.get('test', 1), 1) - 1:.1f}  -> {out}")


if __name__ == "__main__":
    main()
