"""Post-hoc, local, no-GPU sanitizer for degenerate repeated-token VLM decodes (found live in Phi-3.5-vision's greedy decode: a line came back as
"& & & & ..." x96, 399 chars vs a normal ~60-char line -- the line reranker confidently picked this garbage in F19/F20/F21, STRATEGY.md 2026-10-01).
Two attempts to fix this at generation time (no_repeat_ngram_size, repetition_penalty) both triggered a CUDA device-side assert on this model's
fragile custom code, so the fix is applied here instead: detect a line whose most-common token accounts for more than DEGEN_FRAC of all tokens
(with at least MIN_TOKENS tokens, to not false-positive on short genuinely-repetitive real text), and replace it with an EMPTY string -- an empty
candidate is naturally disfavored by the reranker's confidence features (never something it would prefer over a real transcription), which is a
safer signal than trying to guess a better replacement.
Fix is a consecutive-duplicate COLLAPSE (not blanking to empty -- an empty Target risks crashing downstream feature code that divides by text length or
otherwise assumes non-empty text): "& & & & & &" becomes "&", turning a 399-char runaway into a short, honestly-low-confidence stand-in that the
reranker's own length/agreement features will naturally disfavor, without the edge-case risk of a literal empty string.
Usage: python scripts/sanitize_degenerate_preds.py <path/to/preds.csv> [--in-place | --out X.csv]
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

MIN_TOKENS, DEGEN_FRAC = 6, 0.4


def is_degenerate(s):
    toks = s.split()
    if len(toks) < MIN_TOKENS:
        return False
    return Counter(toks).most_common(1)[0][1] / len(toks) > DEGEN_FRAC


def collapse_consecutive(s):
    toks = s.split()
    out = [toks[0]] if toks else []
    for t in toks[1:]:
        if t != out[-1]:
            out.append(t)
    return " ".join(out)


def sanitize(in_path, out_path):
    rows = list(csv.DictReader(open(in_path, encoding="utf-8")))
    n_bad = 0
    for r in rows:
        if is_degenerate(r["Target"]):
            collapsed = collapse_consecutive(r["Target"])
            print(f"  degenerate -> collapsed: {r['ID']}  {r['Target'][:50]!r}... ({len(r['Target'])} chars) -> {collapsed!r}", flush=True)
            r["Target"] = collapsed
            n_bad += 1
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ID", "Target"]); w.writeheader()
        for r in rows:
            w.writerow({"ID": r["ID"], "Target": r["Target"]})
    print(f"{in_path}: {n_bad}/{len(rows)} degenerate lines blanked -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--in-place", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.path if a.in_place else (a.out or str(Path(a.path).with_name(Path(a.path).stem + "_clean.csv")))
    sanitize(a.path, out)
