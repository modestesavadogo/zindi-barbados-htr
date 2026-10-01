"""Post-hoc, local, no-GPU sanitizer for degenerate repeated-token/repeated-phrase VLM decodes (found live in greedy decoding -- no repetition
penalty set -- across MULTIPLE models this session: Phi-3.5-vision's phi35vr2 produced "& & & & ..." x96 (STRATEGY.md 2026-10-01, caused F19/F20/F21's
catastrophic scores when the reranker confidently picked it); InternVL3.5 produced BOTH single-token loops ("To Eceince, To Eceince") AND
PHRASE-level loops ("timber trees, timber trees, timber trees...", 751 chars; "come Thomas Ellicott... come Thomas...", 811 chars vs a normal
~65-char line). Two attempts to fix this at generation time (no_repeat_ngram_size, repetition_penalty) both triggered a CUDA device-side assert on
one of these models' fragile custom code, so the fix is applied here instead, uniformly: collapse any consecutive run of a repeating N-GRAM
(N=1..MAX_NGRAM) down to a single occurrence, then flag a line as degenerate if this collapse shrinks it by more than DEGEN_SHRINK -- catches both
single-token AND phrase-level repetition loops in one pass, not blanking to empty (an empty Target risks crashing downstream feature code that
divides by text length), so the reranker's own length/agreement features naturally disfavor the short, honestly-low-confidence collapsed stand-in.
Usage: python scripts/sanitize_degenerate_preds.py <path/to/preds.csv> [--in-place | --out X.csv]
"""
import argparse
import csv
from pathlib import Path

MAX_NGRAM, DEGEN_SHRINK, MIN_TOKENS = 20, 0.5, 6


def collapse_repeats(s):
    """Collapse consecutive runs of any repeating N-gram (N=1..MAX_NGRAM) down to one occurrence, smallest N first, iterated to a fixed point."""
    toks = s.split()
    changed = True
    while changed:
        changed = False
        for n in range(1, MAX_NGRAM + 1):
            out = []
            i = 0
            while i < len(toks):
                gram = toks[i:i + n]
                if len(gram) < n:
                    out.extend(toks[i:]); break
                j = i + n
                while toks[j:j + n] == gram:
                    j += n
                out.extend(gram)
                if j > i + n:
                    changed = True
                i = j
            toks = out
    return " ".join(toks)


def is_degenerate(s):
    toks = s.split()
    if len(toks) < MIN_TOKENS:
        return False
    collapsed_len = len(collapse_repeats(s).split())
    return collapsed_len / len(toks) < (1 - DEGEN_SHRINK)


def sanitize(in_path, out_path):
    rows = list(csv.DictReader(open(in_path, encoding="utf-8")))
    n_bad = 0
    for r in rows:
        if is_degenerate(r["Target"]):
            collapsed = collapse_repeats(r["Target"])
            print(f"  degenerate -> collapsed: {r['ID']}  {r['Target'][:50]!r}... ({len(r['Target'])} chars) -> {collapsed!r}", flush=True)
            r["Target"] = collapsed
            n_bad += 1
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ID", "Target"]); w.writeheader()
        for r in rows:
            w.writerow({"ID": r["ID"], "Target": r["Target"]})
    print(f"{in_path}: {n_bad}/{len(rows)} degenerate lines collapsed -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--in-place", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.path if a.in_place else (a.out or str(Path(a.path).with_name(Path(a.path).stem + "_clean.csv")))
    sanitize(a.path, out)
