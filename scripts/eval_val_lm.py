"""Evaluate a dumped val_logits.npz with LM-augmented CTC beam search, using the CORRECT
competition metric (0.5*CER + 0.5*WER, both micro-averaged -- src.metrics.weighted_corpus_cer_wer),
not the deprecated 0.7/0.3 macro-average in tune_lm_decode.py. Runs entirely on CPU, zero GPU cost.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                       # noqa: E402
from split import split_train_val                # noqa: E402
from metrics import weighted_corpus_cer_wer       # noqa: E402
from decode_lm import beam_search_lm, greedy_decode  # noqa: E402


def final_score(cer, wer):
    return 0.5 * cer + 0.5 * wer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--beam", type=int, default=24)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--order", type=int, default=6)
    ap.add_argument("--backoff", type=float, default=0.7)
    ap.add_argument("--grid", action="store_true", help="also grid-search alpha/beta on this model's own logits")
    args = ap.parse_args()

    vocab = json.load(open(args.vocab, encoding="utf-8"))
    data = np.load(args.logits)

    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref_by_id = dict(zip(va.ID, va.Target.astype(str)))

    print(f"fitting char {args.order}-gram LM on {len(tr)} TRAIN lines (val text excluded)")
    lm = CharNgramLM(order=args.order, backoff=args.backoff).fit(tr.Target.astype(str).tolist())

    ids = [i for i in data.files if i in ref_by_id]
    logits = {i: data[i].astype(np.float32) for i in ids}
    refs = [ref_by_id[i] for i in ids]
    print(f"evaluating on {len(ids)} val samples (full val split)\n")

    t0 = time.time()
    g_preds = [greedy_decode(logits[i], vocab) for i in ids]
    g_cer, g_wer = weighted_corpus_cer_wer(g_preds, refs)
    print(f"greedy            CER {g_cer:.4f}  WER {g_wer:.4f}  final {final_score(g_cer,g_wer):.4f}  [{time.time()-t0:.0f}s]")

    if args.grid:
        results = []
        for alpha in [0.3, 0.5, 0.8, 1.2]:
            for beta in [0.0, 0.5, 1.5]:
                t0 = time.time()
                preds = [beam_search_lm(logits[i], vocab, lm=lm, alpha=alpha, beta=beta,
                                         beam_width=args.beam, top_k=args.top_k) for i in ids]
                cer, wer = weighted_corpus_cer_wer(preds, refs)
                fs = final_score(cer, wer)
                results.append((fs, alpha, beta, cer, wer))
                print(f"beam +LM a={alpha:<4} b={beta:<4} CER {cer:.4f}  WER {wer:.4f}  final {fs:.4f}   [{time.time()-t0:.0f}s]")
        results.sort()
        best = results[0]
        print(f"\nBEST: alpha={best[1]} beta={best[2]}  CER {best[3]:.4f}  WER {best[4]:.4f}  final {best[0]:.4f}")
    else:
        t0 = time.time()
        preds = [beam_search_lm(logits[i], vocab, lm=lm, alpha=args.alpha, beta=args.beta,
                                 beam_width=args.beam, top_k=args.top_k) for i in ids]
        cer, wer = weighted_corpus_cer_wer(preds, refs)
        fs = final_score(cer, wer)
        print(f"beam +LM a={args.alpha} b={args.beta}  CER {cer:.4f}  WER {wer:.4f}  final {fs:.4f}   [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
