"""Tune LM-augmented CTC beam search (alpha, beta) on the validation split.

Runs entirely on CPU against pre-dumped logits, so experimentation costs no GPU quota.
The LM is fit on the TRAIN split only -- fitting it on all of Train.csv would leak val
text into the LM and make these numbers optimistic.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM              # noqa: E402
from split import split_train_val       # noqa: E402
from metrics import corpus_cer_wer      # noqa: E402
from decode_lm import beam_search_lm, greedy_decode  # noqa: E402


def final_score(cer, wer):
    return 0.7 * cer + 0.3 * wer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", default=str(ROOT / "notebooks/logit_dump/kaggle_output/val_logits.npz"))
    ap.add_argument("--vocab", default=str(ROOT / "notebooks/logit_dump/kaggle_output/vocab.json"))
    ap.add_argument("--n", type=int, default=150, help="subsample size for the grid search")
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--order", type=int, default=6)
    ap.add_argument("--backoff", type=float, default=0.7)
    args = ap.parse_args()

    vocab = json.load(open(args.vocab, encoding="utf-8"))
    data = np.load(args.logits)

    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref_by_id = dict(zip(va.ID, va.Target.astype(str)))

    print(f"fitting char {args.order}-gram LM on {len(tr)} TRAIN lines (val text excluded)")
    lm = CharNgramLM(order=args.order, backoff=args.backoff).fit(tr.Target.astype(str).tolist())

    ids = [i for i in data.files if i in ref_by_id]
    rng = np.random.default_rng(0)
    sub_ids = list(rng.choice(ids, size=min(args.n, len(ids)), replace=False))
    logits = {i: data[i].astype(np.float32) for i in sub_ids}
    refs = [ref_by_id[i] for i in sub_ids]
    print(f"tuning on {len(sub_ids)} val samples (of {len(ids)})\n")

    g_preds = [greedy_decode(logits[i], vocab) for i in sub_ids]
    g_cer, g_wer = corpus_cer_wer(g_preds, refs)
    print(f"greedy            CER {g_cer:.4f}  WER {g_wer:.4f}  final {final_score(g_cer,g_wer):.4f}")

    t0 = time.time()
    nolm = [beam_search_lm(logits[i], vocab, lm=None, beam_width=args.beam, top_k=args.top_k) for i in sub_ids]
    n_cer, n_wer = corpus_cer_wer(nolm, refs)
    print(f"beam (no LM)      CER {n_cer:.4f}  WER {n_wer:.4f}  final {final_score(n_cer,n_wer):.4f}"
          f"   [{time.time()-t0:.0f}s]\n")

    results = []
    for alpha in [0.3, 0.5, 0.8, 1.2]:
        for beta in [0.0, 0.5, 1.5]:
            t0 = time.time()
            preds = [beam_search_lm(logits[i], vocab, lm=lm, alpha=alpha, beta=beta,
                                     beam_width=args.beam, top_k=args.top_k) for i in sub_ids]
            cer, wer = corpus_cer_wer(preds, refs)
            fs = final_score(cer, wer)
            results.append((fs, alpha, beta, cer, wer))
            print(f"beam +LM a={alpha:<4} b={beta:<4} CER {cer:.4f}  WER {wer:.4f}  final {fs:.4f}"
                  f"   [{time.time()-t0:.0f}s]")

    results.sort()
    best = results[0]
    print(f"\nBEST: alpha={best[1]} beta={best[2]}  CER {best[3]:.4f}  WER {best[4]:.4f}  final {best[0]:.4f}")
    print(f"vs greedy final {final_score(g_cer,g_wer):.4f}  -> "
          f"{100*(1-best[0]/final_score(g_cer,g_wer)):.1f}% relative improvement")
    json.dump({"alpha": best[1], "beta": best[2], "order": args.order, "backoff": args.backoff,
                "val_cer": best[3], "val_wer": best[4], "val_final": best[0]},
               open(ROOT / "notebooks/logit_dump/best_decode_params.json", "w"), indent=2)


if __name__ == "__main__":
    main()
