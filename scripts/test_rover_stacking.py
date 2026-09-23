"""ROVER-style word-level stacking of CRNN and Qwen predictions: align both hypotheses'
words via edit-distance alignment, then at each position where they disagree, keep whichever
candidate has the higher fixed weight. Tested across a weight grid on the val samples both
models share, using the real competition metric (0.5*CER + 0.5*WER, micro-averaged), before
this ever touches a real submission.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM              # noqa: E402
from split import split_train_val       # noqa: E402
from metrics import weighted_corpus_cer_wer  # noqa: E402
from decode_lm import beam_search_lm    # noqa: E402

ALPHA, BETA, BEAM, TOP_K = 0.8, 0.5, 24, 8
ORDER, BACKOFF = 6, 0.7


def word_align(a_words, b_words):
    """Needleman-Wunsch style word alignment. Returns list of (a_word_or_None, b_word_or_None)."""
    n, m = len(a_words), len(b_words)
    # dp[i][j] = min edit ops to align a_words[:i] with b_words[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost_sub = dp[i - 1][j - 1] + (0 if a_words[i - 1] == b_words[j - 1] else 1)
            cost_del = dp[i - 1][j] + 1  # a_words[i-1] aligned to gap
            cost_ins = dp[i][j - 1] + 1  # b_words[j-1] aligned to gap
            dp[i][j] = min(cost_sub, cost_del, cost_ins)

    # backtrace
    i, j = n, m
    alignment = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if a_words[i - 1] == b_words[j - 1] else 1):
            alignment.append((a_words[i - 1], b_words[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            alignment.append((a_words[i - 1], None))
            i -= 1
        else:
            alignment.append((None, b_words[j - 1]))
            j -= 1
    alignment.reverse()
    return alignment


def rover_combine(crnn_text, qwen_text, w_crnn, w_qwen):
    a_words, b_words = crnn_text.split(), qwen_text.split()
    alignment = word_align(a_words, b_words)
    out = []
    for a_word, b_word in alignment:
        if a_word == b_word:
            if a_word is not None:
                out.append(a_word)
            continue
        # disagreement: pick whichever side has the higher weight
        if w_crnn >= w_qwen:
            if a_word is not None:
                out.append(a_word)
        else:
            if b_word is not None:
                out.append(b_word)
    return " ".join(out)


def edit_distance(a, b):
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j - 1], dp[j])
            prev = cur
    return dp[m]


def main():
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref_by_id = dict(zip(va.ID, va.Target.astype(str)))

    lm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(tr.Target.astype(str).tolist())

    crnn_vocab = json.load(open(ROOT / "notebooks/kaggle_output_stackmix/vocab.json", encoding="utf-8"))
    crnn_logits = np.load(ROOT / "notebooks/kaggle_output_stackmix/val_logits.npz")

    qwen_preds_df = pd.read_csv(ROOT / "notebooks/kaggle_output_qwen/qwen_val_preds.csv")
    qwen_pred_by_id = dict(zip(qwen_preds_df.ID, qwen_preds_df.Target.astype(str)))

    common_ids = [i for i in crnn_logits.files if i in ref_by_id and i in qwen_pred_by_id]
    print(f"testing on {len(common_ids)} common val samples")

    # Decode CRNN once, reuse across the weight grid.
    crnn_preds, refs, qwen_preds = {}, {}, {}
    for i, _id in enumerate(common_ids):
        crnn_preds[_id] = beam_search_lm(crnn_logits[_id].astype(np.float32), crnn_vocab, lm=lm,
                                          alpha=ALPHA, beta=BETA, beam_width=BEAM, top_k=TOP_K)
        refs[_id] = ref_by_id[_id]
        qwen_preds[_id] = qwen_pred_by_id[_id]
        if (i + 1) % 100 == 0:
            print(f"  decoded {i+1}/{len(common_ids)}")

    crnn_cer, crnn_wer = weighted_corpus_cer_wer([crnn_preds[i] for i in common_ids], [refs[i] for i in common_ids])
    print(f"\nCRNN alone:  CER {crnn_cer:.4f}  WER {crnn_wer:.4f}  final {0.5*crnn_cer+0.5*crnn_wer:.4f}")
    qwen_cer, qwen_wer = weighted_corpus_cer_wer([qwen_preds[i] for i in common_ids], [refs[i] for i in common_ids])
    print(f"Qwen alone:  CER {qwen_cer:.4f}  WER {qwen_wer:.4f}  final {0.5*qwen_cer+0.5*qwen_wer:.4f}\n")

    best = None
    for w_crnn in [0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0]:
        w_qwen = 1.0 - w_crnn
        combined = {i: rover_combine(crnn_preds[i], qwen_preds[i], w_crnn, w_qwen) for i in common_ids}
        c, w = weighted_corpus_cer_wer([combined[i] for i in common_ids], [refs[i] for i in common_ids])
        fs = 0.5 * c + 0.5 * w
        print(f"w_crnn={w_crnn:.2f} w_qwen={w_qwen:.2f}  CER {c:.4f}  WER {w:.4f}  final {fs:.4f}")
        if best is None or fs < best[0]:
            best = (fs, w_crnn, w_qwen, c, w)

    print(f"\nBEST ROVER: w_crnn={best[1]} w_qwen={best[2]}  CER {best[3]:.4f}  WER {best[4]:.4f}  final {best[0]:.4f}")
    print(f"vs CRNN alone final {0.5*crnn_cer+0.5*crnn_wer:.4f}")


if __name__ == "__main__":
    main()
