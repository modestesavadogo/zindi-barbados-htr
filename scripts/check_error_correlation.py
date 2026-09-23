"""Check whether CRNN (h=96+StackMix, best submission) and Qwen2.5-VL LoRA actually fail on
different validation samples. Stacking/ensembling only pays off if their errors are diverse;
if they miss the same lines, combining them buys nothing. Runs entirely on CPU/dumped artifacts.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM             # noqa: E402
from split import split_train_val      # noqa: E402
from decode_lm import beam_search_lm   # noqa: E402

ALPHA, BETA, BEAM, TOP_K = 0.8, 0.5, 24, 8
ORDER, BACKOFF = 6, 0.7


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


def per_sample_cer(pred, ref):
    if len(ref) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return edit_distance(list(pred), list(ref)) / len(ref)


def main():
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref_by_id = dict(zip(va.ID, va.Target.astype(str)))

    print(f"fitting char {ORDER}-gram LM on {len(tr)} TRAIN lines")
    lm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(tr.Target.astype(str).tolist())

    crnn_vocab = json.load(open(ROOT / "notebooks/kaggle_output_stackmix/vocab.json", encoding="utf-8"))
    crnn_logits = np.load(ROOT / "notebooks/kaggle_output_stackmix/val_logits.npz")

    qwen_preds_df = pd.read_csv(ROOT / "notebooks/kaggle_output_qwen/qwen_val_preds.csv")
    qwen_pred_by_id = dict(zip(qwen_preds_df.ID, qwen_preds_df.Target.astype(str)))

    common_ids = [i for i in crnn_logits.files if i in ref_by_id and i in qwen_pred_by_id]
    print(f"comparing on {len(common_ids)} val samples common to both models\n")

    rows = []
    for i, _id in enumerate(common_ids):
        ref = ref_by_id[_id]
        crnn_pred = beam_search_lm(crnn_logits[_id].astype(np.float32), crnn_vocab, lm=lm,
                                    alpha=ALPHA, beta=BETA, beam_width=BEAM, top_k=TOP_K)
        qwen_pred = qwen_pred_by_id[_id]
        rows.append({
            "ID": _id,
            "crnn_cer": per_sample_cer(crnn_pred, ref),
            "qwen_cer": per_sample_cer(qwen_pred, ref),
        })
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(common_ids)}")

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "notebooks/error_correlation.csv", index=False)

    corr = df["crnn_cer"].corr(df["qwen_cer"])
    print(f"\nPearson correlation of per-sample CER (CRNN vs Qwen): {corr:.3f}")

    both_good = ((df.crnn_cer < 0.05) & (df.qwen_cer < 0.05)).mean()
    both_bad = ((df.crnn_cer >= 0.15) & (df.qwen_cer >= 0.15)).mean()
    crnn_better = ((df.crnn_cer < df.qwen_cer - 0.02)).mean()
    qwen_better = ((df.qwen_cer < df.crnn_cer - 0.02)).mean()
    similar = 1 - crnn_better - qwen_better

    print(f"both models good (CER<5%):        {both_good*100:.1f}%")
    print(f"both models bad (CER>=15%):        {both_bad*100:.1f}%")
    print(f"CRNN clearly better (>2pt CER):    {crnn_better*100:.1f}%")
    print(f"Qwen clearly better (>2pt CER):    {qwen_better*100:.1f}%")
    print(f"roughly tied:                      {similar*100:.1f}%")

    oracle_cer = df[["crnn_cer", "qwen_cer"]].min(axis=1).mean()
    crnn_mean_cer = df.crnn_cer.mean()
    qwen_mean_cer = df.qwen_cer.mean()
    print(f"\nmean CRNN CER: {crnn_mean_cer:.4f}   mean Qwen CER: {qwen_mean_cer:.4f}")
    print(f"oracle (pick-the-better-one per sample) mean CER: {oracle_cer:.4f}")
    print(f"potential headroom vs CRNN alone: {(1 - oracle_cer/crnn_mean_cer)*100:.1f}% relative CER reduction IF we could always pick correctly")


if __name__ == "__main__":
    main()
