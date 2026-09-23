"""Test whether an LM-plausibility heuristic (pick whichever model's text the char n-gram LM
scores higher, length-normalized) actually beats CRNN alone on the val samples both models
share. Cheap to check honestly before building anything for the test set: CRNN's own decode
already uses this exact LM, so it's plausibly biased toward CRNN winning regardless of which
prediction is actually more correct -- this measures whether that bias makes the heuristic
useless, not just assumes it.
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

    lm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(tr.Target.astype(str).tolist())

    crnn_vocab = json.load(open(ROOT / "notebooks/kaggle_output_stackmix/vocab.json", encoding="utf-8"))
    crnn_logits = np.load(ROOT / "notebooks/kaggle_output_stackmix/val_logits.npz")

    qwen_preds_df = pd.read_csv(ROOT / "notebooks/kaggle_output_qwen/qwen_val_preds.csv")
    qwen_pred_by_id = dict(zip(qwen_preds_df.ID, qwen_preds_df.Target.astype(str)))

    common_ids = [i for i in crnn_logits.files if i in ref_by_id and i in qwen_pred_by_id]
    print(f"testing on {len(common_ids)} common val samples\n")

    rows = []
    for i, _id in enumerate(common_ids):
        ref = ref_by_id[_id]
        crnn_pred = beam_search_lm(crnn_logits[_id].astype(np.float32), crnn_vocab, lm=lm,
                                    alpha=ALPHA, beta=BETA, beam_width=BEAM, top_k=TOP_K)
        qwen_pred = qwen_pred_by_id[_id]

        crnn_lm_score = lm.score_text(crnn_pred) / max(len(crnn_pred), 1)
        qwen_lm_score = lm.score_text(qwen_pred) / max(len(qwen_pred), 1)
        picked = crnn_pred if crnn_lm_score >= qwen_lm_score else qwen_pred
        picked_is_crnn = crnn_lm_score >= qwen_lm_score

        rows.append({
            "ID": _id,
            "crnn_cer": per_sample_cer(crnn_pred, ref),
            "qwen_cer": per_sample_cer(qwen_pred, ref),
            "heuristic_cer": per_sample_cer(picked, ref),
            "picked_crnn": picked_is_crnn,
        })
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(common_ids)}")

    df = pd.DataFrame(rows)
    print(f"\nhow often the heuristic picks CRNN: {df.picked_crnn.mean()*100:.1f}%")
    print(f"mean CRNN-alone CER:      {df.crnn_cer.mean():.4f}")
    print(f"mean Qwen-alone CER:      {df.qwen_cer.mean():.4f}")
    print(f"mean heuristic CER:       {df.heuristic_cer.mean():.4f}")
    oracle = df[["crnn_cer", "qwen_cer"]].min(axis=1).mean()
    print(f"oracle (perfect pick):    {oracle:.4f}")

    delta = df.heuristic_cer.mean() - df.crnn_cer.mean()
    if delta < 0:
        print(f"\n-> heuristic BEATS CRNN alone by {-delta:.4f} absolute CER ({-delta/df.crnn_cer.mean()*100:.1f}% relative)")
    else:
        print(f"\n-> heuristic is WORSE than CRNN alone by {delta:.4f} absolute CER -- do not use it as-is")


if __name__ == "__main__":
    main()
