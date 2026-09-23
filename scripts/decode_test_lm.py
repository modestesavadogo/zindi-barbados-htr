"""Decode the test set with LM-augmented CTC beam search and write a submission.

Hyperparameters (alpha/beta/order/backoff) were tuned on the held-out val split with an
LM fit on the train split only. Here the LM is refit on ALL of Train.csv: more data makes a
better LM, and val text is not test text so there is no leakage into the reported score.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM              # noqa: E402
from decode_lm import beam_search_lm    # noqa: E402

import argparse

ALPHA, BETA, BEAM, TOP_K = 0.8, 0.0, 24, 8  # re-tuned on the bad-ID-fixed model's own logits
ORDER, BACKOFF = 6, 0.7

from split import BAD_IDS  # noqa: E402  -- same 2 confirmed bad labels excluded from training

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="notebooks/logit_dump/kaggle_output",
                help="directory holding test_logits.npz and vocab.json")
ap.add_argument("--out", default="submissions/crnn_lm_v3.csv")
args = ap.parse_args()

OUT = ROOT / args.dir

vocab = json.load(open(OUT / "vocab.json", encoding="utf-8"))
data = np.load(OUT / "test_logits.npz")

train_full = pd.read_csv(ROOT / "data/raw/Train.csv")
train_full = train_full[~train_full.ID.isin(BAD_IDS)].reset_index(drop=True)
print(f"fitting char {ORDER}-gram LM on all {len(train_full)} training lines (bad labels excluded)")
lm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(train_full.Target.astype(str).tolist())

ids = list(data.files)
print(f"decoding {len(ids)} test lines (alpha={ALPHA}, beta={BETA}, beam={BEAM})")
preds, t0 = [], time.time()
for n, image_id in enumerate(ids, 1):
    preds.append(beam_search_lm(data[image_id].astype(np.float32), vocab, lm=lm,
                                 alpha=ALPHA, beta=BETA, beam_width=BEAM, top_k=TOP_K))
    if n % 200 == 0:
        print(f"  {n}/{len(ids)}  ({time.time()-t0:.0f}s)")

sub = pd.DataFrame({"ID": ids, "Target": preds})
sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv")
sub = sample[["ID"]].merge(sub, on="ID", how="left")
sub["Target"] = sub["Target"].fillna("")

out_path = ROOT / args.out
sub.to_csv(out_path, index=False)
print(f"\nwrote {out_path}  rows={len(sub)}  empty={int((sub.Target=='').sum())}")
print(sub.head(8).to_string(index=False))
