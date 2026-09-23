"""Build a per-character crop bank via CTC forced alignment against the trained CRNN's own
logits on the (unaugmented) training set. Used by stackmix_generate.py to synthesize new,
correctly-labeled training lines from real ink.
"""
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from preprocess import load_and_enhance, resize_to_height          # noqa: E402
from forced_align import ctc_forced_align, spans_to_pixel_boundaries  # noqa: E402

TARGET_HEIGHT = 96
MAX_WIDTH = 3072
MAX_PER_CHAR = 400  # cap bank size so it stays manageable; random-replace once full

vocab = json.load(open(ROOT / "notebooks/train_logit_dump/kaggle_output/vocab.json"
                        if (ROOT / "notebooks/train_logit_dump/kaggle_output/vocab.json").exists()
                        else ROOT / "notebooks/kaggle_output_v9/vocab.json", encoding="utf-8"))
c2i = {c: i for i, c in enumerate(vocab)}

logits_store = np.load(ROOT / "notebooks/train_logit_dump/kaggle_output/train_logits.npz")
train_df = pd.read_csv(ROOT / "data/raw/Train.csv")

bank = defaultdict(list)
rng = np.random.default_rng(0)
n_ok = n_fail = 0
t0 = time.time()

for i, row in enumerate(train_df.itertuples()):
    if row.ID not in logits_store.files:
        continue
    logits = logits_store[row.ID].astype(np.float32)
    logp = logits - logits.max(axis=1, keepdims=True)
    logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))

    label = str(row.Target)
    label_ids = [c2i[c] for c in label]
    spans = ctc_forced_align(logp, label_ids)
    if spans is None:
        n_fail += 1
        continue

    img = resize_to_height(load_and_enhance(str(ROOT / f"data/kaggle_dataset/images/{row.ID}.jpg")),
                            TARGET_HEIGHT, MAX_WIDTH)
    T = logp.shape[0]
    bounds = spans_to_pixel_boundaries(spans, T, img.shape[1])

    for ch, (x0, x1) in zip(label, bounds):
        if x1 <= x0:
            continue
        crop = img[:, x0:x1]
        lst = bank[ch]
        if len(lst) < MAX_PER_CHAR:
            lst.append(crop)
        elif rng.random() < MAX_PER_CHAR / (len(lst) + 1):  # reservoir-style replacement
            lst[rng.integers(0, len(lst))] = crop
    n_ok += 1

    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(train_df)}  ok={n_ok} fail={n_fail}  ({time.time()-t0:.0f}s)")

print(f"\nDone: {n_ok} lines aligned, {n_fail} failed, in {time.time()-t0:.0f}s")
print(f"Character bank covers {len(bank)} / {len(vocab)-1} vocabulary characters (excl. blank)")
counts = sorted(((c, len(v)) for c, v in bank.items()), key=lambda x: x[1])
print("Sparsest characters (fewest crops available):")
for c, n in counts[:15]:
    print(f"   {c!r:>6}  {n:>4} crops")

out_path = ROOT / "data/stackmix_bank.pkl"
with open(out_path, "wb") as f:
    pickle.dump(dict(bank), f)
print(f"\nwrote {out_path}  ({sum(len(v) for v in bank.values())} total crops, "
      f"{out_path.stat().st_size/1e6:.1f} MB)")
