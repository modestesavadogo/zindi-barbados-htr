"""LM beam-search decode of frame log-probabilities saved by a PP-OCRv6 run (our 82-class layout) -> text CSVs usable as a reranker candidate.
Same decoding as the production CRNNs: CTC prefix beam search + char 6-gram LM (beam 24, top-k 8, order 6, backoff 0.7, alpha 0.8, beta 0.0).
Val lines use an LM trained on the TRAIN split only (no leakage of val text); test lines use an LM trained on all train lines (bad IDs removed),
exactly like scripts/decode_test_vote_qwen_arbitrated_nway.py.
Usage: python scripts/decode_ppocr_lm.py <dir with vocab.json, val_logits.npz, test_logits.npz> [alpha] [beta]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from split import split_train_val, BAD_IDS   # noqa: E402
from lm import CharNgramLM                     # noqa: E402
from decode_lm import beam_search_lm           # noqa: E402

d = Path(sys.argv[1]); alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8; beta = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
vocab = json.load(open(d / "vocab.json", encoding="utf-8"))
tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
full = pd.read_csv(ROOT / "data/raw/Train.csv"); full = full[~full.ID.isin(BAD_IDS)]
for split, texts in (("val", tr.Target.astype(str).tolist()), ("test", full.Target.astype(str).tolist())):
    lm = CharNgramLM(order=6, backoff=0.7).fit(texts)
    data = np.load(d / f"{split}_logits.npz"); ids = list(data.files); out = {}; t0 = time.time()
    for n, i in enumerate(ids, 1):
        out[i] = beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha, beta=beta, beam_width=24, top_k=8)
        if n % 200 == 0:
            print(f"{split}: {n}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame({"ID": ids, "Target": [out[i] for i in ids]}).to_csv(d / f"{split}_lm_preds.csv", index=False)
    print(f"wrote {d / (split + '_lm_preds.csv')} ({len(ids)} lines)", flush=True)
print("DONE", flush=True)
