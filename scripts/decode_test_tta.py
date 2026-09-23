"""Décode le test set avec TTA + vote positionnel sur le CRNN, et écrit la soumission.

Le gain du TTA a été validé sur le val complet (475 échantillons) : 0.1175 -> 0.1116, soit -5.0%
relatif, avec un bootstrap significatif (IC95% [+0.0009, +0.0090], P(pas de gain)=0.006).

Parallélisé sur plusieurs processus : chaque worker traite un sous-ensemble d'images et fait
lui-même l'inférence CRNN + le décodage LM. torch est limité à 1 thread par worker pour éviter
que les processus se disputent les cœurs.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

ALPHA, BETA, BEAM, TOP_K = 0.8, 0.0, 24, 8
ORDER, BACKOFF = 6, 0.7

_G = {}


def _init_worker(ckpt, vocab_path, n_variants):
    torch.set_num_threads(1)
    from lm import CharNgramLM
    from split import BAD_IDS
    from test_tta_crnn import CRNN, preprocess, TARGET_HEIGHT

    vocab = json.load(open(vocab_path, encoding="utf-8"))
    model = CRNN(num_classes=len(vocab), img_height=TARGET_HEIGHT)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    model.eval()

    train_full = pd.read_csv(ROOT / "data/raw/Train.csv")
    train_full = train_full[~train_full.ID.isin(BAD_IDS)]
    lm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(train_full.Target.astype(str).tolist())

    _G.update(model=model, vocab=vocab, lm=lm, preprocess=preprocess, n_variants=n_variants)


def _process(image_id):
    from decode_lm import beam_search_lm
    from tta import build_tta_variants, consensus_vote

    raw = cv2.imread(f"{ROOT}/data/kaggle_dataset/images/{image_id}.jpg", cv2.IMREAD_GRAYSCALE)
    if raw is None:
        return image_id, ""
    raw = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(raw)

    hyps = []
    for variant in build_tta_variants(raw, n_variants=_G["n_variants"], seed=abs(hash(image_id)) % 10000):
        x = torch.from_numpy(_G["preprocess"](variant)).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            logits = _G["model"](x)[:, 0, :].numpy().astype(np.float32)
        hyps.append(beam_search_lm(logits, _G["vocab"], lm=_G["lm"], alpha=ALPHA, beta=BETA,
                                    beam_width=BEAM, top_k=TOP_K))
    return image_id, consensus_vote(hyps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ckpt", default=str(ROOT / "notebooks/kaggle_output_v13/best_crnn.pt"))
    ap.add_argument("--vocab", default=str(ROOT / "notebooks/kaggle_output_v13/vocab.json"))
    ap.add_argument("--out", default=str(ROOT / "submissions/crnn_tta_v8.csv"))
    args = ap.parse_args()

    test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
    test_df.columns = [c.strip().lstrip("﻿") for c in test_df.columns]
    ids = test_df.ID.tolist()
    print(f"décodage TTA de {len(ids)} lignes test, {args.variants} variantes, "
          f"{args.workers} workers")

    from multiprocessing import Pool
    results, t0 = {}, time.time()
    with Pool(args.workers, initializer=_init_worker,
              initargs=(args.ckpt, args.vocab, args.variants)) as pool:
        for n, (image_id, text) in enumerate(pool.imap_unordered(_process, ids, chunksize=4), 1):
            results[image_id] = text
            if n % 100 == 0:
                rate = (time.time() - t0) / n
                print(f"  {n}/{len(ids)}  ({time.time()-t0:.0f}s, ETA {rate*(len(ids)-n)/60:.0f} min)",
                      flush=True)

    sub = pd.DataFrame({"ID": ids, "Target": [results.get(i, "") for i in ids]})
    sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv")
    sub = sample[["ID"]].merge(sub, on="ID", how="left")
    sub["Target"] = sub["Target"].fillna("")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out, index=False)
    print(f"\nécrit {args.out}  lignes={len(sub)}  vides={int((sub.Target=='').sum())}")
    print(sub.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
