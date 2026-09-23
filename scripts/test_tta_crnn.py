"""Valide le TTA + vote positionnel sur le CRNN, en local CPU (ne consomme aucun quota GPU).
Si le gain se confirme ici, la même mécanique de fusion s'applique telle quelle aux sorties Qwen.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                       # noqa: E402
from split import split_train_val                # noqa: E402
from metrics import weighted_corpus_cer_wer       # noqa: E402
from decode_lm import beam_search_lm              # noqa: E402
from tta import build_tta_variants, consensus_vote  # noqa: E402

TARGET_HEIGHT, MAX_WIDTH = 96, 3072
ALPHA, BETA, BEAM, TOP_K = 0.8, 0.0, 24, 8
ORDER, BACKOFF = 6, 0.7


class CRNN(nn.Module):
    def __init__(self, num_classes, img_height=64, rnn_hidden=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(512, 512, 2, 1, 0), nn.ReLU(True),
        )
        cnn_out_h = img_height // 16 - 1
        self.rnn = nn.LSTM(512 * cnn_out_h, rnn_hidden, num_layers=2, bidirectional=True,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x):
        f = self.cnn(x)
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)
        o, _ = self.rnn(f)
        return self.fc(o).permute(1, 0, 2)


def preprocess(img):
    h, w = img.shape[:2]
    nw = min(MAX_WIDTH, max(1, round(w * TARGET_HEIGHT / h)))
    interp = cv2.INTER_AREA if TARGET_HEIGHT / h < 1 else cv2.INTER_CUBIC
    out = cv2.resize(img, (nw, TARGET_HEIGHT), interpolation=interp)
    return out.astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--variants", type=int, default=8)
    ap.add_argument("--ckpt", default=str(ROOT / "notebooks/kaggle_output_v13/best_crnn.pt"))
    ap.add_argument("--vocab", default=str(ROOT / "notebooks/kaggle_output_v13/vocab.json"))
    args = ap.parse_args()

    vocab = json.load(open(args.vocab, encoding="utf-8"))
    model = CRNN(num_classes=len(vocab), img_height=TARGET_HEIGHT)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=False))
    model.eval()

    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    lm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(tr.Target.astype(str).tolist())

    va = va.head(args.n)
    print(f"TTA sur {len(va)} échantillons val, {args.variants} variantes chacun\n")

    base_preds, tta_preds, refs = [], [], []
    t0 = time.time()
    for n, row in enumerate(va.itertuples(), 1):
        raw = cv2.imread(f"{ROOT}/data/kaggle_dataset/images/{row.ID}.jpg", cv2.IMREAD_GRAYSCALE)
        raw = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(raw)

        hyps = []
        for vi, variant in enumerate(build_tta_variants(raw, n_variants=args.variants, seed=n)):
            x = torch.from_numpy(preprocess(variant)).unsqueeze(0).unsqueeze(0)
            with torch.no_grad():
                logits = model(x)[:, 0, :].numpy().astype(np.float32)
            text = beam_search_lm(logits, vocab, lm=lm, alpha=ALPHA, beta=BETA,
                                   beam_width=BEAM, top_k=TOP_K)
            hyps.append(text)
            if vi == 0:
                base_preds.append(text)  # variante 0 = image originale = baseline

        tta_preds.append(consensus_vote(hyps))
        refs.append(str(row.Target))
        if n % 25 == 0:
            print(f"  {n}/{len(va)}  ({time.time()-t0:.0f}s)")

    import pandas as pd
    pd.DataFrame({"ref": refs, "base": base_preds, "tta": tta_preds}).to_csv(
        ROOT / "notebooks/tta_predictions.csv", index=False)

    b_cer, b_wer = weighted_corpus_cer_wer(base_preds, refs)
    t_cer, t_wer = weighted_corpus_cer_wer(tta_preds, refs)
    b_final, t_final = 0.5 * b_cer + 0.5 * b_wer, 0.5 * t_cer + 0.5 * t_wer

    print(f"\nbaseline (sans TTA)  CER {b_cer:.4f}  WER {b_wer:.4f}  final {b_final:.4f}")
    print(f"TTA + vote positionnel CER {t_cer:.4f}  WER {t_wer:.4f}  final {t_final:.4f}")
    delta = t_final - b_final
    if delta < 0:
        print(f"\n>>> GAIN : {-delta:.4f} absolu, {-delta/b_final*100:.1f}% relatif")
    else:
        print(f"\n>>> PAS DE GAIN : {delta:.4f} plus mauvais")


if __name__ == "__main__":
    main()
