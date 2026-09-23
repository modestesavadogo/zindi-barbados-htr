"""Generates notebooks/train_logit_dump/train_logit_dump.ipynb: dumps per-frame logits for
ALL of Train.csv (unaugmented) using the best CRNN checkpoint (h=96). Used for CTC forced
alignment / StackMix character segmentation, done locally afterward on CPU (alignment itself
is cheap; only the forward pass needs the GPU).
"""
import json
from pathlib import Path

CELLS = []


def code(src: str):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                   "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


def md(src: str):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


md("""
# Dump per-frame logits for the FULL training set (for StackMix character segmentation)

Attach `barbados-htr-data` and `barbados-htr-checkpoint`.
""")

code("""
import subprocess, sys
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "torch==2.4.1", "--index-url", "https://download.pytorch.org/whl/cu118"],
    check=True,
)
""")

code("""
import os, json, time
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn

TARGET_HEIGHT = 96
MAX_WIDTH = 3072

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

DATA_DIR = find_dir_with("Train.csv")
CKPT_DIR = find_dir_with("best_crnn.pt")
IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DATA_DIR:", DATA_DIR, "| CKPT_DIR:", CKPT_DIR, "| device:", DEVICE)
""")

code("""
vocab = json.load(open(f"{CKPT_DIR}/vocab.json", encoding="utf-8"))

class CRNN(nn.Module):
    def __init__(self, num_classes, img_height=96, rnn_hidden=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(512, 512, 2, 1, 0), nn.ReLU(inplace=True),
        )
        cnn_out_h = img_height // 16 - 1
        self.rnn = nn.LSTM(512 * cnn_out_h, rnn_hidden, num_layers=2, bidirectional=True,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x):
        feat = self.cnn(x)
        b, c, h, w = feat.shape
        feat = feat.permute(0, 3, 1, 2).reshape(b, w, c * h)
        rnn_out, _ = self.rnn(feat)
        return self.fc(rnn_out).permute(1, 0, 2)

model = CRNN(num_classes=len(vocab), img_height=TARGET_HEIGHT).to(DEVICE)
model.load_state_dict(torch.load(f"{CKPT_DIR}/best_crnn.pt", map_location=DEVICE))
model.eval()
print("checkpoint loaded,", len(vocab), "classes")
""")

code("""
def load_and_enhance(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)

def resize_to_height(img, target_height=96, max_width=3072):
    h, w = img.shape[:2]
    scale = target_height / h
    new_w = min(max_width, max(1, round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (new_w, target_height), interpolation=interp)

train_df = pd.read_csv(f"{DATA_DIR}/Train.csv")
print("train:", len(train_df))

store = {}
t0 = time.time()
with torch.no_grad():
    for i, row in enumerate(train_df.itertuples()):
        img = load_and_enhance(f"{IMAGE_DIR}/{row.ID}.jpg")
        img = resize_to_height(img, TARGET_HEIGHT, MAX_WIDTH).astype(np.float32) / 255.0
        x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
        logits = model(x)
        store[row.ID] = logits[:, 0, :].cpu().numpy().astype(np.float16)
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(train_df)} ({time.time()-t0:.0f}s)")

out_path = f"{OUT_DIR}/train_logits.npz"
np.savez_compressed(out_path, **store)
print(f"wrote {out_path} ({len(store)} samples, {os.path.getsize(out_path)/1e6:.1f} MB, {time.time()-t0:.0f}s)")
""")

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "train_logit_dump" / "train_logit_dump.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
