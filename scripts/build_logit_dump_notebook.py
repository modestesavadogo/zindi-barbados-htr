"""Generates notebooks/logit_dump/logit_dump.ipynb: loads the trained CRNN checkpoint and
writes per-frame logits for the val split and the test set to .npz (fp16).

Point of this: decoding experiments (language-model beam search, alpha/beta tuning, ensembling)
then run locally on CPU against these logits, costing zero further GPU quota.
Batch size is 1 so each sample's logits have its true length -- no batch padding to undo later.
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
# Dump CRNN per-frame logits (val + test)

Loads the trained CRNN checkpoint and saves raw per-frame logits so that decoding
experiments can be run offline on CPU. Attach `barbados-htr-data` and `barbados-htr-checkpoint`.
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
import os, re, json, time
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn

SEED = 42
TARGET_HEIGHT = 64
MAX_WIDTH = 2048
VAL_FRAC = 0.12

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
print("num_classes:", len(vocab))

class CRNN(nn.Module):
    def __init__(self, num_classes, img_height=64, rnn_hidden=256):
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
        return self.fc(rnn_out).permute(1, 0, 2)  # (T, B, C)

model = CRNN(num_classes=len(vocab), img_height=TARGET_HEIGHT).to(DEVICE)
model.load_state_dict(torch.load(f"{CKPT_DIR}/best_crnn.pt", map_location=DEVICE))
model.eval()
print("checkpoint loaded")
""")

code("""
def load_and_enhance(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)

def resize_to_height(img, target_height=64, max_width=2048):
    h, w = img.shape[:2]
    scale = target_height / h
    new_w = min(max_width, max(1, round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (new_w, target_height), interpolation=interp)

def prep(image_id):
    img = load_and_enhance(f"{IMAGE_DIR}/{image_id}.jpg")
    img = resize_to_height(img, TARGET_HEIGHT, MAX_WIDTH).astype(np.float32) / 255.0
    return torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()  # (1,1,H,W)
""")

md("## Same group-aware split as training (so val logits line up with the same held-out lines)")

code("""
from sklearn.model_selection import GroupShuffleSplit

def make_group_key(text, prefix_len=20):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())[:prefix_len]

train_full_df = pd.read_csv(f"{DATA_DIR}/Train.csv")
train_full_df["group"] = train_full_df["Target"].apply(make_group_key)
gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=SEED)
train_idx, val_idx = next(gss.split(train_full_df, groups=train_full_df["group"]))
val_df = train_full_df.iloc[val_idx].drop(columns="group").reset_index(drop=True)

test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]
print("val:", len(val_df), " test:", len(test_df))
""")

code("""
def dump_logits(ids, out_path):
    store = {}
    t0 = time.time()
    with torch.no_grad():
        for i, image_id in enumerate(ids):
            x = prep(image_id).to(DEVICE)
            logits = model(x)             # (T, 1, C)
            store[image_id] = logits[:, 0, :].cpu().numpy().astype(np.float16)
            if (i + 1) % 400 == 0:
                print(f"  {i+1}/{len(ids)}  ({time.time()-t0:.0f}s)")
    np.savez_compressed(out_path, **store)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"wrote {out_path}  ({len(store)} samples, {size_mb:.1f} MB, {time.time()-t0:.0f}s)")

dump_logits(val_df.ID.tolist(), f"{OUT_DIR}/val_logits.npz")
dump_logits(test_df.ID.tolist(), f"{OUT_DIR}/test_logits.npz")
json.dump(vocab, open(f"{OUT_DIR}/vocab.json", "w"), ensure_ascii=False)
print("done")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "logit_dump" / "logit_dump.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
