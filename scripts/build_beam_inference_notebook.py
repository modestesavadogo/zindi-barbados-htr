"""Generates notebooks/beam_inference.ipynb: loads the already-trained CRNN checkpoint,
compares greedy vs CTC prefix beam search decoding on the validation split, and writes
a new submission.csv using whichever decoder scores better.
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
# Beam search decode — inference only (no retraining)

Loads the trained CRNN checkpoint (`barbados-htr-checkpoint` dataset) and the data
(`barbados-htr-data` dataset), compares greedy vs CTC prefix beam search on the
validation split, then writes a new submission.csv with the better decoder.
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
import os, re, json, math, random, time, heapq
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

DATA_DIR = find_dir_with("Train.csv")
CKPT_DIR = find_dir_with("best_crnn.pt")
IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"
print("DATA_DIR:", DATA_DIR)
print("CKPT_DIR:", CKPT_DIR)

TARGET_HEIGHT = 64
MAX_WIDTH = 2048
BATCH_SIZE = 16
VAL_FRAC = 0.12

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)
""")

code("""
BLANK = "<blank>"

class CharTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.char_to_idx = {c: i for i, c in enumerate(vocab)}
        self.blank_idx = 0

    def encode(self, text):
        return [self.char_to_idx[c] for c in text]

    def decode_greedy(self, indices):
        out, prev = [], None
        for idx in indices:
            if idx != prev and idx != self.blank_idx:
                out.append(self.vocab[idx])
            prev = idx
        return "".join(out)

    @property
    def num_classes(self):
        return len(self.vocab)

vocab = json.load(open(f"{CKPT_DIR}/vocab.json", encoding="utf-8"))
tok = CharTokenizer(vocab)
print("num_classes:", tok.num_classes)
""")

md("## Same group-aware split used for training (must match, for a fair val comparison)")

code("""
from sklearn.model_selection import GroupShuffleSplit

def normalize(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())

def make_group_key(text, prefix_len=20):
    return normalize(text)[:prefix_len]

train_full_df = pd.read_csv(f"{DATA_DIR}/Train.csv")
train_full_df["group"] = train_full_df["Target"].apply(make_group_key)
gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=SEED)
train_idx, val_idx = next(gss.split(train_full_df, groups=train_full_df["group"]))
val_df = train_full_df.iloc[val_idx].drop(columns="group").reset_index(drop=True)
print("val:", len(val_df))
""")

md("## Preprocessing (identical to training)")

code("""
def load_and_enhance(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)

def resize_to_height(img, target_height=64, max_width=2048):
    h, w = img.shape[:2]
    scale = target_height / h
    new_w = min(max_width, max(1, round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (new_w, target_height), interpolation=interp)

def pad_to_width(img, target_width, pad_value=255):
    h, w = img.shape[:2]
    if w >= target_width:
        return img[:, :target_width]
    pad = np.full((h, target_width - w), pad_value, dtype=img.dtype)
    return np.concatenate([img, pad], axis=1)

class LineDataset(Dataset):
    def __init__(self, df, image_dir, tokenizer, target_height, max_width):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.target_height = target_height
        self.max_width = max_width

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = load_and_enhance(f"{self.image_dir}/{row.ID}.jpg")
        img = resize_to_height(img, self.target_height, self.max_width)
        img = img.astype(np.float32) / 255.0
        label = self.tokenizer.encode(str(row.Target)) if self.tokenizer is not None and "Target" in row else None
        return img, label, row.ID

def collate_fn(batch):
    imgs, labels, ids = zip(*batch)
    max_w = max(im.shape[1] for im in imgs)
    padded = np.stack([pad_to_width(im, max_w, pad_value=1.0) for im in imgs])
    img_tensor = torch.from_numpy(padded).unsqueeze(1).float()
    if labels[0] is None:
        return img_tensor, None, None, list(ids)
    label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
    flat_labels = torch.tensor([c for l in labels for c in l], dtype=torch.long)
    return img_tensor, flat_labels, label_lengths, list(ids)

class BucketBatchSampler(Sampler):
    def __init__(self, widths, batch_size, shuffle=False):
        self.order = np.argsort(widths)
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        batches = [self.order[i:i + self.batch_size].tolist() for i in range(0, len(self.order), self.batch_size)]
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.order) / self.batch_size)

def estimate_widths(df, image_dir, target_height):
    widths = []
    for _id in df.ID:
        with Image.open(f"{image_dir}/{_id}.jpg") as im:
            w, h = im.size
        widths.append(round(target_height * w / h))
    return np.array(widths)
""")

md("## Model (identical architecture)")

code("""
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
        self.rnn = nn.LSTM(512 * cnn_out_h, rnn_hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x):
        feat = self.cnn(x)
        b, c, h, w = feat.shape
        feat = feat.permute(0, 3, 1, 2).reshape(b, w, c * h)
        rnn_out, _ = self.rnn(feat)
        logits = self.fc(rnn_out)
        return logits.permute(1, 0, 2)  # (T, B, C)

model = CRNN(num_classes=tok.num_classes, img_height=TARGET_HEIGHT).to(DEVICE)
model.load_state_dict(torch.load(f"{CKPT_DIR}/best_crnn.pt", map_location=DEVICE))
model.eval()
print(sum(p.numel() for p in model.parameters()) / 1e6, "M params, loaded OK")
""")

md("## CTC prefix beam search (no LM), with per-timestep top-K pruning for speed")

code("""
def ctc_beam_search_decode(probs, blank_idx=0, beam_width=10, top_k=10):
    # probs: (T, num_classes) numpy array of softmax probabilities.
    T, V = probs.shape
    beams = {(): (1.0, 0.0)}  # prefix -> (p_blank_ending, p_nonblank_ending)
    for t in range(T):
        probs_t = probs[t]
        top_idx = np.argpartition(probs_t, -top_k)[-top_k:]
        new_beams = {}
        for prefix, (p_b, p_nb) in beams.items():
            p_total = p_b + p_nb
            for c in top_idx:
                pc = probs_t[c]
                if pc < 1e-6:
                    continue
                if c == blank_idx:
                    ob, onb = new_beams.get(prefix, (0.0, 0.0))
                    new_beams[prefix] = (ob + p_total * pc, onb)
                else:
                    last_char = prefix[-1] if prefix else None
                    if c == last_char:
                        ob, onb = new_beams.get(prefix, (0.0, 0.0))
                        new_beams[prefix] = (ob, onb + p_nb * pc)
                        new_prefix = prefix + (c,)
                        ob2, onb2 = new_beams.get(new_prefix, (0.0, 0.0))
                        new_beams[new_prefix] = (ob2, onb2 + p_b * pc)
                    else:
                        new_prefix = prefix + (c,)
                        ob2, onb2 = new_beams.get(new_prefix, (0.0, 0.0))
                        new_beams[new_prefix] = (ob2, onb2 + p_total * pc)
        beams = dict(heapq.nlargest(beam_width, new_beams.items(), key=lambda kv: kv[1][0] + kv[1][1]))
    best_prefix = max(beams.items(), key=lambda kv: kv[1][0] + kv[1][1])[0]
    return best_prefix

def decode_beam(logits_np, tok, beam_width=10, top_k=10):
    # logits_np: (T, num_classes) raw logits for one sample (no padding).
    probs = np.exp(logits_np - logits_np.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    idx_seq = ctc_beam_search_decode(probs, blank_idx=tok.blank_idx, beam_width=beam_width, top_k=top_k)
    return "".join(tok.vocab[i] for i in idx_seq)
""")

md("## Validation: greedy vs beam search")

code("""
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

def cer(pred, ref):
    if len(ref) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return edit_distance(list(pred), list(ref)) / len(ref)

def wer(pred, ref):
    ref_words = ref.split()
    if len(ref_words) == 0:
        return 0.0 if len(pred.split()) == 0 else 1.0
    return edit_distance(pred.split(), ref_words) / len(ref_words)

def corpus_cer_wer(preds, refs):
    cers = [cer(p, r) for p, r in zip(preds, refs)]
    wers = [wer(p, r) for p, r in zip(preds, refs)]
    return sum(cers) / len(cers), sum(wers) / len(wers)

val_target_by_id = dict(zip(val_df.ID, val_df.Target.astype(str)))
val_widths = estimate_widths(val_df, IMAGE_DIR, TARGET_HEIGHT)
val_ds = LineDataset(val_df, IMAGE_DIR, None, TARGET_HEIGHT, MAX_WIDTH)
val_loader = DataLoader(val_ds, batch_sampler=BucketBatchSampler(val_widths, BATCH_SIZE, shuffle=False),
                         collate_fn=collate_fn, num_workers=2)

greedy_preds, beam_preds, refs = [], [], []
t0 = time.time()
with torch.no_grad():
    for imgs, _, _, ids in val_loader:
        imgs = imgs.to(DEVICE)
        logits = model(imgs)  # (T, B, C)
        greedy_batch = logits.argmax(2).permute(1, 0).cpu().tolist()
        logits_np = logits.permute(1, 0, 2).cpu().numpy()  # (B, T, C)
        for i, _id in enumerate(ids):
            greedy_preds.append(tok.decode_greedy(greedy_batch[i]))
            beam_preds.append(decode_beam(logits_np[i], tok, beam_width=10, top_k=10))
            refs.append(val_target_by_id[_id])
print(f"val decode done in {time.time()-t0:.0f}s")

g_cer, g_wer = corpus_cer_wer(greedy_preds, refs)
b_cer, b_wer = corpus_cer_wer(beam_preds, refs)
print(f"greedy: CER {g_cer:.4f}  WER {g_wer:.4f}  final {0.7*g_cer+0.3*g_wer:.4f}")
print(f"beam:   CER {b_cer:.4f}  WER {b_wer:.4f}  final {0.7*b_cer+0.3*b_wer:.4f}")

use_beam = (0.7*b_cer + 0.3*b_wer) < (0.7*g_cer + 0.3*g_wer)
print("Using", "BEAM" if use_beam else "GREEDY", "for final submission")
""")

md("## Inference on Test.csv -> submission.csv (using the better decoder)")

code("""
test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]
test_widths = estimate_widths(test_df, IMAGE_DIR, TARGET_HEIGHT)
test_ds = LineDataset(test_df, IMAGE_DIR, None, TARGET_HEIGHT, MAX_WIDTH)
test_loader = DataLoader(test_ds, batch_sampler=BucketBatchSampler(test_widths, BATCH_SIZE, shuffle=False),
                          collate_fn=collate_fn, num_workers=2)

all_ids, all_preds = [], []
t0 = time.time()
with torch.no_grad():
    for imgs, _, _, ids in test_loader:
        imgs = imgs.to(DEVICE)
        logits = model(imgs)
        if use_beam:
            logits_np = logits.permute(1, 0, 2).cpu().numpy()
            decoded = [decode_beam(logits_np[i], tok, beam_width=10, top_k=10) for i in range(len(ids))]
        else:
            greedy_batch = logits.argmax(2).permute(1, 0).cpu().tolist()
            decoded = [tok.decode_greedy(p) for p in greedy_batch]
        all_ids.extend(ids)
        all_preds.extend(decoded)
print(f"test decode done in {time.time()-t0:.0f}s")

sub = pd.DataFrame({"ID": all_ids, "Target": all_preds})
sample_sub = pd.read_csv(f"{DATA_DIR}/SampleSubmission.csv")
sub = sample_sub[["ID"]].merge(sub, on="ID", how="left")
sub["Target"] = sub["Target"].fillna("")
sub.to_csv(f"{OUT_DIR}/submission.csv", index=False)
print(sub.shape, "rows written; decoder used:", "beam" if use_beam else "greedy")
sub.head(10)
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "beam_inference" / "beam_inference.ipynb"
out_path.parent.mkdir(exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
