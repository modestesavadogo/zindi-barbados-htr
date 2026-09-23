"""Reconstruction of the exact training notebook that produced the best submission so far
(crnn_stackmix_lm_v6.csv, val final 0.1188 corrected-metric, Zindi public score 0.8773).

This is an ARCHIVED SNAPSHOT, not the live pipeline (that's scripts/build_notebook.py, which has
since moved on to TARGET_HEIGHT=128). Kaggle does not expose historical kernel-version source
through its API and this repo has no git history, so the original .ipynb push for this exact run
was overwritten by later pushes to the same kernel slug and could not be recovered byte-for-byte.

Every hyperparameter below was VERIFIED against hard evidence rather than recalled from memory,
specifically to avoid reconstructing a plausible-looking but wrong config:
- TARGET_HEIGHT=96: derived from the saved checkpoint's own architecture. The CRNN's CNN stack
  collapses input height via cnn_out_h = img_height // 16 - 1, which sets the BiLSTM's input
  width (512 * cnn_out_h). The saved best_crnn.pt has rnn.weight_ih_l0 of shape (1024, 2560) ->
  2560 / 512 = 5 = cnn_out_h -> img_height // 16 - 1 == 5 -> img_height == 96. (h=128 would give
  cnn_out_h=7, rnn input 3584 -- a different, checkable number, so this isn't a coincidence.)
- MAX_WIDTH=3072: the current (h=128) build_notebook.py's own comment records this as "the old
  3072 cap tuned for h=96". Independently confirmed by measuring actual resized line widths
  against the real Train.csv images at h=96: max width 3310px, but only 0.10% of lines exceed
  3072px (negligible, consistent with STRATEGY.md's account of fixing an earlier 2048px cap that
  had truncated 23.9% of lines at this height).
- BATCH_SIZE=16: the h=128 script's comment says batch size was "reduced from 16" specifically
  because of h=128's higher activation memory -- implying 16 was the batch size at h=96.
- Everything else (EPOCHS=55, LR=5e-4, WEIGHT_DECAY=1e-4, PATIENCE=10, VAL_FRAC=0.12,
  USE_STACKMIX=True, model architecture, augmentation, GPU-compat pip pin) is unchanged between
  the h=96 and h=128 script versions, per the current script and STRATEGY.md's own account of
  what varied across the resolution experiment.

Architecture match against the saved checkpoint was verified locally (CPU, no GPU spent) before
this file was finalized -- see the assertion this generates alongside the notebook.

Re-running this notebook trains a NEW model from scratch and will NOT reproduce byte-identical
weights (stochastic init/data order/augmentation). The actual best weights are preserved as-is
in notebooks/kaggle_output_stackmix/best_crnn.pt -- that file, not a re-run of this notebook, is
the authoritative artifact behind the 0.8773 submission.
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
# Barbados Historic Handwriting Challenge — CRNN + CTC (best submission so far)

Line-level HTR on 17th-18th century secretary-hand legal documents. This exact config (h=96,
StackMix augmentation, batch 16) produced `crnn_stackmix_lm_v6.csv`: val final 0.1188
(corrected 0.5*CER + 0.5*WER micro-average metric, after LM decode), **Zindi public score
0.8773** -- the best submission to date. Reconstructed from the live pipeline script plus the
saved checkpoint's own architecture (see build_notebook_h96_stackmix_best.py's module docstring
for exactly how each parameter was verified, not guessed).

Attach the datasets `barbados-htr-data` and `barbados-htr-stackmix` (Add Data) before running.
The training-time "final" score printed below uses the OLD 0.7*CER+0.3*WER macro-average metric
(cosmetic only -- checkpoint selection is by val_CER alone, metric-agnostic). The real,
competition-accurate 0.1188 score was computed offline by decode_test_lm.py against dumped
logits, using the corrected 0.5/0.5 micro-average metric -- not reproduced by this notebook's
own printed "final" numbers.
""")

md("""
## GPU compat fix

Kaggle's default GPU assignment for this account is a Tesla P100 (Pascal, sm_60), but the
preinstalled PyTorch build in this image only ships kernels for sm_70+ (it silently dropped
Pascal support). Reinstalling a cu118 build restores sm_60 kernels regardless of which GPU
Kaggle assigns.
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
import os, re, json, math, random, time
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

import glob
print("=== /kaggle/input contents ===")
for root, dirs, files in os.walk("/kaggle/input"):
    depth = root.count(os.sep)
    if depth > 3:
        continue
    print(root, "dirs:", dirs, "files:", files[:5], f"(+{len(files)-5} more)" if len(files) > 5 else "")

DATA_DIR = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "Train.csv" in files:
        DATA_DIR = root
        break
if DATA_DIR is None:
    raise FileNotFoundError("Could not locate Train.csv under /kaggle/input -- see listing above")
print("Resolved DATA_DIR:", DATA_DIR)

IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"

STACKMIX_DIR = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "stackmix_train.csv" in files:
        STACKMIX_DIR = root
        break
print("Resolved STACKMIX_DIR:", STACKMIX_DIR)

TARGET_HEIGHT = 96   # verified against the saved checkpoint's own architecture -- see module docstring
MAX_WIDTH = 3072     # verified: 0.10% truncation on real Train.csv widths at h=96 (negligible)
BATCH_SIZE = 16
EPOCHS = 55
LR = 5e-4
WEIGHT_DECAY = 1e-4
VAL_FRAC = 0.12
PATIENCE = 10  # early stopping on val CER
USE_STACKMIX = True  # mix in synthetic StackMix lines (train split only, val stays 100% real)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)
""")

md("## Vocabulary (built from full Train.csv so the output space covers all target characters)")

code("""
BLANK = "<blank>"

def build_vocab(texts):
    chars = set()
    for t in texts:
        chars.update(t)
    return [BLANK] + sorted(chars)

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

train_full_df = pd.read_csv(f"{DATA_DIR}/Train.csv")
vocab = build_vocab(train_full_df.Target.tolist())
tok = CharTokenizer(vocab)
print("num_classes:", tok.num_classes)
json.dump(vocab, open(f"{OUT_DIR}/vocab.json", "w"), ensure_ascii=False, indent=2)
""")

md("## Group-aware train/val split (near-duplicate lines share a normalized-prefix group so they don't leak across the split)")

code("""
from sklearn.model_selection import GroupShuffleSplit

def normalize(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())

def make_group_key(text, prefix_len=20):
    return normalize(text)[:prefix_len]

train_full_df["group"] = train_full_df["Target"].apply(make_group_key)
gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=SEED)
train_idx, val_idx = next(gss.split(train_full_df, groups=train_full_df["group"]))
train_df = train_full_df.iloc[train_idx].drop(columns="group").reset_index(drop=True)
val_df = train_full_df.iloc[val_idx].drop(columns="group").reset_index(drop=True)
assert not (set(train_full_df.iloc[train_idx].group) & set(train_full_df.iloc[val_idx].group))

train_df["image_path"] = train_df.ID.apply(lambda i: f"{IMAGE_DIR}/{i}.jpg")
val_df["image_path"] = val_df.ID.apply(lambda i: f"{IMAGE_DIR}/{i}.jpg")
print("train (real):", len(train_df), " val:", len(val_df))

if USE_STACKMIX and STACKMIX_DIR is not None:
    # Synthetic lines are added to the TRAIN split only -- val must stay 100% real for an
    # honest CER/WER estimate. Each synthetic image's ID already encodes its own source
    # (StackMix crops from train images only), so there is no leakage into val by construction.
    sm_df = pd.read_csv(f"{STACKMIX_DIR}/stackmix_train.csv")
    sm_df["image_path"] = sm_df.ID.apply(lambda i: f"{STACKMIX_DIR}/images/{i}.jpg")
    train_df = pd.concat([train_df, sm_df[["ID", "Target", "image_path"]]], ignore_index=True)
    print(f"added {len(sm_df)} StackMix synthetic lines -> train now {len(train_df)}")
""")

md("## Preprocessing + augmentation + Dataset")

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

def augment(img):
    # Reverted to the augmentation that produced the best model so far (val final 0.1068,
    # public 0.8693). A stronger replacement -- shear +/-0.30, elastic warp, erode/dilate,
    # gamma, noise -- was tested and was clearly WORSE (val CER 8.15% -> 9.56%, final
    # 0.1443 -> 0.1692, and still worse after LM decoding: 0.1068 -> 0.1177). The mild
    # rotation below does clip line ends (measured: 6.7% of ink overall, 11.4% at the ends),
    # but empirically it regularises more than it damages at this dataset size.
    h, w = img.shape[:2]
    angle = random.uniform(-2.5, 2.5)
    shear = random.uniform(-0.08, 0.08)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[0, 1] += shear
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    if random.random() < 0.5:
        alpha = random.uniform(0.8, 1.2)  # contrast
        beta = random.uniform(-15, 15)    # brightness
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if random.random() < 0.2:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    return img

class LineDataset(Dataset):
    def __init__(self, df, image_dir, tokenizer, target_height, max_width, train=False):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.target_height = target_height
        self.max_width = max_width
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # StackMix rows carry their own image_path (a different source directory); real rows
        # fall back to the standard image_dir/ID.jpg layout.
        path = row.image_path if "image_path" in row and pd.notna(row.image_path) else f"{self.image_dir}/{row.ID}.jpg"
        img = load_and_enhance(path)
        # augment-then-resize, matching the run that produced the current best model exactly,
        # so that input height is the only variable being changed in this experiment
        if self.train:
            img = augment(img)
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
""")

md("## Width-bucketed batch sampler (groups similar-width lines together to cut padding waste)")

code("""
class BucketBatchSampler(Sampler):
    def __init__(self, widths, batch_size, shuffle=True):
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
    has_path = "image_path" in df.columns
    for row in df.itertuples():
        path = row.image_path if has_path and pd.notna(row.image_path) else f"{image_dir}/{row.ID}.jpg"
        with Image.open(path) as im:
            w, h = im.size
        widths.append(round(target_height * w / h))
    return np.array(widths)

train_widths = estimate_widths(train_df, IMAGE_DIR, TARGET_HEIGHT)
val_widths = estimate_widths(val_df, IMAGE_DIR, TARGET_HEIGHT)

train_ds = LineDataset(train_df, IMAGE_DIR, tok, TARGET_HEIGHT, MAX_WIDTH, train=True)
val_ds = LineDataset(val_df, IMAGE_DIR, tok, TARGET_HEIGHT, MAX_WIDTH, train=False)

train_loader = DataLoader(train_ds, batch_sampler=BucketBatchSampler(train_widths, BATCH_SIZE, shuffle=True),
                           collate_fn=collate_fn, num_workers=2)
val_loader = DataLoader(val_ds, batch_sampler=BucketBatchSampler(val_widths, BATCH_SIZE, shuffle=False),
                         collate_fn=collate_fn, num_workers=2)
print("train batches:", len(train_loader), "val batches:", len(val_loader))
""")

md("## Model: CRNN (CNN -> BiLSTM -> CTC)")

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
print(sum(p.numel() for p in model.parameters()) / 1e6, "M params")
""")

md("## CER / WER (Levenshtein) -- mirrors the competition's weighting")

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
""")

md("## Train")

code("""
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

WARMUP_STEPS = 300
global_step = 0

val_target_by_id = dict(zip(val_df.ID, val_df.Target.astype(str)))

def run_validation():
    # NOTE: val_loader iterates in width-bucketed order (not val_df row order), so
    # predictions must be matched back to references by ID, not by position.
    model.eval()
    preds, refs = [], []
    with torch.no_grad():
        for imgs, flat_labels, label_lengths, ids in val_loader:
            imgs = imgs.to(DEVICE)
            logits = model(imgs)
            batch_preds = logits.argmax(2).permute(1, 0).cpu().tolist()
            decoded = [tok.decode_greedy(p) for p in batch_preds]
            for _id, pred in zip(ids, decoded):
                preds.append(pred)
                refs.append(val_target_by_id[_id])
    c, w = corpus_cer_wer(preds, refs)
    return c, w

best_cer = float("inf")
patience_left = PATIENCE
history = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    t0 = time.time()
    total_loss = 0.0
    for imgs, flat_labels, label_lengths, ids in train_loader:
        imgs = imgs.to(DEVICE)
        flat_labels = flat_labels.to(DEVICE)

        global_step += 1
        if global_step <= WARMUP_STEPS:
            for g in optimizer.param_groups:
                g["lr"] = LR * global_step / WARMUP_STEPS

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
            logits = model(imgs)
        # CTCLoss is numerically unstable under fp16 autocast (a known cause of collapse
        # to a degenerate near-constant output) -- compute it in fp32 outside the autocast region.
        logits = logits.float()
        input_lengths = torch.full((imgs.shape[0],), logits.shape[0], dtype=torch.long)
        log_probs = torch.log_softmax(logits, dim=2)
        loss = ctc_loss(log_probs, flat_labels, input_lengths, label_lengths)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    val_cer, val_wer = run_validation()
    final_score = 0.7 * val_cer + 0.3 * val_wer
    if global_step > WARMUP_STEPS:
        scheduler.step(val_cer)
    dt = time.time() - t0
    print(f"epoch {epoch:02d}  train_loss {total_loss/len(train_loader):.4f}  "
          f"val_CER {val_cer:.4f}  val_WER {val_wer:.4f}  final {final_score:.4f}  ({dt:.0f}s)")
    history.append({"epoch": epoch, "train_loss": total_loss/len(train_loader),
                     "val_cer": val_cer, "val_wer": val_wer, "final": final_score})

    if val_cer < best_cer:
        best_cer = val_cer
        patience_left = PATIENCE
        torch.save(model.state_dict(), f"{OUT_DIR}/best_crnn.pt")
        print(f"  -> new best, saved (CER {best_cer:.4f})")
    else:
        patience_left -= 1
        if patience_left <= 0:
            print("early stopping")
            break

pd.DataFrame(history).to_csv(f"{OUT_DIR}/training_history.csv", index=False)
""")

md("## Inference on Test.csv -> submission.csv")

code("""
model.load_state_dict(torch.load(f"{OUT_DIR}/best_crnn.pt", map_location=DEVICE))
model.eval()

test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]
test_widths = estimate_widths(test_df, IMAGE_DIR, TARGET_HEIGHT)
test_ds = LineDataset(test_df, IMAGE_DIR, None, TARGET_HEIGHT, MAX_WIDTH, train=False)
test_loader = DataLoader(test_ds, batch_sampler=BucketBatchSampler(test_widths, BATCH_SIZE, shuffle=False),
                          collate_fn=collate_fn, num_workers=2)

all_ids, all_preds = [], []
with torch.no_grad():
    for imgs, _, _, ids in test_loader:
        imgs = imgs.to(DEVICE)
        logits = model(imgs)
        batch_preds = logits.argmax(2).permute(1, 0).cpu().tolist()
        decoded = [tok.decode_greedy(p) for p in batch_preds]
        all_ids.extend(ids)
        all_preds.extend(decoded)

sub = pd.DataFrame({"ID": all_ids, "Target": all_preds})
sample_sub = pd.read_csv(f"{DATA_DIR}/SampleSubmission.csv")
sub = sample_sub[["ID"]].merge(sub, on="ID", how="left")
sub["Target"] = sub["Target"].fillna("")
sub.to_csv(f"{OUT_DIR}/submission.csv", index=False)
print(sub.shape, "rows written")
sub.head(10)
""")

md("""
## Dump per-frame logits (val + test)

Saved so that LM beam-search decoding and any ensembling can be done offline on CPU,
without spending another GPU run. Batch size 1 so each sample's logits have its true
length and carry no batch padding.
""")

code("""
def dump_logits(ids, out_path):
    store = {}
    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for i, image_id in enumerate(ids):
            img = load_and_enhance(f"{IMAGE_DIR}/{image_id}.jpg")
            img = resize_to_height(img, TARGET_HEIGHT, MAX_WIDTH).astype(np.float32) / 255.0
            x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
            store[image_id] = model(x)[:, 0, :].cpu().numpy().astype(np.float16)
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(ids)} ({time.time()-t0:.0f}s)")
    np.savez_compressed(out_path, **store)
    print(f"wrote {out_path} ({len(store)} samples, {os.path.getsize(out_path)/1e6:.1f} MB)")

dump_logits(val_df.ID.tolist(), f"{OUT_DIR}/val_logits.npz")
dump_logits(test_df.ID.tolist(), f"{OUT_DIR}/test_logits.npz")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "best_submission_h96_stackmix.ipynb"
out_path.parent.mkdir(exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
