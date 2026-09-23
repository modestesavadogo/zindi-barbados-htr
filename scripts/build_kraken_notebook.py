"""Generates notebooks/kraken_train/kraken_train.ipynb: fine-tunes Kraken's pretrained
historical-handwriting model (CATMuS-family, Zenodo DOI 10.5281/zenodo.10592716) on our
training data via `ketos train`, then compares CER/WER against the CRNN baseline on the
same group-aware validation split, and writes a submission.csv.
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
# Kraken-OCR fine-tune (CATMuS pretrained base)

Fine-tunes Kraken's pretrained historical-handwriting recognition model on our training
lines via `ketos train --resize new`, using the same group-aware split as the CRNN run
so CER/WER are directly comparable. Attach `barbados-htr-data` before running.
""")

code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kraken==6.0.3"], check=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "torch==2.4.1", "torchvision==0.19.1", "--index-url", "https://download.pytorch.org/whl/cu118"],
    check=True,
)
""")

code("""
import os, re, json, shutil, subprocess, time, glob
import numpy as np
import pandas as pd
import torch

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"
WORK_DIR = "/kaggle/temp/kraken_train_data"  # NOT /kaggle/working: thousands of symlinked
                                              # training images would otherwise be tracked
                                              # as versioned kernel output (times out/rate-limits
                                              # the Kaggle API when fetching results afterward).
LOG_DIR = "/kaggle/temp/kraken_logs"
MODEL_PREFIX = "/kaggle/working/kraken_model"
BASE_MODEL = "10.5281/zenodo.12743230"  # CATMuS Medieval: handwritten-manuscript HTR model
                                        # (the starter kit's default, 10592716, resolves to
                                        # CATMuS-Print [Large] -- a *printed*-text model and
                                        # the largest variant, which is why the first attempt
                                        # took 80-90 min/epoch. Medieval is the right domain
                                        # (handwriting) even though the languages differ.)

SEED = 42
EPOCHS = 15  # hard ceiling; --lag below stops earlier if val metric plateaus
BATCH_SIZE = 16
VAL_FRAC = 0.12

print("DATA_DIR:", DATA_DIR)
print("cuda available:", torch.cuda.is_available())
""")

md("## Same group-aware split as the CRNN run (fair CER/WER comparison)")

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
train_df = train_full_df.iloc[train_idx].drop(columns="group").reset_index(drop=True)
val_df = train_full_df.iloc[val_idx].drop(columns="group").reset_index(drop=True)
assert not (set(train_full_df.iloc[train_idx].group) & set(train_full_df.iloc[val_idx].group))
print("train:", len(train_df), "val:", len(val_df))
""")

md("## Prepare Kraken training manifest (image + matching .gt.txt per line, per `ketos train -f path`)")

code("""
def prepare_training_data(df, image_dir, work_dir):
    os.makedirs(work_dir, exist_ok=True)
    manifest_path = os.path.join(work_dir, "training_manifest.txt")
    added = 0
    with open(manifest_path, "w", encoding="utf-8") as manifest:
        for _, row in df.iterrows():
            record_id = str(row.ID)
            label = str(row.Target).strip()
            if not record_id or not label:
                continue
            src_image = os.path.join(image_dir, f"{record_id}.jpg")
            if not os.path.exists(src_image):
                continue
            dst_image = os.path.join(work_dir, f"{record_id}.jpg")
            dst_label = os.path.join(work_dir, f"{record_id}.gt.txt")
            if not os.path.exists(dst_image):
                try:
                    os.symlink(os.path.abspath(src_image), dst_image)
                except OSError:
                    shutil.copy2(src_image, dst_image)
            with open(dst_label, "w", encoding="utf-8") as fp:
                fp.write(label)
            manifest.write(f"{dst_image}\\n")
            added += 1
    print(f"prepared {added} training samples in {work_dir}")
    return manifest_path

manifest_path = prepare_training_data(train_df, IMAGE_DIR, WORK_DIR)
os.makedirs(LOG_DIR, exist_ok=True)
""")

md("## Fetch the pretrained base model (`ketos train -i` needs a local file path, not a bare DOI)")

code("""
def find_mlmodels(since_ts):
    found = []
    for base in [os.path.expanduser("~"), "/root", os.getcwd()]:
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base):
            for f in files:
                if f.endswith(".mlmodel"):
                    p = os.path.join(root, f)
                    try:
                        if os.path.getmtime(p) >= since_ts:
                            found.append(p)
                    except OSError:
                        pass
    return found

t_before = time.time() - 5
get_result = subprocess.run(["kraken", "get", BASE_MODEL], capture_output=True, text=True)
print(get_result.stdout[-2000:])
if get_result.returncode != 0:
    print("=== kraken get STDERR ===")
    print(get_result.stderr[-2000:])
    raise RuntimeError("kraken get failed to fetch the base model")

downloaded = find_mlmodels(t_before)
if not downloaded:
    raise FileNotFoundError("kraken get succeeded but no .mlmodel file was found afterward")
base_model_path = max(downloaded, key=os.path.getmtime)
print("resolved base model path:", base_model_path)
""")

md("## Fine-tune via `ketos train` (loads the pretrained base model, resizes output layer to our vocabulary)")

code("""
cmd = [
    "ketos", "--device", "auto", "train",
    "-t", manifest_path,
    "-f", "path",
    "-o", MODEL_PREFIX,
    "-N", str(EPOCHS),
    "-B", str(BATCH_SIZE),
    "-p", "0.9",
    "--lag", "5",
    "--log-dir", LOG_DIR,
    "-i", base_model_path,
    "--resize", "new",
]
print("running:", " ".join(cmd))
t0 = time.time()
# Stream output live instead of buffering it all until the process exits, so progress is
# visible in real time (both here and in the Kaggle web UI's live log while it's running).
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
lines = []
for line in proc.stdout:
    print(line, end="")
    lines.append(line)
proc.wait()
print(f"ketos train finished in {time.time()-t0:.0f}s, returncode={proc.returncode}")
if proc.returncode != 0:
    raise RuntimeError("ketos train failed")
""")

md("## Load the best checkpoint (most recently modified .mlmodel)")

code("""
candidates = glob.glob(MODEL_PREFIX + "*.mlmodel")
if not candidates:
    raise FileNotFoundError(f"No .mlmodel checkpoints found matching {MODEL_PREFIX}*.mlmodel")
best_model_path = max(candidates, key=os.path.getmtime)
print("using checkpoint:", best_model_path)

from kraken.lib.models import load_any
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_any(best_model_path, device=device)
print("model loaded on", device)
""")

md("## Recognition on pre-cropped single-line images (no page segmentation needed -- whole image is one line)")

code("""
from PIL import Image
from kraken.containers import BBoxLine, Segmentation
from kraken.rpred import rpred as kraken_rpred

def recognize_line(model, image_path):
    with Image.open(image_path) as img:
        img = img.convert("L")
        bbox = (0, 0, img.width, img.height)
        line = BBoxLine(id="line", bbox=bbox, text_direction="horizontal-lr")
        seg = Segmentation(type="bbox", imagename=None, text_direction="horizontal-lr",
                            script_detection=False, lines=[line])
        texts = []
        for rec in kraken_rpred(model, img, seg, bidi_reordering=True):
            if getattr(rec, "prediction", None) is not None:
                texts.append(str(rec.prediction))
        return " ".join(texts).strip()
""")

md("## Validation: Kraken CER/WER vs the CRNN baseline (8.07% CER / 29.03% WER)")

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

val_preds, val_refs = [], []
t0 = time.time()
for _, row in val_df.iterrows():
    image_path = os.path.join(IMAGE_DIR, f"{row.ID}.jpg")
    try:
        pred = recognize_line(model, image_path)
    except Exception as exc:
        print(f"[WARN] failed on {row.ID}: {exc}")
        pred = ""
    val_preds.append(pred)
    val_refs.append(str(row.Target))
print(f"val decode done in {time.time()-t0:.0f}s")

k_cer, k_wer = corpus_cer_wer(val_preds, val_refs)
CRNN_CER, CRNN_WER = 0.0807, 0.2903
print(f"kraken: CER {k_cer:.4f}  WER {k_wer:.4f}  final {0.7*k_cer+0.3*k_wer:.4f}")
print(f"crnn:   CER {CRNN_CER:.4f}  WER {CRNN_WER:.4f}  final {0.7*CRNN_CER+0.3*CRNN_WER:.4f}")
kraken_wins = (0.7*k_cer + 0.3*k_wer) < (0.7*CRNN_CER + 0.3*CRNN_WER)
print("Kraken", "BEATS" if kraken_wins else "does not beat", "the CRNN baseline")
""")

md("## Inference on Test.csv -> submission.csv")

code("""
test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]

all_ids, all_preds = [], []
t0 = time.time()
for _, row in test_df.iterrows():
    image_path = os.path.join(IMAGE_DIR, f"{row.ID}.jpg")
    try:
        pred = recognize_line(model, image_path)
    except Exception as exc:
        print(f"[WARN] failed on {row.ID}: {exc}")
        pred = ""
    all_ids.append(row.ID)
    all_preds.append(pred)
print(f"test decode done in {time.time()-t0:.0f}s")

sub = pd.DataFrame({"ID": all_ids, "Target": all_preds})
sample_sub = pd.read_csv(f"{DATA_DIR}/SampleSubmission.csv")
sub = sample_sub[["ID"]].merge(sub, on="ID", how="left")
sub["Target"] = sub["Target"].fillna("")
sub.to_csv(f"{OUT_DIR}/submission.csv", index=False)
print(sub.shape, "rows written")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "kraken_train" / "kraken_train.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
