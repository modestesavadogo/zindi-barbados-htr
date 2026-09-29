"""Kaggle notebook: ZERO-SHOT probe of Kosmos-2.5 (Microsoft, MIT) on real historical handwriting lines, BEFORE any training commitment --
same discipline that caught GOT-OCR2.0's weak domain fit early (STRATEGY.md 2026-09-27) instead of wasting GPU hours discovering it after training.
No training, no fold trick needed (Kosmos-2.5's processor uses flattened patches, resolution/aspect-ratio flexible by design, unlike Florence-2/
GOT-OCR2's fixed square input) -- feed the raw line crop directly. fp32 for safety (a quick diagnostic, not a speed-critical run); ~10 real val lines.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from frozen_val_ids import FROZEN_VAL_IDS  # noqa: E402

CONST = {"@@FROZEN@@": repr(sorted(FROZEN_VAL_IDS)[:10])}
CELLS = []


def code(src):
    for k, v in CONST.items():
        src = src.replace(k, v)
    assert "@@" not in src, "unreplaced placeholder"
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


def md(src):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


md("""
# Kosmos-2.5 zero-shot probe on real historical handwriting lines (no training, ~5-10 min)
Attach dataset `barbados-htr-data`. Internet ON. GPU (T4).
""")

code(r"""
import subprocess, sys, time, re, csv
t0 = time.time()
r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
assert r.returncode == 0 and r.stdout.strip(), "NO GPU visible"
print("GPU:", r.stdout.strip(), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.56"], check=True)
import torch
from transformers import AutoProcessor, Kosmos2_5ForConditionalGeneration
import transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, flush=True)
assert torch.cuda.is_available(), "NO GPU"
DEV = "cuda:0"
""")

md("## Data: 10 real val lines with ground truth")

code(r"""
import os
from PIL import Image
DATA_DIR = next(root for root, dirs, files in os.walk("/kaggle/input") if "Train.csv" in files)
IMAGE_DIR = f"{DATA_DIR}/images"
rows = {r["ID"]: r["Target"] for r in csv.DictReader(open(f"{DATA_DIR}/Train.csv", encoding="utf-8-sig"))}
IDS = @@FROZEN@@
print("probing", len(IDS), "lines", flush=True)
""")

md("## Model + zero-shot OCR (fp32, no fold trick -- native flattened-patches processor)")

code(r"""
repo = "microsoft/kosmos-2.5"
model = Kosmos2_5ForConditionalGeneration.from_pretrained(repo, device_map=DEV, dtype=torch.float32)
processor = AutoProcessor.from_pretrained(repo)
print("loaded, params:", sum(p.numel() for p in model.parameters()) / 1e6, "M | elapsed", round(time.time() - t0, 1), "s", flush=True)

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

BBOX_RE = re.compile(r"<bbox>.*?</bbox>")
results = []
for i in IDS:
    im = Image.open(f"{IMAGE_DIR}/{i}.jpg").convert("RGB")
    inputs = processor(text="<ocr>", images=im, return_tensors="pt")
    inputs = {k: (v.to(DEV) if hasattr(v, "to") else v) for k, v in inputs.items()}
    if "flattened_patches" in inputs: inputs["flattened_patches"] = inputs["flattened_patches"].to(torch.float32)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=200)
    raw = processor.batch_decode(gen, skip_special_tokens=True)[0]
    pred = BBOX_RE.sub("", raw).strip()
    ref = rows[i]
    d = lev(list(pred.lower()), list(ref.lower())) / max(len(pred), len(ref), 1)
    results.append(d)
    print(f"  norm_dist={d:.3f}\n    pred: {pred!r}\n    ref:  {ref!r}", flush=True)
import numpy as np
print(f"\nmean normalized char distance over {len(results)} lines: {np.mean(results):.4f}", flush=True)
print("DONE", flush=True)
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
for c in CELLS:
    if c["cell_type"] == "code":
        compile("".join(c["source"]), "cell", "exec")
d = ROOT / "notebooks" / "kosmos25_zeroshot"; d.mkdir(parents=True, exist_ok=True)
(d / "kosmos25_zeroshot.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": "modestesavadogomaths/barbados-kosmos25-zeroshot", "title": "Barbados Kosmos2.5 zeroshot", "code_file": "kosmos25_zeroshot.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["modestesavadogomaths/barbados-htr-data"], "competition_sources": [], "kernel_sources": [], "machine_shape": "NvidiaTeslaT4"}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", d)
