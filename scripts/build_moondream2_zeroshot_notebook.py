"""Kaggle notebook: ZERO-SHOT probe of Moondream2 (Apache-2.0, vikhyatk/moondream2) on real historical handwriting lines, BEFORE any training
commitment. Same discipline as the GOT-OCR2.0 and Kosmos-2.5 probes (STRATEGY.md 2026-09-27/29): both of those OCR/document-SPECIALIZED models
failed badly (GOT-OCR2 garbled, Kosmos-2.5 hallucinated unrelated modern text) -- the working hypothesis is that Florence-2 succeeded because it is
a flexible GENERAL-purpose VLM, not narrowly OCR-pretrained. Moondream2 fits that same general-purpose category (Apache-2.0, 2B params, "designed
to run efficiently everywhere", OCR is one of many supported tasks, not its narrow specialty) -- this probe tests that hypothesis with real data.
Requires trust_remote_code=True (Moondream2 ships its own modeling code, not a native transformers architecture) -- standard for this model.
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
# Moondream2 zero-shot probe on real historical handwriting lines (no training, ~5-10 min)
Attach dataset `barbados-htr-data`. Internet ON. GPU (T4).
""")

code(r"""
import subprocess, sys, time, csv
t0 = time.time()
r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
assert r.returncode == 0 and r.stdout.strip(), "NO GPU visible"
print("GPU:", r.stdout.strip(), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.17.0", "einops", "pyvips-binary", "pyvips"], check=True)
import torch
from transformers import AutoModelForCausalLM
import transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, flush=True)
assert torch.cuda.is_available(), "NO GPU"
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

md("## Model + zero-shot OCR query")

code(r"""
model = AutoModelForCausalLM.from_pretrained(
    "vikhyatk/moondream2", revision="2025-06-21", trust_remote_code=True      # NO device_map: it triggers a caching_allocator_warmup
).to("cuda")                                                                  # code path incompatible with Moondream2's custom model class
print("loaded, params:", sum(p.numel() for p in model.parameters()) / 1e6, "M | elapsed", round(time.time() - t0, 1), "s", flush=True)

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

PROMPT = "Transcribe the handwritten text in this image exactly as written, in reading order. Only output the transcription, nothing else."
results = []
for i in IDS:
    im = Image.open(f"{IMAGE_DIR}/{i}.jpg").convert("RGB")
    out = model.query(im, PROMPT)
    pred = " ".join(out["answer"].split())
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
d = ROOT / "notebooks" / "moondream2_zeroshot"; d.mkdir(parents=True, exist_ok=True)
(d / "moondream2_zeroshot.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": "modestesavadogomaths/barbados-moondream2-zeroshot", "title": "Barbados Moondream2 zeroshot", "code_file": "moondream2_zeroshot.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["modestesavadogomaths/barbados-htr-data"], "competition_sources": [], "kernel_sources": [], "machine_shape": "NvidiaTeslaT4"}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", d)
