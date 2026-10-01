"""Kaggle notebook: ZERO-SHOT probe of InternVL3.5-2B (OpenGVLab, Apache-2.0) on real historical handwriting lines, BEFORE any training commitment.
Same discipline as every other candidate probed this project (GOT-OCR2.0 REJECTED, Kosmos-2.5 REJECTED, Moondream2 PROMISING, Phi-3.5-vision
PROMISING but fragile -- STRATEGY.md 2026-09-27/2026-10-01). InternVL3.5 was proposed as the next candidate (2026-10-01 research) specifically
because it fixes the single biggest risk factor that caused repeated pain with Phi-3.5-vision this session: it is loaded via the NATIVE
`transformers` classes (`InternVLForConditionalGeneration` / `AutoModelForImageTextToText`, shipped in the library itself as of the "-HF"/"-hf"
checkpoints), not a `trust_remote_code` custom modeling.py -- this is the same tier of integration as Florence-2's native
`Florence2ForConditionalGeneration`, which never had any of the DynamicCache/CUDA-assert fragility seen with Phi-3.5-vision and Moondream2.
Apache-2.0, OpenGVLab (well-resourced, continuously iterated V1->V3.5), strong small-scale benchmarks (InternVL3.5-2B: 76.7 avg/9 benchmarks,
surpasses InternVL3-2B). Uses our proven line-folding trick (scripts/florence_fold.py) and the SAME two-call pattern (text-only chat-template
string, then processor(text, images) separately) used successfully for Phi-3.5-vision and Florence-2 -- avoids a known transformers bug where
passing a real PIL image directly inside `apply_chat_template`'s message content can raise a TypeError in some versions.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from frozen_val_ids import FROZEN_VAL_IDS  # noqa: E402

FOLD_SRC = (ROOT / "scripts" / "florence_fold.py").read_text(encoding="utf-8")
CONST = {"@@FROZEN@@": repr(sorted(FROZEN_VAL_IDS)[:10]), "@@FOLD@@": FOLD_SRC}
CELLS = []


def code(src):
    for k, v in CONST.items():
        src = src.replace(k, v)
    assert "@@" not in src, "unreplaced placeholder"
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


def md(src):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


md("""
# InternVL3.5-2B zero-shot probe on real historical handwriting lines (no training, ~10-15 min)
Attach dataset `barbados-htr-data`. Internet ON. GPU (T4). Native `transformers` integration (no trust_remote_code custom code).
""")

code(r"""
import subprocess, sys, time, csv
t0 = time.time()
r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
assert r.returncode == 0 and r.stdout.strip(), "NO GPU visible"
print("GPU:", r.stdout.strip(), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate"], check=True)
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
import transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, flush=True)
assert torch.cuda.is_available(), "NO GPU"
""")

md("## Line folding (scripts/florence_fold.py, embedded verbatim)")

code(r"""
@@FOLD@@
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

md("## Model + zero-shot OCR query (native transformers integration, no trust_remote_code)")

code(r"""
model_id = "OpenGVLab/InternVL3_5-2B-HF"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, device_map="cuda", torch_dtype=torch.bfloat16)
print("loaded, params:", sum(p.numel() for p in model.parameters()) / 1e6, "M | elapsed", round(time.time() - t0, 1), "s", flush=True)

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

PROMPT_TEXT = "Transcribe the handwritten text in this image exactly as written, in reading order. Only output the transcription, nothing else."
# text-only template (no real image passed here -- avoids a known transformers bug with PIL images inside apply_chat_template message content),
# then processor(text, images) separately, same proven two-call pattern used for Phi-3.5-vision and Florence-2 this project
messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT_TEXT}]}]
prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print("prompt template:", repr(prompt_text), flush=True)

results = []
for i in IDS:
    im = Image.open(f"{IMAGE_DIR}/{i}.jpg").convert("RGB")
    canvas, K = fold_line(im, size=1024)
    inputs = processor(text=prompt_text, images=[canvas], return_tensors="pt").to(model.device, dtype=torch.bfloat16)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    gen = gen[:, inputs["input_ids"].shape[1]:]
    pred = " ".join(processor.batch_decode(gen, skip_special_tokens=True)[0].split())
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
d = ROOT / "notebooks" / "internvl35_zeroshot"; d.mkdir(parents=True, exist_ok=True)
(d / "internvl35_zeroshot.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": "modestesavadogomaths/barbados-internvl35-zeroshot", "title": "Barbados Internvl35 Zeroshot", "code_file": "internvl35_zeroshot.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["modestesavadogomaths/barbados-htr-data"], "competition_sources": [], "kernel_sources": [], "machine_shape": "NvidiaTeslaT4"}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", d)
