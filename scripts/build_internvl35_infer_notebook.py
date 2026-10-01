"""Kaggle notebook: INFERENCE ONLY for InternVL3.5 run 1's adapter (no training). Run 1's own kernel hit its 3.40h hard-exit watchdog during
TEST decode (160/1374 done) -- this is NOT a bug, the watchdog worked as designed to protect the GPU budget. Training itself completed cleanly
(4 epochs, quick-val CER 0.0687) and the full honest VAL decode (475 lines) also completed before the watchdog fired (raw score 0.8188, corrected
0.8660 after sanitizing 2 degenerate lines -- STRATEGY.md 2026-10-01). The adapter was re-uploaded as a plain Kaggle DATASET (sidesteps any
ERROR-status kernel_source restriction, same pattern used for Phi-3.5-vision run 2's recovery). This notebook loads that dataset's adapter and
decodes the full 1374 test lines fresh (val is already complete and does not need to be redone) -- fast since there is no training loop.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from frozen_val_ids import FROZEN_VAL_IDS  # noqa: E402

FOLD_SRC = (ROOT / "scripts" / "florence_fold.py").read_text(encoding="utf-8")
CONST = {"@@FROZEN@@": repr(sorted(FROZEN_VAL_IDS)), "@@FOLD@@": FOLD_SRC}
CELLS = []


def code(src):
    for k, v in CONST.items():
        src = src.replace(k, v)
    assert "@@" not in src, "unreplaced placeholder"
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


def md(src):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


md("""
# InternVL3.5 run 1 -- INFERENCE ONLY (no training), completing test predictions from the salvaged adapter
Attach dataset `barbados-htr-data` AND dataset `barbados-internvl35-checkpoint`. Internet ON. GPU (T4).
""")

code(r"""
import os, sys, subprocess, json, time, csv
from pathlib import Path
T_START = time.time()
def elapsed_h(): return (time.time() - T_START) / 3600
MODEL_ID = "OpenGVLab/InternVL3_5-2B-HF"
PROMPT_TEXT = "Transcribe the handwritten text in this image exactly as written, in reading order. Only output the transcription, nothing else."
LORA_R, LORA_ALPHA = 32, 64
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working")); OUT.mkdir(parents=True, exist_ok=True)
r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
assert r.returncode == 0 and r.stdout.strip(), "NO GPU visible -- refusing to run"
print("GPU:", r.stdout.strip(), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "accelerate"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
import torch, numpy as np
from PIL import Image
import transformers, peft
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, "| peft", peft.__version__, flush=True)
assert torch.cuda.is_available(), "torch cannot see the GPU"
from transformers import AutoModelForImageTextToText, AutoProcessor
DEV = "cuda"; AMP = True
""")

md("## Line folding (scripts/florence_fold.py, embedded verbatim)")

code(r"""
@@FOLD@@
""")

md("## Data: test IDs")

code(r"""
DATA_DIR = next(root for root, dirs, files in os.walk("/kaggle/input") if "Train.csv" in files)
IMAGE_DIR = f"{DATA_DIR}/images"
test_ids = [r["ID"] for r in csv.DictReader(open(f"{DATA_DIR}/Test.csv", encoding="utf-8-sig"))]
print("test", len(test_ids), flush=True)

ADAPTER_DIR = next(Path(r) for r, d, f in os.walk("/kaggle/input") if "adapter_model.safetensors" in f)
print("adapter:", ADAPTER_DIR, flush=True)
""")

md("## Model + decode helpers")

code(r"""
MSGS = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT_TEXT}]}]

class Lines(torch.utils.data.Dataset):
    def __init__(self, ids, proc):
        self.items, self.proc = ids, proc
        self.prompt_text = proc.apply_chat_template(MSGS, tokenize=False, add_generation_prompt=True)
    def __len__(self): return len(self.items)
    def __getitem__(self, k):
        i = self.items[k]
        im = Image.open(f"{IMAGE_DIR}/{i}.jpg").convert("RGB")
        canvas, K = fold_line(im, size=1024, jitter=0.0)
        enc = self.proc(text=self.prompt_text, images=[canvas], return_tensors="pt")
        return i, enc["input_ids"][0], enc["pixel_values"]

def make_loader(items, proc, bs):
    def collate(batch):
        ids = [b[0] for b in batch]
        px = torch.cat([b[2] for b in batch], dim=0)   # concat (not stack): flat (total_tiles, C, H, W), matches training's batching convention
        L = max(b[1].shape[0] for b in batch)
        inp = torch.full((len(batch), L), proc.tokenizer.pad_token_id, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
        for r, b in enumerate(batch):
            n = b[1].shape[0]; inp[r, L - n:] = b[1]; att[r, L - n:] = 1
        return ids, inp, att, px
    return torch.utils.data.DataLoader(Lines(items, proc), batch_size=bs, shuffle=False, collate_fn=collate, num_workers=2)

proc = AutoProcessor.from_pretrained(MODEL_ID)
if proc.tokenizer.pad_token_id is None: proc.tokenizer.pad_token = proc.tokenizer.eos_token
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.float16)
names = sorted({n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in
                {"down_proj", "fc1", "fc2", "gate_proj", "k_proj", "linear_1", "linear_2", "o_proj", "projection_layer", "q_proj", "up_proj", "v_proj"}})
model = peft.get_peft_model(model, peft.LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, target_modules=names, bias="none"))
from safetensors.torch import load_file
from peft import set_peft_model_state_dict
sd = load_file(str(ADAPTER_DIR / "adapter_model.safetensors"))
print("loaded adapter:", set_peft_model_state_dict(model, sd).unexpected_keys[:3], flush=True)
model.to(DEV); model.eval()

@torch.no_grad()
def decode(items, bs=4, tag=None, out_csv=None):
    preds = {}; t0 = time.time()
    for n, (ids, inp, att, px) in enumerate(make_loader(items, proc, bs)):
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            gen = model.generate(input_ids=inp.to(DEV), attention_mask=att.to(DEV), pixel_values=px.to(DEV), max_new_tokens=200, do_sample=False)
        gen = gen[:, inp.shape[1]:]
        for i, s in zip(ids, proc.batch_decode(gen, skip_special_tokens=True)): preds[i] = " ".join(s.split())
        if tag and (n + 1) % 20 == 0:
            print(f"  {tag}: {len(preds)}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
            if out_csv: pd_write(out_csv, preds)
    if out_csv: pd_write(out_csv, preds)
    return preds
def pd_write(path, preds):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["ID", "Target"]); [w.writerow([i, s]) for i, s in preds.items()]
""")

md("## Decode: test (1374) only -- val already complete from run 1")

code(r"""
tp = decode(test_ids, tag="test", out_csv=OUT / "test_preds.csv")
assert len(tp) == len(test_ids) and all(i in tp for i in test_ids)
json.dump({"model": MODEL_ID, "adapter_source": str(ADAPTER_DIR), "done": True, "total_h": elapsed_h()}, open(OUT / "run_config.json", "w"), indent=1)
print(f"DONE | test lines {len(tp)} | total elapsed {elapsed_h():.2f} h", flush=True)
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
for c in CELLS:
    if c["cell_type"] == "code":
        compile("".join(c["source"]), "cell", "exec")
d = ROOT / "notebooks" / "internvl35_ft_infer"; d.mkdir(parents=True, exist_ok=True)
(d / "internvl35_ft_infer.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": "modestesavadogomaths/barbados-internvl35-infer", "title": "Barbados Internvl35 Infer", "code_file": "internvl35_ft_infer.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["modestesavadogomaths/barbados-htr-data", "modestesavadogomaths/barbados-internvl35-checkpoint"],
        "competition_sources": [], "kernel_sources": [], "machine_shape": "NvidiaTeslaT4"}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", d)
