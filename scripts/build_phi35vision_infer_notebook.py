"""Kaggle notebook: INFERENCE ONLY for Phi-3.5-vision run 2's adapter (no training). Run 2's own kernel crashed (Jupyter kernel died, infra issue,
not a code bug) partway through TEST decode (1120/1374) -- training itself succeeded cleanly (epoch 2, quick-val CER 0.0676, full val beam CER
0.0723 / score 0.8612, all salvaged from the partial kernel output). Kaggle also refused to attach that crashed kernel as a `kernel_source` for run 3
(ERROR status kernels can't be sources), so the checkpoint was re-uploaded as a plain Kaggle DATASET instead (`barbados-phi35vision-r2-checkpoint`,
sidesteps the ERROR-status restriction entirely). This notebook: loads that dataset's adapter, decodes the full 475 val + 1374 test lines fresh
(complete, honest, no partial files), and is fast since there is no training loop -- purely for building a submission from run 2's results now,
without waiting on run 3 (which trains a further epoch on Kaggle GPU separately).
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
# Phi-3.5-vision run 2 -- INFERENCE ONLY (no training), completing val+test from the salvaged adapter
Attach dataset `barbados-htr-data` AND dataset `barbados-phi35vision-r2-checkpoint`. Internet ON. GPU (T4). Should take well under an hour.
""")

code(r"""
import os, sys, subprocess, json, time, csv
from pathlib import Path
T_START = time.time()
def elapsed_h(): return (time.time() - T_START) / 3600
MODEL_ID = "microsoft/Phi-3.5-vision-instruct"
PROMPT_TEXT = "Transcribe the handwritten text in this image exactly as written, in reading order. Only output the transcription, nothing else."
LORA_R, LORA_ALPHA = 32, 64
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working")); OUT.mkdir(parents=True, exist_ok=True)
r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
assert r.returncode == 0 and r.stdout.strip(), "NO GPU visible -- refusing to run"
print("GPU:", r.stdout.strip(), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.44.2", "peft==0.13.2", "accelerate"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
import torch, numpy as np
from PIL import Image
import transformers, peft
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, "| peft", peft.__version__, flush=True)
assert torch.cuda.is_available(), "torch cannot see the GPU"
from transformers import AutoModelForCausalLM, AutoProcessor
DEV = "cuda"; AMP = True
""")

md("## Line folding (scripts/florence_fold.py, embedded verbatim)")

code(r"""
@@FOLD@@
""")

md("## Data: frozen split")

code(r"""
FROZEN_VAL_IDS = set(@@FROZEN@@)
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}
DATA_DIR = next(root for root, dirs, files in os.walk("/kaggle/input") if "Train.csv" in files)
IMAGE_DIR = f"{DATA_DIR}/images"
rows = [(r["ID"], r["Target"]) for r in csv.DictReader(open(f"{DATA_DIR}/Train.csv", encoding="utf-8-sig"))]
val_rows = sorted((i, t) for i, t in rows if i not in BAD_IDS and i in FROZEN_VAL_IDS)
assert len(val_rows) == 475, len(val_rows)
test_ids = [r["ID"] for r in csv.DictReader(open(f"{DATA_DIR}/Test.csv", encoding="utf-8-sig"))]
print("val", len(val_rows), "| test", len(test_ids), flush=True)

ADAPTER_DIR = next(Path(r) for r, d, f in os.walk("/kaggle/input") if "adapter_model.safetensors" in f)
print("adapter:", ADAPTER_DIR, flush=True)
""")

md("## Model + decode helpers")

code(r"""
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
def score_public(preds, refs):
    w = np.mean([lev(preds[i].split(), refs[i].split()) for i in refs]); c = np.mean([lev(list(preds[i]), list(refs[i])) for i in refs])
    return 0.5 * (1 - w / 12) + 0.5 * (1 - c / 55)
def cer(preds, refs): return sum(lev(list(preds[i]), list(refs[i])) for i in refs) / sum(len(refs[i]) for i in refs)

MSGS = [{"role": "user", "content": f"<|image_1|>\n{PROMPT_TEXT}"}]

class Lines(torch.utils.data.Dataset):
    def __init__(self, ids, proc):
        self.items, self.proc = ids, proc
        self.prompt_text = proc.tokenizer.apply_chat_template(MSGS, tokenize=False, add_generation_prompt=True)
    def __len__(self): return len(self.items)
    def __getitem__(self, k):
        i = self.items[k]
        im = Image.open(f"{IMAGE_DIR}/{i}.jpg").convert("RGB")
        canvas, K = fold_line(im, size=1024, jitter=0.0)
        enc = self.proc(self.prompt_text, [canvas], return_tensors="pt")
        return i, enc["input_ids"][0], enc["pixel_values"][0], enc["image_sizes"][0]

def make_loader(items, proc, bs):
    def collate(batch):
        ids = [b[0] for b in batch]; px = torch.stack([b[2] for b in batch]); sizes = torch.stack([b[3] for b in batch])
        L = max(b[1].shape[0] for b in batch)
        inp = torch.full((len(batch), L), proc.tokenizer.pad_token_id, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
        for r, b in enumerate(batch):
            n = b[1].shape[0]; inp[r, L - n:] = b[1]; att[r, L - n:] = 1
        return ids, inp, att, px, sizes
    return torch.utils.data.DataLoader(Lines(items, proc), batch_size=bs, shuffle=False, collate_fn=collate, num_workers=2)

proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, num_crops=4)
if proc.tokenizer.pad_token_id is None: proc.tokenizer.pad_token = proc.tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, torch_dtype=torch.float16, _attn_implementation="eager")
names = sorted({n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in
                {"qkv_proj", "o_proj", "gate_up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"}})
model = peft.get_peft_model(model, peft.LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, target_modules=names, bias="none"))
from safetensors.torch import load_file
from peft import set_peft_model_state_dict
sd = load_file(str(ADAPTER_DIR / "adapter_model.safetensors"))
print("loaded adapter:", set_peft_model_state_dict(model, sd).unexpected_keys[:3], flush=True)
model.to(DEV); model.eval()

@torch.no_grad()
def decode(items, bs=4, tag=None, out_csv=None):
    preds = {}; t0 = time.time()
    for n, (ids, inp, att, px, sizes) in enumerate(make_loader(items, proc, bs)):
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            gen = model.generate(input_ids=inp.to(DEV), attention_mask=att.to(DEV), pixel_values=px.to(DEV), image_sizes=sizes.to(DEV),
                                  eos_token_id=proc.tokenizer.eos_token_id, max_new_tokens=200, do_sample=False,
                                  repetition_penalty=1.3)   # guards against degenerate repeated-token loops (found live: "& & & & ..." x96) --
                                  # NOT no_repeat_ngram_size: that logits processor triggered a CUDA device-side assert with this model's custom
                                  # cache handling (same fragility family as the earlier DynamicCache incompatibility); repetition_penalty is a
                                  # plain per-token logit scaling with no special indexing over generation history, so it doesn't hit that path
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

md("## Decode: val (475) then test (1374)")

code(r"""
refs = dict(val_rows)
vp = decode([i for i, _ in val_rows], tag="val", out_csv=OUT / "val_preds.csv")
print(f"VAL: CER {cer(vp, refs):.4f} | public-form score {score_public(vp, refs):.5f} ({len(vp)} lines) | {elapsed_h():.2f} h", flush=True)
tp = decode(test_ids, tag="test", out_csv=OUT / "test_preds.csv")
assert len(tp) == len(test_ids) and all(i in tp for i in test_ids)
json.dump({"model": MODEL_ID, "adapter_source": str(ADAPTER_DIR), "val_cer": cer(vp, refs), "val_score": score_public(vp, refs),
           "done": True, "total_h": elapsed_h()}, open(OUT / "run_config.json", "w"), indent=1)
print(f"DONE | test lines {len(tp)} | total elapsed {elapsed_h():.2f} h", flush=True)
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
for c in CELLS:
    if c["cell_type"] == "code":
        compile("".join(c["source"]), "cell", "exec")
d = ROOT / "notebooks" / "phi35vision_ft_r2_infer"; d.mkdir(parents=True, exist_ok=True)
(d / "phi35vision_ft_r2_infer.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": "modestesavadogomaths/barbados-phi35vision-r2-infer", "title": "Barbados Phi35vision R2 Infer", "code_file": "phi35vision_ft_r2_infer.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["modestesavadogomaths/barbados-htr-data", "modestesavadogomaths/barbados-phi35vision-r2-checkpoint"],
        "competition_sources": [], "kernel_sources": [], "machine_shape": "NvidiaTeslaT4"}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", d)
