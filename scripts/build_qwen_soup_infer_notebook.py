"""Genere notebooks/qwen_soup_infer/qwen_soup_infer.ipynb : INFERENCE SEULE (pas de
ré-entrainement) avec l'adaptateur LoRA fusionne ("model soup", rang 32) combinant a poids egal
les deux checkpoints Qwen fulldata les plus proches sur le leaderboard :
  record (7 epochs)         : public 0.903075
  StackMix natif v1 (8 ep)  : public 0.902799518

La fusion (scripts/merge_lora_soup.py) est une identite algebrique EXACTE (verifiee
numeriquement, erreur relative ~1.9e-07) -- pas une approximation. Ce notebook se contente de
charger l'adaptateur fusionne sur le modele de base et de decoder Test.csv -- aucun entrainement,
donc cout GPU minimal (~1.3h, la seule inference).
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
# Qwen2.5-VL-3B -- inference avec l'adaptateur LoRA fusionne ("model soup")

Charge l'adaptateur de rang 32 obtenu par fusion EXACTE (concatenation par blocs, pas
d'approximation) des deux meilleurs checkpoints fulldata : record (7ep, 0.903075) et StackMix
natif v1 (8ep, 0.902799518). Aucun entrainement dans ce notebook -- inference seule sur
Test.csv. Attache `barbados-htr-data`, `barbados-qwen-soup-record-stackmix1`.
""")

md("## Setup (torch preinstalle Kaggle)")

code("""
import subprocess, sys
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "torch==2.4.1", "torchvision==0.19.1", "--index-url", "https://download.pytorch.org/whl/cu118"],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "torch==2.4.1", "torchvision==0.19.1", "transformers>=4.49.0", "accelerate", "peft",
                "qwen-vl-utils[decord]"], check=True)
""")

code("""
import os, json, time
import numpy as np
import pandas as pd
import torch
from PIL import Image

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MAX_PIXELS = 1024 * 768
MIN_PIXELS = 256 * 28
NUM_BEAMS = 4
LENGTH_PENALTY = 0.8
MAX_NEW_TOKENS = 160

print("torch:", torch.__version__, " arch list:", torch.cuda.get_arch_list())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc}")
    _t = torch.randn(4, 4, device=DEVICE, dtype=torch.float16)
    _ = (_t @ _t).sum().item()
    print("CUDA kernel smoke test OK")
import torchvision
print("torchvision:", torchvision.__version__, "import OK")
import importlib.util
assert importlib.util.find_spec("torchao") is None, "torchao encore installe"
print("device:", DEVICE)
""")

md("## Chargement du modele + adaptateur fusionne (rang 32)")

code("""
CKPT_DIR = find_dir_with("adapter_config.json")
print("Adaptateur fusionne :", CKPT_DIR)
_cfg = json.load(open(os.path.join(CKPT_DIR, "adapter_config.json")))
assert _cfg["r"] == 32 and _cfg["lora_alpha"] == 32, f"config inattendue : {_cfg}"
print(f"r={_cfg['r']}  alpha={_cfg['lora_alpha']}  (scaling={_cfg['lora_alpha']/_cfg['r']:.2f}) -- OK, adaptateur fusionne confirme")

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map=None, attn_implementation="sdpa",
).to(DEVICE)
model.config.use_cache = True

model = PeftModel.from_pretrained(model, CKPT_DIR, is_trainable=False)
model.eval()
print("Adaptateur fusionne charge et applique au modele de base.")
""")

md("## Fonctions de generation (memes parametres que tous les rounds Qwen)")

code("""
from qwen_vl_utils import process_vision_info
import cv2

PROMPT = ("Transcribe this handwritten historical document line exactly as written, preserving "
          "original spelling and any markup symbols (^ _ | ~). Output only the transcription, "
          "nothing else.")

def load_rgb(image_id):
    img = cv2.imread(f"{IMAGE_DIR}/{image_id}.jpg", cv2.IMREAD_GRAYSCALE)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return Image.fromarray(img).convert("RGB")

def build_messages(image):
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]

@torch.no_grad()
def generate_text(image_id):
    image = load_rgb(image_id)
    messages = build_messages(image)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    enc = processor(text=[text], images=image_inputs, return_tensors="pt").to(DEVICE)
    out_ids = model.generate(
        **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=NUM_BEAMS,
        length_penalty=LENGTH_PENALTY, no_repeat_ngram_size=6,
    )
    trimmed = out_ids[0][enc["input_ids"].shape[1]:]
    return processor.decode(trimmed, skip_special_tokens=True).strip()
""")

md("## Smoke-test (3 exemples) avant d'engager l'inference complete")

code("""
smoke_df = pd.read_csv(f"{DATA_DIR}/Train.csv").head(3)
smoke_df.columns = [c.strip().lstrip("\\ufeff") for c in smoke_df.columns]
t0 = time.time()
for row in smoke_df.itertuples():
    pred = generate_text(row.ID)
    print(f"  {row.ID}  pred={pred[:60]!r}  cible={str(row.Target)[:60]!r}")
print(f"smoke-test OK ({time.time()-t0:.0f}s pour 3 exemples)")
""")

md("## Inference sur Test.csv -> submission.csv")

code("""
test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]

all_ids, all_preds = [], []
t0 = time.time()
for i, row in enumerate(test_df.itertuples()):
    pred = generate_text(row.ID)
    all_ids.append(row.ID); all_preds.append(pred)
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(test_df)}  ({time.time()-t0:.0f}s)")

sub = pd.DataFrame({"ID": all_ids, "Target": all_preds})
sample_sub = pd.read_csv(f"{DATA_DIR}/SampleSubmission.csv")
sub = sample_sub[["ID"]].merge(sub, on="ID", how="left")
sub["Target"] = sub["Target"].fillna("")
sub.to_csv(f"{OUT_DIR}/submission.csv", index=False)
print(sub.shape, "rows written")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen_soup_infer" / "qwen_soup_infer.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
