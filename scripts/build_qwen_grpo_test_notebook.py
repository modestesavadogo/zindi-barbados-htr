"""Generates notebooks/qwen_grpo_test/qwen_grpo_test.ipynb : decode Test.csv (1374 lignes) avec
le checkpoint GRPO round-2 (2557 exemples, 319 pas), meme protocole beam=4 que la production,
pour produire une soumission autonome Qwen-GRPO -- demandee explicitement malgre le resultat
NEGATIF observe en validation (+0.9% pire que le round-6 sur les 475 ech. complets), pour voir
ce que dit le leaderboard public (echantillon different, ~20-30% du test).

Reutilise integralement le code deja valide (chargement modele+adaptateur unique, load_rgb,
generate_text_beam) -- structure identique a qwen_grpo_eval, cible Test.csv au lieu de val_df.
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
# Decodage Test.csv avec le checkpoint GRPO round-2 -> soumission autonome

Attache `barbados-htr-data` et `barbados-htr-qwen-grpo-policy-round2`. Meme protocole beam=4
que toutes les soumissions Qwen de cette session, pour rester directement comparable.
""")

md("## GPU compat fix + correctif fragmentation memoire")

code("""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import subprocess, sys
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "torch==2.4.1", "torchvision==0.19.1", "--index-url", "https://download.pytorch.org/whl/cu118"],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "torch==2.4.1", "torchvision==0.19.1", "transformers>=4.49.0", "accelerate",
                "peft>=0.20.0", "qwen-vl-utils[decord]"], check=True)
""")

code("""
import time
import numpy as np
import pandas as pd
import torch
from PIL import Image

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

def find_dir_with_all(filenames):
    for root, dirs, files in os.walk("/kaggle/input"):
        if all(f in files for f in filenames):
            return root
    return None

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MAX_PIXELS = 768 * 512
MIN_PIXELS = 256 * 28
MAX_NEW_TOKENS = 160
NUM_BEAMS = 4
LENGTH_PENALTY = 0.8

print("torch:", torch.__version__, " arch list:", torch.cuda.get_arch_list())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    sm = f"sm_{cc[0]}{cc[1]}"
    print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc} ({sm})")
    assert sm in torch.cuda.get_arch_list(), f"pas de kernels compiles pour {sm}"
    _t = torch.randn(4, 4, device=DEVICE, dtype=torch.float16)
    _ = (_t @ _t).sum().item()
    print("CUDA kernel smoke test OK")
import torchvision
print("torchvision:", torchvision.__version__, "import OK")
import importlib.util
assert importlib.util.find_spec("torchao") is None, "torchao encore installe"
print("device:", DEVICE)
""")

code("""
test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]
print("test :", len(test_df))

POLICY_CKPT = find_dir_with_all(["adapter_config.json", "grpo_policy_meta.json"])
if POLICY_CKPT is None:
    raise FileNotFoundError("checkpoint policy GRPO introuvable")
print("checkpoint policy GRPO round-2 :", POLICY_CKPT)
import json as _json
print("meta :", _json.load(open(f"{POLICY_CKPT}/grpo_policy_meta.json")))
""")

md("## Modele + adaptateur policy (simple, pure inference)")

code("""
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map=None, attn_implementation="sdpa",
).to(DEVICE)
model = PeftModel.from_pretrained(model, POLICY_CKPT, is_trainable=False)
model.eval()
model.config.use_cache = True
print("adaptateur policy GRPO round-2 charge, mode eval")
""")

md("## Chargement image + prompt (identique a la production)")

code('''
import cv2
from qwen_vl_utils import process_vision_info

PROMPT = ("Transcribe this handwritten historical document line exactly as written, preserving "
          "original spelling and any markup symbols (^ _ | ~). Output only the transcription, "
          "nothing else.")

def load_rgb(image_id):
    img = cv2.imread(f"{IMAGE_DIR}/{image_id}.jpg", cv2.IMREAD_GRAYSCALE)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return Image.fromarray(img).convert("RGB")

def build_messages(image):
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]

PAD_ID = processor.tokenizer.pad_token_id

@torch.no_grad()
def generate_text_beam(image_id):
    image = load_rgb(image_id)
    messages = build_messages(image)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    enc = processor(text=[text], images=image_inputs, return_tensors="pt").to(DEVICE)
    out_ids = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                              num_beams=NUM_BEAMS, length_penalty=LENGTH_PENALTY,
                              no_repeat_ngram_size=6, pad_token_id=PAD_ID)
    return processor.decode(out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
''')

md("## Decodage complet de Test.csv (1374 lignes) -> submission.csv")

code("""
preds = {}
t0 = time.time()
n_skipped = 0
for i, row in enumerate(test_df.itertuples()):
    try:
        preds[row.ID] = generate_text_beam(row.ID)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        n_skipped += 1
        preds[row.ID] = ""  # ne doit jamais arriver avec MAX_PIXELS=768*512 deja valide, mais
                             # une case vide reste preferable a un plantage total du kernel
        print(f"  [OOM, ligne vide] {row.ID}")
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(test_df)} (ignores: {n_skipped})  ({(time.time()-t0)/60:.1f}min)", flush=True)

sub = test_df[["ID"]].copy()
sub["Target"] = sub.ID.map(preds).fillna("")
sub.to_csv("/kaggle/working/submission.csv", index=False)
print(f"\\necrit submission.csv : {len(sub)} lignes, {n_skipped} ignorees, "
      f"{(time.time()-t0)/60:.1f} min")
print(f"longueur moyenne des transcriptions : {sub.Target.str.len().mean():.1f}")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen_grpo_test" / "qwen_grpo_test.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
