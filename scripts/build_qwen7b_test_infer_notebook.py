"""Genere notebooks/qwen7b_test_infer/qwen7b_test_infer.ipynb : decode le VRAI test set (1374
lignes) avec le checkpoint Qwen2.5-VL-7B entraine (round 1, 2 epochs, quick_val_CER 0.0737,
validation officielle sur 475 lignes : final=0.1411). Inference seule, aucun entrainement --
beaucoup plus leger qu'un round de fine-tuning (pas de forward+backward, juste generate()).

Contexte : ce checkpoint est PIRE que le Qwen 3B de production sur la validation officielle
(0.1411 vs 0.1128), mais seulement apres 2 epochs de son tout premier round (le 3B a atteint son
score apres plusieurs rounds cumules) -- verdict inconclusif, pas un echec confirme (voir
STRATEGY.md). L'utilisateur souhaite une soumission basee sur ce checkpoint malgre ce chiffre
intermediaire, pour avoir une lecture leaderboard reelle -- meme logique deja appliquee cette
session (TRIDIS, Qwen-pseudolabel) : le hold-out interne est bruite, le leaderboard est la
verite la plus proche qu'on ait, et un signal aussi net que -14% relatif entre les deux dernieres
epochs justifie de verifier plutot que de rejeter sur la seule mesure interne.

Reutilise la meme architecture/quantification que le round d'entrainement (4-bit NF4 + double
quant, LoRA charge par-dessus) et le meme torch preinstalle Kaggle (pas de retrogradation).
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
# Qwen2.5-VL-7B -- inference sur le vrai test set (1374 lignes)

Decode le test set avec le checkpoint 7B round-1 (2 epochs, val officiel final=0.1411).
Inference seule (pas d'entrainement) -- beaucoup plus rapide qu'un round de fine-tuning.
Attache `barbados-htr-data`, `barbados-qwen7b-round1-checkpoint`.
""")

md("## Setup (torch preinstalle Kaggle, comme le round d'entrainement)")

code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.49.0", "accelerate", "peft",
                "bitsandbytes>=0.43.0", "qwen-vl-utils[decord]"], check=True)
""")

code("""
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MAX_PIXELS = 1024 * 768
MIN_PIXELS = 256 * 28
NUM_BEAMS = 4
LENGTH_PENALTY = 0.8
MAX_NEW_TOKENS = 160

print("torch:", torch.__version__, " arch list:", torch.cuda.get_arch_list())
_tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
assert _tv >= (2, 3), f"torch {torch.__version__} < 2.3 -- set_submodule indisponible"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert torch.cuda.is_available(), "GPU requis"
cc = torch.cuda.get_device_capability()
sm = f"sm_{cc[0]}{cc[1]}"
print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc} ({sm})")
assert sm in torch.cuda.get_arch_list(), f"pas de kernels compiles pour {sm}"
print(f"VRAM totale : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} Go")
""")

md("## Chargement quantifie 4-bit NF4 + adaptateur LoRA entraine")

code("""
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel

CKPT_DIR = find_dir_with("adapter_config.json")
print("Checkpoint 7B round-1 :", CKPT_DIR)

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map={"": 0}, attn_implementation="sdpa",
)
model.config.use_cache = True  # inference seule -- pas de gradient checkpointing necessaire

model = PeftModel.from_pretrained(model, CKPT_DIR, is_trainable=False)
model.eval()
print(f"VRAM apres chargement : {torch.cuda.memory_allocated()/1e9:.2f} Go")
""")

md("## Generation (identique au round d'entrainement)")

code("""
from qwen_vl_utils import process_vision_info

PROMPT = ("Transcribe this handwritten historical document line exactly as written, preserving "
          "original spelling and any markup symbols (^ _ | ~). Output only the transcription, "
          "nothing else.")

import cv2

def load_rgb(image_id):
    img = cv2.imread(f"{IMAGE_DIR}/{image_id}.jpg", cv2.IMREAD_GRAYSCALE)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return Image.fromarray(img).convert("RGB")

def build_messages(image, target_text=None):
    user_msg = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}
    if target_text is None:
        return [user_msg]
    return [user_msg, {"role": "assistant", "content": target_text}]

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

md("## Smoke-test (5 exemples) avant le decodage complet")

code("""
test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]
print("test :", len(test_df))

t0 = time.time()
for _, row in test_df.head(5).iterrows():
    pred = generate_text(row.ID)
    print(f"  {row.ID} : {pred!r}")
print(f"5 exemples en {time.time()-t0:.0f}s")
""")

md("## Decodage complet du test set -> submission.csv")

code("""
all_ids, all_preds = [], []
t0 = time.time()
for i, row in enumerate(test_df.itertuples()):
    pred = generate_text(row.ID)
    all_ids.append(row.ID); all_preds.append(pred)
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(test_df)}  ({(time.time()-t0)/60:.1f}min)", flush=True)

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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen7b_test_infer" / "qwen7b_test_infer.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
