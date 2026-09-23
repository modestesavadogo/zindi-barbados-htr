"""Generates notebooks/qwen_grpo_eval/qwen_grpo_eval.ipynb : validation COMPLETE (475 echantillons,
pas les 150 de QUICK_VAL_N) de l'adaptateur "policy" produit par le premier round GRPO.

Pur inference -- pas de mecanique GRPO ici (pas de "reference", pas d'avantage de groupe, pas de
gradient) : juste charger l'adaptateur entraine et decoder, comme n'importe quel autre round Qwen
cette session, pour rester directement comparable (meme protocole beam=4, meme split fige) et
pour pouvoir integrer les predictions dans le vote existant via qwen_val_preds.csv.

Motivation : le round GRPO (40 exemples, 5 pas d'optimiseur, T4) a montre un premier signal
positif MAIS mesure sur seulement 150 echantillons via QUICK_VAL_N pendant le kernel
d'entrainement -- bien plus bruite que la reference round-6 (475 echantillons). Avant de
chainer un round supplementaire ou de conclure quoi que ce soit, mesurer sur le MEME
sous-ensemble complet que toutes les autres comparaisons de cette session.
"""
import json
from pathlib import Path

from frozen_val_ids import FROZEN_VAL_IDS

CELLS = []


def code(src: str):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                   "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


def md(src: str):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


md("""
# Evaluation complete (475 ech.) de l'adaptateur GRPO round-1

Attache `barbados-htr-data` et le dataset du checkpoint "policy" issu du round GRPO (upload
separe, cf. STRATEGY.md). Pas de reference/avantage/gradient ici -- pure inference, comme les
autres notebooks d'inference Qwen de cette session.
""")

md("## GPU compat fix (identique a la production)")

code("""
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
import os, time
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
MAX_PIXELS = 768 * 512   # meme budget que le round GRPO qui a produit ce checkpoint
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

code(f"""
FROZEN_VAL_IDS = {FROZEN_VAL_IDS!r}
""")

code("""
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}
train_full = pd.read_csv(f"{DATA_DIR}/Train.csv")
train_full.columns = [c.strip().lstrip("\\ufeff") for c in train_full.columns]
train_full = train_full[~train_full.ID.isin(BAD_IDS)]
val_df = train_full[train_full.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
print("val (echantillon COMPLET, pas QUICK_VAL_N) :", len(val_df))

# Le checkpoint GRPO est identifie par grpo_policy_meta.json (ecrit UNIQUEMENT par le notebook
# d'entrainement GRPO) -- pas d'ambiguite avec le checkpoint round-6 (marque training_meta.json).
POLICY_CKPT = find_dir_with_all(["adapter_config.json", "grpo_policy_meta.json"])
if POLICY_CKPT is None:
    raise FileNotFoundError("checkpoint policy GRPO introuvable -- verifier le dataset attache "
                             "(doit contenir grpo_policy_meta.json a cote d'adapter_config.json)")
print("checkpoint policy GRPO :", POLICY_CKPT)
import json as _json
print("meta :", _json.load(open(f"{POLICY_CKPT}/grpo_policy_meta.json")))
""")

md("## Modele + adaptateur policy (simple, pas de reference/dual-adapter -- pure inference)")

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
print("adaptateur policy GRPO charge, mode eval, use_cache actif")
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
''')

md("## Validation COMPLETE (475 echantillons), meme protocole que toutes les comparaisons de cette session")

code("""
val_preds, char_ed, char_len, word_ed, word_len = [], 0, 0, 0, 0
t0 = time.time()
for i, row in enumerate(val_df.itertuples()):
    pred = generate_text_beam(row.ID)
    ref = str(row.Target)
    val_preds.append((row.ID, pred))
    char_ed += edit_distance(list(pred), list(ref)); char_len += max(len(ref), 1)
    word_ed += edit_distance(pred.split(), ref.split()); word_len += max(len(ref.split()), 1)
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(val_df)}  ({time.time()-t0:.0f}s)", flush=True)

cer_w = char_ed / char_len
wer_w = word_ed / word_len
final = 0.5 * cer_w + 0.5 * wer_w
print(f"\\npolicy GRPO round-1 (beam, {len(val_df)} ech. COMPLETS)  CER {cer_w:.4f}  WER {wer_w:.4f}  final {final:.4f}")
print("reference round-6 SFT (meme protocole, 475 ech.) : CER 0.0546  WER 0.1710  final 0.1128")
print(f"delta : {(final-0.1128)/0.1128*100:+.1f}%")

pd.DataFrame(val_preds, columns=["ID", "Target"]).to_csv("/kaggle/working/qwen_val_preds.csv", index=False)
print("ecrit : /kaggle/working/qwen_val_preds.csv")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen_grpo_eval" / "qwen_grpo_eval.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
