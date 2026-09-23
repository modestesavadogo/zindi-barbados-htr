"""Genere notebooks/tridis_test_infer/tridis_test_infer.ipynb : decode le VRAI test set (1374
lignes) avec le checkpoint TRIDIS entraine et deja recupere (15 epochs, final=0.1381 sur le val
fige), pour construire une soumission vote5 (3 CRNN + Qwen + TRIDIS) et obtenir un signal
leaderboard reel.

Contexte : TRIDIS seul (+vote5) a donne le signal le plus prometteur des interventions testees
cette session (P(TRIDIS correct|Qwen faux)=10.3%, gain apparent +2.78% sur hold-out) mais restait
NON significatif en interne (IC95% [-0.0058,+0.0118], P=0.273). Vu le bruit inherent a notre val
fige (475 lignes, hold-out encore plus petit ~237), un vrai test sur le leaderboard public (qui
couvre une fraction du VRAI test, ~1374 lignes) apporte un signal independant de notre mesure
interne -- pas une garantie de gain, mais une lecture supplementaire avant de se prononcer
definitivement.

Reutilise TEL QUEL la methode de reconstruction manuelle de l'architecture (deja eprouvee dans
notebooks/tridis_recover, qui a corrige le bug du chargement generique pour le vocabulaire
personnalise de TRIDIS) -- inference seule, aucun entrainement.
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
# TRIDIS -- inference sur le vrai test set (1374 lignes)

Decode le test set avec le checkpoint TRIDIS deja entraine et valide (final=0.1381 sur le val
fige). Inference seule, aucun entrainement. Produit tridis_test_preds.csv pour construire une
soumission vote5 candidate.
""")

md("## Setup (T4)")

code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.49.0", "accelerate", "huggingface_hub"], check=True)
""")

code("""
import os, time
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

print("torch:", torch.__version__, " arch list:", torch.cuda.get_arch_list())
_tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
assert _tv >= (2, 6), f"torch {torch.__version__} < 2.6"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    sm = f"sm_{cc[0]}{cc[1]}"
    print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc} ({sm})")
    assert sm in torch.cuda.get_arch_list(), f"pas de kernels compiles pour {sm}"
print("device:", DEVICE)
""")

code("""
test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]
print("test :", len(test_df))

CKPT_DIR = find_dir_with("model.safetensors")
print("checkpoint TRIDIS entraine :", CKPT_DIR)
""")

md("## Reconstruction MANUELLE de l'architecture (methode deja eprouvee, PAS from_pretrained generique)")

code("""
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from safetensors.torch import load_file

processor = TrOCRProcessor.from_pretrained(CKPT_DIR)
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten")

model.config.decoder.vocab_size = processor.tokenizer.vocab_size
model.config.vocab_size = model.config.decoder.vocab_size
model.decoder.output_projection = nn.Linear(1024, processor.tokenizer.vocab_size)
model.decoder.embed_tokens = nn.Embedding(processor.tokenizer.vocab_size, 1024, padding_idx=1)

state_dict = load_file(f"{CKPT_DIR}/model.safetensors")
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.generation_config.max_length = 64
model.generation_config.early_stopping = True
model.generation_config.no_repeat_ngram_size = 3
model.generation_config.num_beams = 4
print("checkpoint TRIDIS entraine recharge avec succes (methode manuelle)")
""")

md("## Smoke-test (5 exemples)")

code("""
with torch.no_grad():
    for _, row in test_df.head(5).iterrows():
        image = Image.open(f"{IMAGE_DIR}/{row.ID}.jpg").convert("RGB")
        pv = processor(images=image, return_tensors="pt").pixel_values.to(DEVICE)
        pred = processor.batch_decode(model.generate(pv), skip_special_tokens=True)[0].strip()
        print(f"  {row.ID} : pred={pred!r}")
""")

md("## Decodage complet du test set (1374 lignes)")

code("""
test_preds = []
t0 = time.time()
with torch.no_grad():
    for i, row in enumerate(test_df.itertuples()):
        image = Image.open(f"{IMAGE_DIR}/{row.ID}.jpg").convert("RGB")
        pv = processor(images=image, return_tensors="pt").pixel_values.to(DEVICE)
        pred = processor.batch_decode(model.generate(pv), skip_special_tokens=True)[0].strip()
        test_preds.append((row.ID, pred))
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(test_df)}  ({(time.time()-t0)/60:.1f}min)", flush=True)

pd.DataFrame(test_preds, columns=["ID", "Target"]).to_csv("/kaggle/working/tridis_test_preds.csv", index=False)
print(f"\\necrit tridis_test_preds.csv ({len(test_preds)} lignes, {(time.time()-t0)/60:.1f}min)")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "tridis_test_infer" / "tridis_test_infer.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
