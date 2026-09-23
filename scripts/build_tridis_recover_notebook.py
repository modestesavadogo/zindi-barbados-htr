"""Generates notebooks/tridis_recover/tridis_recover.ipynb : recupere la validation finale du
checkpoint TRIDIS DEJA ENTRAINE (15 epochs completes, meilleur epoch 13, final=0.1381 mesure
pendant l'entrainement) apres l'echec de la derniere cellule du notebook de fine-tuning.

Cause de l'echec original : `VisionEncoderDecoderModel.from_pretrained(checkpoint_dir)`
generique ne sait pas reconstruire l'architecture a vocabulaire personnalise de TRIDIS
(8000 tokens, vs ~50265 pour trocr-large-handwritten de base) a partir du seul config.json --
`RuntimeError: mismatched shapes`. Corrige ici en reutilisant la MEME methode de reconstruction
manuelle (architecture de base + vocabulaire/projection remplaces + poids charges via
state_dict) deja eprouvee au chargement initial de TRIDIS, plutot que le from_pretrained
generique qui a echoue.

Ne re-entraine RIEN : charge directement le checkpoint deja entraine (uploade comme dataset
Kaggle depuis la copie locale recuperee malgre l'erreur de la derniere cellule), decode les 475
echantillons de validation, ecrit tridis_val_preds.csv.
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
# Recuperation de la validation TRIDIS (checkpoint deja entraine, 15 epochs)

Le fine-tuning a reussi (15 epochs, meilleur epoch 13 mesure a final=0.1381 pendant
l'entrainement) mais la derniere cellule a plante en essayant de recharger le checkpoint via
`from_pretrained` generique (incompatible avec le vocabulaire personnalise de TRIDIS). Ce
notebook recharge le MEME checkpoint deja entraine (attache comme dataset) via la methode de
reconstruction manuelle deja eprouvee, et termine juste la validation + l'ecriture des
predictions -- aucun re-entrainement.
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

code(f"""
FROZEN_VAL_IDS = {FROZEN_VAL_IDS!r}
""")

code("""
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}
train_full = pd.read_csv(f"{DATA_DIR}/Train.csv")
train_full.columns = [c.strip().lstrip("\\ufeff") for c in train_full.columns]
train_full = train_full[~train_full.ID.isin(BAD_IDS)]
val_df = train_full[train_full.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
print("val :", len(val_df))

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

CKPT_DIR = find_dir_with("model.safetensors")
print("checkpoint TRIDIS entraine :", CKPT_DIR)
""")

md("""
## Reconstruction MANUELLE de l'architecture (meme methode que le chargement initial de TRIDIS,
deja eprouvee) -- PAS from_pretrained generique (a echoue sur le vocabulaire personnalise).
""")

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

md("## Smoke-test rapide (5 exemples) avant la validation complete")

code("""
with torch.no_grad():
    for _, row in val_df.head(5).iterrows():
        image = Image.open(f"{IMAGE_DIR}/{row.ID}.jpg").convert("RGB")
        pv = processor(images=image, return_tensors="pt").pixel_values.to(DEVICE)
        pred = processor.batch_decode(model.generate(pv), skip_special_tokens=True)[0].strip()
        print(f"  {row.ID} : cible={str(row.Target)!r}  pred={pred!r}")
""")

md("## Validation complete (475 ech.) + ecriture des predictions")

code("""
val_preds = []
char_ed = char_len = word_ed = word_len = 0
t0 = time.time()
with torch.no_grad():
    for i, row in enumerate(val_df.itertuples()):
        image = Image.open(f"{IMAGE_DIR}/{row.ID}.jpg").convert("RGB")
        pv = processor(images=image, return_tensors="pt").pixel_values.to(DEVICE)
        pred = processor.batch_decode(model.generate(pv), skip_special_tokens=True)[0].strip()
        val_preds.append((row.ID, pred))
        ref = str(row.Target)
        char_ed += edit_distance(list(pred), list(ref)); char_len += max(len(ref), 1)
        word_ed += edit_distance(pred.split(), ref.split()); word_len += max(len(ref.split()), 1)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(val_df)}  ({(time.time()-t0)/60:.1f}min)", flush=True)

c, w = char_ed / char_len, word_ed / word_len
final = 0.5 * c + 0.5 * w
print(f"\\nTRIDIS fine-tune (checkpoint recupere) -- validation complete (475 ech.) :")
print(f"  CER {c:.4f}  WER {w:.4f}  final {final:.4f}")
print(f"pour reference : TRIDIS zero-shot 0.4083 | TrOCR fine-tune 0.1351 | Qwen round-6 0.1128 | vote4 (prod) ~0.1017")

pd.DataFrame(val_preds, columns=["ID", "Target"]).to_csv("/kaggle/working/tridis_val_preds.csv", index=False)
print("ecrit tridis_val_preds.csv")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "tridis_recover" / "tridis_recover.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
