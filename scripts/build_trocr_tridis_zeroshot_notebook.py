"""Generates notebooks/trocr_tridis_zeroshot/trocr_tridis_zeroshot.ipynb : compare EN ZERO-SHOT
(aucun fine-tuning) microsoft/trocr-large-handwritten et magistermilitum/tridis_v2_HTR_historical_manuscripts
sur les 475 echantillons de validation figee, avant d'investir du GPU dans le fine-tuning de
l'un ou l'autre.

Contexte : un second avis (autre LLM) a recommande TRIDIS plutot que TrOCR simple, au motif que
TRIDIS est deja adapte aux manuscrits historiques. Verification faite (fiche HuggingFace) :
TRIDIS est entraine sur du LATIN MEDIEVAL, ANCIEN FRANCAIS, ANCIEN ESPAGNOL (scripts Textualis/
Cursiva, 11e-16e s.) -- PAS de l'anglais, PAS le 17e-18e siecle. C'est un decalage de langue ET
de periode, pas juste "manuscrit historique en general". A l'inverse, TrOCR-large-handwritten
(IAM) est en anglais mais periode/style differents. Aucun des deux n'est un match parfait --
d'ou ce test empirique plutot que de trancher sur une intuition.

Chaque modele est utilise selon SA PROPRE configuration documentee (celle de sa fiche
HuggingFace) plutot qu'un protocole de decodage unifie invente ici -- TRIDIS specifie
explicitement num_beams=3, length_penalty=2.0, no_repeat_ngram_size=3, max_length=160 comme
faisant partie de sa configuration recommandee ; TrOCR seul est utilise avec sa config par
defaut. Le chargement de TRIDIS suit EXACTEMENT le code de sa fiche (architecture TrOCR-large
de base, vocabulaire/projection de sortie remplaces par ceux du tokenizer TRIDIS, poids TRIDIS
charges par dessus via state_dict) -- pas de reconstruction improvisee.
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
# TrOCR-large-handwritten vs TRIDIS v2 -- comparaison ZERO-SHOT (aucun fine-tuning)

Sur les 475 echantillons de validation figee, meme protocole d'evaluation (CER/WER
micro-moyennes) que tout le reste de la session. Chaque modele decode avec SA PROPRE
configuration documentee. Objectif : savoir lequel transfere le mieux vers notre tache AVANT
d'investir du GPU en fine-tuning -- pas une conclusion definitive, juste un point de depart
informe plutot qu'un choix par intuition.
""")

md("""
## Setup (T4) -- PAS de contournement Pascal ici

Les notebooks Qwen de cette session retombaient sur `torch==2.4.1+cu118` parce que Kaggle
assigne parfois un P100 (Pascal, sm_60) dont le support a ete abandonne par les builds torch
recents. Ce notebook est fixe sur T4 (`machine_shape` dans les metadonnees) -- sm_75 est bien
supporte par le stock torch de Kaggle, aucune raison de retomber sur cet ancien pin. Premiere
tentative (copie-collee ce pin sans reflechir) a d'ailleurs echoue : `trocr-large-handwritten`
distribue ses poids en `.bin` (pickle), que `transformers` recent refuse de charger tant que
torch < 2.6 (CVE-2025-32434) -- torch==2.4.1 tombait pile sous ce seuil.
""")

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
# trocr-large-handwritten distribue ses poids en .bin (pickle) -- transformers recent refuse de
# les charger tant que torch < 2.6 (CVE-2025-32434). Echouer vite et clairement plutot que de
# laisser un from_pretrained() planter loin dans la pile d'appels si jamais Kaggle change son
# stock torch par defaut.
_tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
assert _tv >= (2, 6), f"torch {torch.__version__} < 2.6 : le chargement de trocr-large-handwritten (.bin) echouera"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    sm = f"sm_{cc[0]}{cc[1]}"
    print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc} ({sm})")
    assert sm in torch.cuda.get_arch_list(), f"pas de kernels compiles pour {sm}"
    _t = torch.randn(4, 4, device=DEVICE, dtype=torch.float16)
    _ = (_t @ _t).sum().item()
    print("CUDA kernel smoke test OK")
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
print("val (echantillon COMPLET, meme split fige que tout le reste de la session) :", len(val_df))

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

def score_all(preds_by_id):
    char_ed = char_len = word_ed = word_len = 0
    for _, row in val_df.iterrows():
        pred = preds_by_id.get(row.ID, "")
        ref = str(row.Target)
        char_ed += edit_distance(list(pred), list(ref)); char_len += max(len(ref), 1)
        word_ed += edit_distance(pred.split(), ref.split()); word_len += max(len(ref.split()), 1)
    c, w = char_ed / char_len, word_ed / word_len
    return c, w, 0.5 * c + 0.5 * w
""")

md("""
## Modele 1 : TrOCR-large-handwritten SEUL (pas TRIDIS) -- usage standard documente
(https://huggingface.co/microsoft/trocr-large-handwritten), config de generation par defaut.
""")

code("""
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

t0 = time.time()
trocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
trocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten").to(DEVICE)
trocr_model.eval()
print(f"TrOCR charge en {time.time()-t0:.0f}s")

@torch.no_grad()
def trocr_predict(image_id):
    image = Image.open(f"{IMAGE_DIR}/{image_id}.jpg").convert("RGB")
    pixel_values = trocr_processor(images=image, return_tensors="pt").pixel_values.to(DEVICE)
    generated_ids = trocr_model.generate(pixel_values, max_length=160)
    return trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

trocr_preds = {}
t0 = time.time()
for i, row in enumerate(val_df.itertuples()):
    trocr_preds[row.ID] = trocr_predict(row.ID)
    if (i + 1) % 100 == 0:
        print(f"  TrOCR {i+1}/{len(val_df)}  ({(time.time()-t0)/60:.1f}min)", flush=True)

c, w, final = score_all(trocr_preds)
print(f"\\nTrOCR-large-handwritten (zero-shot) : CER {c:.4f}  WER {w:.4f}  final {final:.4f}")
print(f"pour reference, Qwen round-6 (fine-tune) : final 0.1128 | vote4 (production) : final ~0.1017")

del trocr_model
torch.cuda.empty_cache()
""")

md("""
## Modele 2 : TRIDIS v2 -- chargement EXACT selon la fiche du modele (architecture TrOCR-large
de base + vocabulaire/projection de sortie remplaces par ceux de TRIDIS + poids TRIDIS charges
par dessus), config de generation documentee (num_beams=3, length_penalty=2.0, max_length=160).
""")

code("""
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

tridis_dir = snapshot_download("magistermilitum/tridis_v2_HTR_historical_manuscripts")
print("TRIDIS telecharge dans :", tridis_dir)

tridis_processor = TrOCRProcessor.from_pretrained(tridis_dir)
tridis_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten")

# Remplacement du vocabulaire/projection -- EXACTEMENT le code de la fiche du modele, pas une
# reconstruction improvisee (TRIDIS utilise un tokenizer etendu pour le latin/francais/espagnol
# medievaux, different du tokenizer anglais standard de TrOCR).
tridis_model.config.decoder.vocab_size = tridis_processor.tokenizer.vocab_size
tridis_model.config.vocab_size = tridis_model.config.decoder.vocab_size
tridis_model.decoder.output_projection = nn.Linear(1024, tridis_processor.tokenizer.vocab_size)
tridis_model.decoder.embed_tokens = nn.Embedding(tridis_processor.tokenizer.vocab_size, 1024, padding_idx=1)

tridis_model.config.eos_token_id = tridis_processor.tokenizer.sep_token_id
# Les 5 parametres suivants controlent la STRATEGIE de generation (pas l'identite du modele) --
# la fiche du modele les pose sur `model.config` (ancien style), mais la version de transformers
# installee ici refuse desormais ce style et exige `model.generation_config` a la place (voir
# https://huggingface.co/docs/transformers/generation_strategies). Meme valeurs, nouvel endroit.
tridis_model.generation_config.max_length = 160
tridis_model.generation_config.early_stopping = True
tridis_model.generation_config.no_repeat_ngram_size = 3
tridis_model.generation_config.length_penalty = 2.0
tridis_model.generation_config.num_beams = 3

state_dict = load_file(f"{tridis_dir}/model.safetensors")
tridis_model.load_state_dict(state_dict)
tridis_model.to(DEVICE)
tridis_model.eval()
print("TRIDIS v2 charge et pret")

@torch.no_grad()
def tridis_predict(image_id):
    image = Image.open(f"{IMAGE_DIR}/{image_id}.jpg").convert("RGB")
    pixel_values = tridis_processor(images=image, return_tensors="pt").pixel_values.to(DEVICE)
    generated_ids = tridis_model.generate(pixel_values)
    return tridis_processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

tridis_preds = {}
t0 = time.time()
for i, row in enumerate(val_df.itertuples()):
    tridis_preds[row.ID] = tridis_predict(row.ID)
    if (i + 1) % 100 == 0:
        print(f"  TRIDIS {i+1}/{len(val_df)}  ({(time.time()-t0)/60:.1f}min)", flush=True)

c, w, final = score_all(tridis_preds)
print(f"\\nTRIDIS v2 (zero-shot) : CER {c:.4f}  WER {w:.4f}  final {final:.4f}")
""")

md("## Resume comparatif + echantillon d'inspection visuelle (texte)")

code("""
pd.DataFrame([{"ID": i, "target": str(val_df.set_index('ID').loc[i, 'Target']),
               "trocr": trocr_preds.get(i, ""), "tridis": tridis_preds.get(i, "")}
              for i in list(val_df.ID)[:10]]).to_csv("/kaggle/working/sample_comparison.csv", index=False)

pd.DataFrame({"ID": list(trocr_preds), "Target": list(trocr_preds.values())}).to_csv(
    "/kaggle/working/trocr_val_preds.csv", index=False)
pd.DataFrame({"ID": list(tridis_preds), "Target": list(tridis_preds.values())}).to_csv(
    "/kaggle/working/tridis_val_preds.csv", index=False)

print("=== RESUME ===")
c1, w1, f1 = score_all(trocr_preds)
c2, w2, f2 = score_all(tridis_preds)
print(f"TrOCR-large-handwritten (zero-shot) : CER {c1:.4f}  WER {w1:.4f}  final {f1:.4f}")
print(f"TRIDIS v2               (zero-shot) : CER {c2:.4f}  WER {w2:.4f}  final {f2:.4f}")
print(f"Qwen round-6            (fine-tune) : final 0.1128  (rappel, pas zero-shot)")
print(f"\\nmeilleur des deux zero-shot : {'TrOCR' if f1 < f2 else 'TRIDIS'}")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "trocr_tridis_zeroshot" / "trocr_tridis_zeroshot.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
