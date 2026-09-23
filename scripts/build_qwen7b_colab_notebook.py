"""Genere notebooks/qwen7b_colab/qwen7b_colab.ipynb : version Colab de l'inference test Qwen 7B
(voir notebooks/qwen7b_test_infer pour la version Kaggle, bloquee par le quota GPU epuise).

Seule difference structurelle : le chargement des donnees. Kaggle attache les datasets via
/kaggle/input (mecanisme specifique a la plateforme) ; Colab n'a pas cet equivalent -- on
telecharge les MEMES datasets Kaggle deja publies (barbados-htr-data,
barbados-qwen7b-round1-checkpoint) via l'API Kaggle depuis l'interieur de Colab (necessite
d'uploader un kaggle.json au debut de la session Colab -- n'importe lequel des deux comptes
fonctionne pour un TELECHARGEMENT de dataset, contrairement a l'EXECUTION d'un kernel GPU qui,
elle, est soumise au quota). Tout le reste (architecture, quantification 4-bit NF4, LoRA,
generation) est identique au notebook Kaggle, deja valide par le smoke-test et le round
d'entrainement.

CE NOTEBOOK NE PEUT PAS ETRE LANCE PAR UN AGENT : Google Colab n'a pas d'API/CLI equivalente a
`kaggle kernels push` pour soumettre et surveiller un notebook a distance. L'utilisateur doit
l'ouvrir dans son navigateur (colab.research.google.com -> importer le .ipynb), selectionner
Runtime > Modifier le type d'execution > T4 GPU, puis Executer tout.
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
# Qwen2.5-VL-7B -- inference test set (version Colab)

**A executer manuellement dans Google Colab** (colab.research.google.com), pas via Kaggle --
contourne le quota GPU Kaggle epuise. Avant de lancer : menu **Runtime > Modifier le type
d'execution > T4 GPU**.

Decode le test set (1374 lignes) avec le checkpoint 7B deja entraine (round 1, 2 epochs, val
officiel final=0.1411 -- inconclusif, voir STRATEGY.md, pas un echec confirme). Ecrit
`submission.csv` a la fin -- **telecharge ce fichier et renvoie-le pour construire le vote final**
(ce modele seul n'est jamais soumis directement, toujours combine aux 3 CRNN dans le vote).
""")

md("""
## Etape 1 : identifiant Kaggle -- token d'acces (pas l'ancien systeme username/key, casse cote
serveur -- voir STRATEGY.md). Pour TELECHARGER les datasets seulement, le telechargement n'est
PAS soumis au quota GPU, seule l'EXECUTION d'un kernel Kaggle l'est.

Coller le token genere depuis kaggle.com/settings -> API -> Create New Token dans la variable
ci-dessous AVANT d'executer cette cellule.
""")

code("""
import os

KAGGLE_API_TOKEN = ""  # <-- COLLER LE TOKEN ICI (kaggle.com/settings -> API -> Create New Token)
assert KAGGLE_API_TOKEN, "renseigner KAGGLE_API_TOKEN ci-dessus avant de continuer"

os.makedirs("/root/.kaggle", exist_ok=True)
with open("/root/.kaggle/access_token", "w") as f:
    f.write(KAGGLE_API_TOKEN)
os.chmod("/root/.kaggle/access_token", 0o600)
print("credentials Kaggle installes (token d'acces)")
""")

md("## Etape 2 : telecharger les datasets (donnees + checkpoint entraine)")

code("""
!pip install -q kaggle
!mkdir -p /content/data /content/checkpoint
!kaggle datasets download -d modestesavadogomaths/barbados-htr-data -p /content/data --unzip
!kaggle datasets download -d modestesavadogomaths/barbados-qwen7b-round1-checkpoint -p /content/checkpoint --unzip
print("telechargements termines")
import os
print("data:", os.listdir("/content/data")[:10])
print("checkpoint:", os.listdir("/content/checkpoint"))
""")

md("## Etape 3 : dependances (Colab a deja torch recent preinstalle, on ajoute le reste)")

code("""
!pip install -q "transformers>=4.49.0" accelerate peft "bitsandbytes>=0.43.0" "qwen-vl-utils[decord]"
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

def find_dir_with(base, filename):
    for root, dirs, files_ in os.walk(base):
        if filename in files_:
            return root
    raise FileNotFoundError(f"{filename} introuvable sous {base}")

DATA_DIR = find_dir_with("/content/data", "Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
CKPT_DIR = find_dir_with("/content/checkpoint", "adapter_config.json")
OUT_DIR = "/content"

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MAX_PIXELS = 1024 * 768
MIN_PIXELS = 256 * 28
NUM_BEAMS = 4
LENGTH_PENALTY = 0.8
MAX_NEW_TOKENS = 160

print("torch:", torch.__version__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert torch.cuda.is_available(), (
    "Pas de GPU detecte -- verifier Runtime > Modifier le type d'execution > T4 GPU, "
    "puis reconnecter le runtime."
)
print(f"GPU: {torch.cuda.get_device_name()}")
print(f"VRAM totale : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} Go")
print("DATA_DIR:", DATA_DIR)
print("CKPT_DIR:", CKPT_DIR)
""")

md("## Etape 4 : chargement quantifie 4-bit NF4 + adaptateur LoRA entraine")

code("""
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map={"": 0}, attn_implementation="sdpa",
)
model.config.use_cache = True

model = PeftModel.from_pretrained(model, CKPT_DIR, is_trainable=False)
model.eval()
print(f"VRAM apres chargement : {torch.cuda.memory_allocated()/1e9:.2f} Go")
""")

md("## Etape 5 : generation (identique au notebook Kaggle)")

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

md("## Etape 6 : smoke-test (5 exemples) avant le decodage complet")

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

md("""
## Etape 7 : decodage avec CHECKPOINT sur Drive + REPRISE automatique

Colab gratuit se deconnecte souvent avant la fin des 1374 lignes (inactivite, recuperation de
ressources) -- **ce n'est pas un probleme de puissance, juste la duree de session limitee**.
Plutot que de tout perdre a chaque deconnexion, ce code sauvegarde sur Google Drive toutes les
20 lignes et, au demarrage, saute automatiquement les IDs deja decodes.

**Si ca se deconnecte** : un vrai disconnect Colab reinitialise TOUT le runtime (modele charge
en memoire perdu, pas juste la connexion) -- il faut donc **reconnecter et relancer TOUT le
notebook depuis le debut** (Runtime > Executer tout). Grace a la sauvegarde Drive, le
rechargement du modele reprendra du temps a chaque fois, mais le DECODAGE lui-meme sautera
directement les lignes deja faites -- aucun travail de decodage n'est perdu, seulement le
temps de rechargement.
""")

code("""
from google.colab import drive
drive.mount("/content/drive")

CKPT_CSV = "/content/drive/MyDrive/barbados_qwen7b_submission_progress.csv"
""")

code("""
import os

if os.path.exists(CKPT_CSV):
    done_df = pd.read_csv(CKPT_CSV)
    done_ids = set(done_df.ID)
    results = list(done_df.itertuples(index=False, name=None))
    print(f"reprise : {len(done_ids)}/{len(test_df)} lignes deja decodees (trouve sur Drive)")
else:
    done_ids = set()
    results = []
    print("premier lancement -- aucune progression anterieure trouvee sur Drive")

remaining = test_df[~test_df.ID.isin(done_ids)]
print(f"{len(remaining)} lignes restantes a decoder")

t0 = time.time()
for i, row in enumerate(remaining.itertuples()):
    pred = generate_text(row.ID)
    results.append((row.ID, pred))
    if (i + 1) % 20 == 0:
        pd.DataFrame(results, columns=["ID", "Target"]).to_csv(CKPT_CSV, index=False)
        print(f"  {len(results)}/{len(test_df)}  ({(time.time()-t0)/60:.1f}min ce lancement)  -- sauvegarde Drive", flush=True)

pd.DataFrame(results, columns=["ID", "Target"]).to_csv(CKPT_CSV, index=False)
print(f"\\n{len(results)}/{len(test_df)} lignes decodees au total.")
if len(results) < len(test_df):
    print("INCOMPLET -- relancer cette cellule (Drive deja monte) pour continuer la reprise.")
else:
    print("TERMINE -- passer a la cellule suivante pour ecrire submission.csv")
""")

md("## Etape 8 : une fois COMPLET (toutes les lignes decodees) -> submission.csv final")

code("""
done_df = pd.read_csv(CKPT_CSV)
assert len(done_df) == len(test_df), (
    f"encore incomplet : {len(done_df)}/{len(test_df)} -- relancer l'etape 7 avant celle-ci")

sample_sub = pd.read_csv(f"{DATA_DIR}/SampleSubmission.csv")
sub = sample_sub[["ID"]].merge(done_df, on="ID", how="left")
sub["Target"] = sub["Target"].fillna("")
OUT_NAME = "barbados_qwen7b_round1_test_submission.csv"  # nom explicite : projet_modele_etape_nature
sub.to_csv(f"/content/{OUT_NAME}", index=False)
print(sub.shape, "rows written ->", OUT_NAME)

from google.colab import files
files.download(f"/content/{OUT_NAME}")
print(f"Fichier telecharge ({OUT_NAME}) -- renvoie-le pour construire le vote final")
""")

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen7b_colab" / "qwen7b_colab.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
