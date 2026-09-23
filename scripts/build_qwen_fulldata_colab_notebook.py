"""Genere notebooks/qwen_fulldata_colab/qwen_fulldata_colab.ipynb : version Colab de
l'entrainement "integral" Qwen 3B (Train.csv complet 4098 lignes + 166 pseudo-labels, depuis le
checkpoint round-7 deja confirme meilleur score, public 0.899632). Voir
notebooks/qwen_fulldata pour la version Kaggle, bloquee par le quota GPU epuise.

Difference structurelle cle par rapport a l'inference (notebooks/qwen7b_colab) : une epoch dure
des HEURES, donc contrairement a l'inference (checkpoint simple toutes les 20 lignes), il faut
sauvegarder les POIDS DU MODELE sur Drive a intervalles reguliers PENDANT l'entrainement, pas
seulement entre epochs -- sinon une deconnexion a 2h dans une epoch de 3h perd tout ce temps.

Conception simplifiee pour la reprise multi-session : au lieu de suivre precisement "quelles
lignes deja vues dans CETTE epoch precise" (complexe a serialiser proprement), on suit un
compteur CUMULATIF de pas d'optimiseur completes vers une CIBLE totale (equivalent a ~2 epochs
du jeu de donnees complet), sauvegarde avec les poids a chaque checkpoint. Au redemarrage, on
recharge le dernier checkpoint Drive (poids + compteur) et on continue a echantillonner
aleatoirement jusqu'a la cible -- pas besoin de reconstituer l'etat exact d'une epoch interrompue.

Donnees et checkpoint round-7 telecharges via l'API Kaggle (telechargement de dataset, PAS
soumis au quota GPU -- seule l'EXECUTION d'un kernel Kaggle l'est).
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
# Qwen2.5-VL-3B -- entrainement integral (version Colab, sauvegarde/reprise sur Drive)

Continue le checkpoint round-7 (record confirme, public 0.899632) en ajoutant les 475 lignes
jusqu'ici reservees a la validation + les 166 pseudo-labels deja inclus. **A partir de ce round,
plus de hold-out interne pour cette lignee -- validation uniquement par soumission leaderboard.**

**Avant de lancer : Runtime > Modifier le type d'execution > T4 GPU.**

**Si ca se deconnecte en cours d'entrainement** : remonter Drive et relancer TOUT le notebook
(Runtime > Executer tout) -- la cellule d'entrainement detecte automatiquement le dernier
checkpoint sauvegarde et reprend depuis la, sans perdre plus qu'un intervalle de checkpoint
(~25-30 min) de travail.
""")

md("## Etape 1 : token Kaggle (pour TELECHARGER les datasets -- pas soumis au quota GPU)")

code("""
import os

KAGGLE_API_TOKEN = ""  # <-- COLLER LE TOKEN ICI (kaggle.com/settings -> API -> Create New Token)
assert KAGGLE_API_TOKEN, "renseigner KAGGLE_API_TOKEN ci-dessus avant de continuer"

os.makedirs("/root/.kaggle", exist_ok=True)
with open("/root/.kaggle/access_token", "w") as f:
    f.write(KAGGLE_API_TOKEN)
os.chmod("/root/.kaggle/access_token", 0o600)
print("credentials Kaggle installes")
""")

md("## Etape 2 : monter Google Drive (checkpoint de reprise + sauvegarde finale)")

code("""
from google.colab import drive
drive.mount("/content/drive")

DRIVE_CKPT_DIR = "/content/drive/MyDrive/barbados_qwen_fulldata_ckpt"
os.makedirs(DRIVE_CKPT_DIR, exist_ok=True)
print("dossier de checkpoint Drive :", DRIVE_CKPT_DIR)
""")

md("## Etape 3 : telecharger les donnees + le checkpoint round-7 (source de depart si aucune reprise Drive)")

code("""
!pip install -q kaggle
!mkdir -p /content/data /content/round7_ckpt /content/pseudo
!kaggle datasets download -d modestesavadogomaths/barbados-htr-data -p /content/data --unzip
!kaggle datasets download -d modestesavadogomaths/barbados-qwen-round7-checkpoint -p /content/round7_ckpt --unzip
!kaggle datasets download -d modestesavadogomaths/barbados-pseudo-labels-round1 -p /content/pseudo --unzip
print("telechargements termines")
""")

code("""
!pip install -q "transformers>=4.49.0" accelerate peft "qwen-vl-utils[decord]"
""")

code("""
import re, time, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def find_dir_with(base, filename):
    for root, dirs, files_ in os.walk(base):
        if filename in files_:
            return root
    raise FileNotFoundError(f"{filename} introuvable sous {base}")

DATA_DIR = find_dir_with("/content/data", "Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MAX_PIXELS = 1024 * 768
MIN_PIXELS = 256 * 28
LR = 1e-4
GRAD_ACCUM = 8
NUM_BEAMS = 4
LENGTH_PENALTY = 0.8
MAX_NEW_TOKENS = 160
CHECKPOINT_EVERY_OPT_STEPS = 100   # ~25-30min entre sauvegardes Drive (voir docstring)
TARGET_OPT_STEPS = 1065            # ~2 "epochs" du jeu de donnees complet (4262/8 * 2)

print("torch:", torch.__version__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert torch.cuda.is_available(), (
    "Pas de GPU detecte -- verifier Runtime > Modifier le type d'execution > T4 GPU.")
print(f"GPU: {torch.cuda.get_device_name()}")
print("DATA_DIR:", DATA_DIR)
""")

md("## Etape 4 : donnees (Train.csv complet + pseudo-labels, plus de split train/val)")

code("""
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}

train_full_df = pd.read_csv(f"{DATA_DIR}/Train.csv")
train_full_df.columns = [c.strip().lstrip("\\ufeff") for c in train_full_df.columns]
train_full_df = train_full_df[~train_full_df.ID.isin(BAD_IDS)].reset_index(drop=True)
print(f"Train.csv complet : {len(train_full_df)} lignes")

pseudo_dir = find_dir_with("/content/pseudo", "pseudo_labels.csv")
pseudo_df = pd.read_csv(f"{pseudo_dir}/pseudo_labels.csv")
overlap = set(pseudo_df.ID) & set(train_full_df.ID)
assert not overlap, f"fuite detectee : {len(overlap)} IDs"
print(f"pseudo-labels : {len(pseudo_df)} lignes (0 chevauchement)")

train_df = pd.concat([train_full_df[["ID", "Target"]], pseudo_df[["ID", "Target"]]], ignore_index=True)
print(f"train final : {len(train_df)} lignes")
""")

md("""
## Etape 5 : chargement -- reprise Drive PRIORITAIRE sur le checkpoint round-7 telecharge

Si un checkpoint de CE round existe deja sur Drive (session precedente interrompue), on repart
de la (poids + compteur de pas cumules). Sinon on repart du checkpoint round-7 tel quel
(0 pas de ce round effectues).
""")

code("""
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model, PeftModel

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map=None, attn_implementation="sdpa",
).to(DEVICE)
model.gradient_checkpointing_enable()
model.config.use_cache = False

drive_meta_path = os.path.join(DRIVE_CKPT_DIR, "barbados_qwen3b_fulldata_progress.json")
if os.path.exists(drive_meta_path):
    CKPT_SOURCE = DRIVE_CKPT_DIR
    _meta = json.load(open(drive_meta_path))
    OPT_STEPS_DONE = _meta.get("opt_steps_done", 0)
    print(f"REPRISE depuis Drive : {OPT_STEPS_DONE}/{TARGET_OPT_STEPS} pas deja effectues")
else:
    CKPT_SOURCE = find_dir_with("/content/round7_ckpt", "adapter_config.json")
    OPT_STEPS_DONE = 0
    print(f"PREMIER LANCEMENT de ce round -- depart du checkpoint round-7 ({CKPT_SOURCE})")

PREV_EPOCHS = 0
round7_meta_path = os.path.join(find_dir_with("/content/round7_ckpt", "training_meta.json"), "training_meta.json")
if os.path.exists(round7_meta_path):
    PREV_EPOCHS = json.load(open(round7_meta_path)).get("total_epochs_trained", 0)
print(f"epochs deja faites avant CE round (round-7) : {PREV_EPOCHS}")

model = PeftModel.from_pretrained(model, CKPT_SOURCE, is_trainable=True)
model.print_trainable_parameters()
""")

md("## Etape 6 : donnees (chat-format, meme recette d'augmentation que tous les rounds Qwen)")

code("""
from qwen_vl_utils import process_vision_info

PROMPT = ("Transcribe this handwritten historical document line exactly as written, preserving "
          "original spelling and any markup symbols (^ _ | ~). Output only the transcription, "
          "nothing else.")

import cv2

MEDIAN_CONTRAST = 32.217
MEDIAN_SHARPNESS = 1485.983
COMBO_MIN = 1.2

def is_clear_enough(img):
    contrast = img.std()
    sharpness = cv2.Laplacian(img, cv2.CV_64F).var()
    return (contrast / MEDIAN_CONTRAST) + (sharpness / MEDIAN_SHARPNESS) >= COMBO_MIN

def augment(img):
    h, w = img.shape[:2]
    angle = random.uniform(-2.5, 2.5)
    shear = random.uniform(-0.08, 0.08)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[0, 1] += shear
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    if random.random() < 0.5:
        alpha = random.uniform(0.8, 1.2)
        beta = random.uniform(-15, 15)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if random.random() < 0.2:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    return img

def load_rgb(image_id, train=False):
    img = cv2.imread(f"{IMAGE_DIR}/{image_id}.jpg", cv2.IMREAD_GRAYSCALE)
    if train and is_clear_enough(img):
        img = augment(img)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return Image.fromarray(img).convert("RGB")

def build_messages(image, target_text=None):
    user_msg = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}
    if target_text is None:
        return [user_msg]
    return [user_msg, {"role": "assistant", "content": target_text}]

def encode_example(image_id, target_text):
    image = load_rgb(image_id, train=True)
    full_messages = build_messages(image, target_text)
    prompt_messages = build_messages(image)
    full_text = processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
    prompt_text = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(full_messages)
    full_enc = processor(text=[full_text], images=image_inputs, return_tensors="pt", padding=False)
    prompt_enc = processor(text=[prompt_text], images=image_inputs, return_tensors="pt", padding=False)
    input_ids = full_enc["input_ids"][0]
    labels = input_ids.clone()
    labels[:prompt_enc["input_ids"].shape[1]] = -100
    return {
        "input_ids": input_ids, "attention_mask": full_enc["attention_mask"][0], "labels": labels,
        "pixel_values": full_enc["pixel_values"], "image_grid_thw": full_enc["image_grid_thw"],
    }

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

md("""
## Etape 7 : boucle d'entrainement AVEC CHECKPOINT DRIVE PERIODIQUE

Sauvegarde sur Drive toutes les `CHECKPOINT_EVERY_OPT_STEPS` pas d'optimiseur (~25-30min), pas
seulement en fin d'epoch. S'arrete proprement en atteignant `TARGET_OPT_STEPS` (~2 epochs du
jeu de donnees complet). En cas de deconnexion, relancer TOUT le notebook -- cette cellule
reprend automatiquement (etape 5 detecte le dernier checkpoint Drive).
""")

code("""
EFFECTIVE_LR = max(1e-5, LR * (0.7 ** PREV_EPOCHS))
print(f"LR effectif : {EFFECTIVE_LR:.2e}")

optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=EFFECTIVE_LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(TARGET_OPT_STEPS, 1))
LR_WARMUP_OPT_STEPS = 50

def save_drive_checkpoint(opt_steps_done):
    model.save_pretrained(DRIVE_CKPT_DIR)
    json.dump({"opt_steps_done": opt_steps_done, "target_opt_steps": TARGET_OPT_STEPS,
               "prev_epochs_round7": PREV_EPOCHS},
              open(os.path.join(DRIVE_CKPT_DIR, "barbados_qwen3b_fulldata_progress.json"), "w"))
    print(f"  -> checkpoint Drive sauvegarde ({opt_steps_done}/{TARGET_OPT_STEPS} pas)")

model.train()
t_start = time.time()
n_steps_micro = 0
total_loss = 0.0
optimizer.zero_grad()

if OPT_STEPS_DONE >= TARGET_OPT_STEPS:
    print(f"CIBLE DEJA ATTEINTE ({OPT_STEPS_DONE}/{TARGET_OPT_STEPS}) -- rien a entrainer, passer a l'etape 8")
else:
    data_iter_seed = SEED + OPT_STEPS_DONE  # ordre different a chaque reprise pour varier l'echantillonnage
    order = train_df.sample(frac=1.0, random_state=data_iter_seed).reset_index(drop=True)
    row_idx = 0
    while OPT_STEPS_DONE < TARGET_OPT_STEPS:
        if row_idx >= len(order):
            order = train_df.sample(frac=1.0, random_state=data_iter_seed + row_idx).reset_index(drop=True)
            row_idx = 0
        row = order.iloc[row_idx]
        row_idx += 1
        try:
            ex = encode_example(row.ID, str(row.Target))
        except Exception as exc:
            print(f"  [skip] {row.ID}: {exc}")
            continue

        input_ids = ex["input_ids"].unsqueeze(0).to(DEVICE)
        attention_mask = ex["attention_mask"].unsqueeze(0).to(DEVICE)
        labels = ex["labels"].unsqueeze(0).to(DEVICE)
        pixel_values = ex["pixel_values"].to(DEVICE, dtype=torch.float16)
        image_grid_thw = ex["image_grid_thw"].to(DEVICE)

        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels,
                    pixel_values=pixel_values, image_grid_thw=image_grid_thw)
        loss = out.loss / GRAD_ACCUM
        loss.backward()
        total_loss += out.loss.item()
        n_steps_micro += 1

        if n_steps_micro % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), 1.0)
            OPT_STEPS_DONE += 1
            if OPT_STEPS_DONE <= LR_WARMUP_OPT_STEPS:
                warm = OPT_STEPS_DONE / LR_WARMUP_OPT_STEPS
                for g in optimizer.param_groups:
                    g["lr"] = EFFECTIVE_LR * warm
            optimizer.step()
            if OPT_STEPS_DONE > LR_WARMUP_OPT_STEPS:
                scheduler.step()
            optimizer.zero_grad()

            if OPT_STEPS_DONE % 20 == 0:
                print(f"  pas {OPT_STEPS_DONE}/{TARGET_OPT_STEPS}  avg_loss {total_loss/n_steps_micro:.4f}  "
                      f"({(time.time()-t_start)/60:.1f}min ce lancement)", flush=True)

            if OPT_STEPS_DONE % CHECKPOINT_EVERY_OPT_STEPS == 0:
                save_drive_checkpoint(OPT_STEPS_DONE)

    save_drive_checkpoint(OPT_STEPS_DONE)
    print(f"\\nCIBLE ATTEINTE : {OPT_STEPS_DONE}/{TARGET_OPT_STEPS} pas -- entrainement termine")
""")

md("""
## Etape 8 : une fois l'entrainement TERMINE -- inference sur Test.csv -> submission.csv

N'executer que quand l'etape 7 affiche "CIBLE ATTEINTE" ou "CIBLE DEJA ATTEINTE".
""")

code("""
model.eval()
test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]

TEST_CKPT_CSV = os.path.join(DRIVE_CKPT_DIR, "barbados_qwen3b_fulldata_test_progress.csv")
if os.path.exists(TEST_CKPT_CSV):
    done_df = pd.read_csv(TEST_CKPT_CSV)
    done_ids = set(done_df.ID)
    results = list(done_df.itertuples(index=False, name=None))
    print(f"reprise inference : {len(done_ids)}/{len(test_df)} deja decodees")
else:
    done_ids = set()
    results = []

remaining = test_df[~test_df.ID.isin(done_ids)]
t0 = time.time()
for i, row in enumerate(remaining.itertuples()):
    pred = generate_text(row.ID)
    results.append((row.ID, pred))
    if (i + 1) % 20 == 0:
        pd.DataFrame(results, columns=["ID", "Target"]).to_csv(TEST_CKPT_CSV, index=False)
        print(f"  {len(results)}/{len(test_df)}  ({(time.time()-t0)/60:.1f}min)  -- sauvegarde Drive", flush=True)

pd.DataFrame(results, columns=["ID", "Target"]).to_csv(TEST_CKPT_CSV, index=False)
print(f"{len(results)}/{len(test_df)} lignes decodees.")
""")

code("""
done_df = pd.read_csv(TEST_CKPT_CSV)
assert len(done_df) == len(test_df), (
    f"encore incomplet : {len(done_df)}/{len(test_df)} -- relancer l'etape 8")

sample_sub = pd.read_csv(f"{DATA_DIR}/SampleSubmission.csv")
sub = sample_sub[["ID"]].merge(done_df, on="ID", how="left")
sub["Target"] = sub["Target"].fillna("")
OUT_NAME = "barbados_qwen3b_fulldata_test_submission.csv"  # nom explicite : projet_modele_etape_nature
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen_fulldata_colab" / "qwen_fulldata_colab.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
