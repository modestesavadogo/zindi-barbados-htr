"""Genere notebooks/qwen_stackmix_native/qwen_stackmix_native.ipynb : premier test du levier
StackMix NATIF (crops a resolution native, pas 96px -- cf. build_stackmix_bank_native.py /
stackmix_generate_native.py) pour Qwen2.5-VL-3B, identifie cette session comme le plus gros
levier non tente pour attaquer le "verrou perceptif" (l'oracle plafonne a ~0.907 avec les
donnees actuelles -- il faut une meilleure PERCEPTION, pas un meilleur decodage).

Reprend le checkpoint record (7 epochs, public 0.903075) et ajoute ~800 lignes synthetiques
StackMix natif (melange conservateur ~16%, pas les 3000 generees -- premiere fois que Qwen voit
ce type de donnees, mieux vaut tester prudent qu'un engagement complet non valide). UN SEUL
warmup+cosine (meme discipline que le round "smooth" lance en parallele), LR reduit (8e-6,
valeur naturelle 1e-4*0.7^7, pas de plancher artificiel), 1 SEULE epoch -- test de signal avant
tout engagement plus long.

Contrainte de quota explicite : ce round tourne EN PARALLELE du round "smooth" (meme compte
Ibrahim/daniokodan, Kaggle autorise 2 sessions GPU concurrentes par compte) qui a encore besoin
de ~7-8h. Quota total du compte : 14.82h restantes au moment du lancement. MAX_WALL_HOURS=5.0
pour laisser une marge de securite au round "smooth" (prioritaire, deja valide comme record).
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
# Qwen2.5-VL-3B -- test StackMix NATIF (resolution native, pas 96px)

Premier test du plus gros levier non tente cette session : donnees synthetiques StackMix a
resolution NATIVE (contrairement a la banque StackMix existante, construite a 96px pour le CRNN
-- inutilisable telle quelle pour Qwen qui traite les images a resolution native). Objectif :
attaquer le "verrou perceptif" (oracle plafonne a ~0.907 avec les donnees actuelles, peu importe
le decodage) en exposant le modele a plus de combinaisons de lettres/mots avec de la vraie encre.

Repart du checkpoint record (7 epochs, public 0.903075). 1 SEULE epoch, ~800 lignes StackMix
natif ajoutees (melange conservateur ~16% du train, premiere exposition -- pas d'engagement
complet non valide). LR reduit (8e-6, meme principe que le round "smooth"), UN SEUL warmup+cosine.

Attache `barbados-htr-data`, `barbados-qwen-fulldata-7ep-checkpoint`,
`barbados-pseudo-labels-round1`, `barbados-stackmix-native`.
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
import os, re, json, time, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"

STACKMIX_DIR = find_dir_with("stackmix_train.csv")
STACKMIX_IMAGE_DIR = f"{STACKMIX_DIR}/images"

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MAX_PIXELS = 1024 * 768
MIN_PIXELS = 256 * 28
EPOCHS = 1                  # test de signal -- pas d'engagement complet avant validation
N_STACKMIX = 2000           # round 2 : le round a 800 (16%) est arrive a 0.0003 du record malgre
                             # une perte d'entrainement elevee -- augmente la DIVERSITE (pas les
                             # epochs, cf. STRATEGY.md : plus d'epochs sur les memes donnees a deja
                             # confirme deux fois etre nefaste) pour tester si plus de nouveaute
                             # visuelle pousse au-dela du record
PEAK_LR = 8e-6              # valeur naturelle 1e-4*0.7^7 -- meme principe que le round "smooth"
GRAD_ACCUM = 8
NUM_BEAMS = 4
LENGTH_PENALTY = 0.8
MAX_NEW_TOKENS = 160
MAX_WALL_HOURS = 5.5        # projection ~4.6h (3.2h train + 1.3h inference) -- marge de securite

print("torch:", torch.__version__, " arch list:", torch.cuda.get_arch_list())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    sm = f"sm_{cc[0]}{cc[1]}"
    print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc} ({sm})")
    _t = torch.randn(4, 4, device=DEVICE, dtype=torch.float16)
    _ = (_t @ _t).sum().item()
    print("CUDA kernel smoke test OK")
import torchvision
print("torchvision:", torchvision.__version__, "import OK")
import importlib.util
assert importlib.util.find_spec("torchao") is None, "torchao encore installe"
print("device:", DEVICE)
""")

md("""
## Donnees : Train.csv complet + pseudo-labels (4262 lignes, identique au checkpoint de depart)
+ ~800 lignes StackMix natif
""")

code("""
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}

train_full_df = pd.read_csv(f"{DATA_DIR}/Train.csv")
train_full_df.columns = [c.strip().lstrip("\\ufeff") for c in train_full_df.columns]
train_full_df = train_full_df[~train_full_df.ID.isin(BAD_IDS)].reset_index(drop=True)
print(f"Train.csv complet : {len(train_full_df)} lignes")

pseudo_dir = find_dir_with("pseudo_labels.csv")
pseudo_df = pd.read_csv(f"{pseudo_dir}/pseudo_labels.csv")
overlap = set(pseudo_df.ID) & set(train_full_df.ID)
assert not overlap, f"fuite detectee : {len(overlap)} IDs"
print(f"pseudo-labels : {len(pseudo_df)} lignes")

stackmix_df = pd.read_csv(f"{STACKMIX_DIR}/stackmix_train.csv")
stackmix_df = stackmix_df.sample(n=min(N_STACKMIX, len(stackmix_df)), random_state=SEED).reset_index(drop=True)
print(f"StackMix natif : {len(stackmix_df)} lignes echantillonnees (sur {len(pd.read_csv(f'{STACKMIX_DIR}/stackmix_train.csv'))} disponibles)")

real_df = pd.concat([train_full_df[["ID", "Target"]], pseudo_df[["ID", "Target"]]], ignore_index=True)
real_df["image_dir"] = IMAGE_DIR
stackmix_df = stackmix_df[["ID", "Target"]].copy()
stackmix_df["image_dir"] = STACKMIX_IMAGE_DIR

train_df = pd.concat([real_df, stackmix_df], ignore_index=True)
print(f"train final : {len(train_df)} lignes ({len(real_df)} reelles + {len(stackmix_df)} StackMix natif, "
      f"{len(stackmix_df)/len(train_df)*100:.1f}% synthetique)")
""")

md("## Reprise du checkpoint a 7 epochs (RECORD confirme, public 0.903075)")

code("""
CKPT_DIR = find_dir_with("adapter_config.json")
print("Resume checkpoint:", CKPT_DIR)

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map=None, attn_implementation="sdpa",
).to(DEVICE)
model.gradient_checkpointing_enable()
model.config.use_cache = False

PREV_EPOCHS = 0
meta_path = os.path.join(CKPT_DIR, "training_meta.json")
if os.path.exists(meta_path):
    PREV_EPOCHS = json.load(open(meta_path)).get("total_epochs_trained", 0)

model = PeftModel.from_pretrained(model, CKPT_DIR, is_trainable=True)
print(f"Resumed adapter: {PREV_EPOCHS} epochs deja faites (doit etre 7)")
assert PREV_EPOCHS == 7, f"checkpoint inattendu ({PREV_EPOCHS} epochs, attendu 7) -- verifier dataset_sources"
model.print_trainable_parameters()
""")

md("## Donnees : chat-format, meme recette d'augmentation que tous les rounds Qwen (real + StackMix)")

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

def load_rgb(image_id, image_dir=IMAGE_DIR, train=False):
    img = cv2.imread(f"{image_dir}/{image_id}.jpg", cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"{image_dir}/{image_id}.jpg")
    if train and is_clear_enough(img):
        img = augment(img)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return Image.fromarray(img).convert("RGB")

def build_messages(image, target_text=None):
    user_msg = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}
    if target_text is None:
        return [user_msg]
    return [user_msg, {"role": "assistant", "content": target_text}]

def encode_example(image_id, target_text, image_dir=IMAGE_DIR):
    image = load_rgb(image_id, image_dir=image_dir, train=True)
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

@torch.no_grad()
def generate_text(image_id, image_dir=IMAGE_DIR):
    image = load_rgb(image_id, image_dir=image_dir)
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

md("## Verification visuelle du chargement StackMix (avant tout entrainement -- meme discipline que l'inspection deja faite en local)")

code("""
sample_stackmix = train_df[train_df.image_dir == STACKMIX_IMAGE_DIR].sample(3, random_state=1)
for row in sample_stackmix.itertuples():
    img = load_rgb(row.ID, image_dir=row.image_dir, train=False)
    print(row.ID, img.size, repr(row.Target[:60]))
print("chargement StackMix natif OK -- si ceci echoue, ARRETER avant d'engager du GPU")
""")

md("""
## Garde-fou de duree (mesure reelle, confirme la projection AVANT de s'engager -- quota partage
avec le round "smooth" en parallele, MAX_WALL_HOURS=5.0)
""")

code("""
WARMUP_STEPS = 20
model.train()
warmup_order = train_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
t_warm = time.time()
done = seen = failed = 0
for row in warmup_order.itertuples():
    if done >= WARMUP_STEPS:
        break
    seen += 1
    try:
        ex = encode_example(row.ID, str(row.Target), image_dir=row.image_dir)
    except Exception as exc:
        failed += 1
        print(f"  [warmup skip] {row.ID}: {exc}")
        if failed >= 20 and failed == seen:
            raise RuntimeError(f"encode_example echoue sur les {failed} premieres images ({exc}).")
        continue
    input_ids = ex["input_ids"].unsqueeze(0).to(DEVICE)
    attention_mask = ex["attention_mask"].unsqueeze(0).to(DEVICE)
    labels = ex["labels"].unsqueeze(0).to(DEVICE)
    pixel_values = ex["pixel_values"].to(DEVICE, dtype=torch.float16)
    image_grid_thw = ex["image_grid_thw"].to(DEVICE)
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels,
                pixel_values=pixel_values, image_grid_thw=image_grid_thw)
    (out.loss / GRAD_ACCUM).backward()
    done += 1
for p in model.parameters():
    if p.grad is not None:
        p.grad = None

sec_per_step = (time.time() - t_warm) / max(done, 1)
projected_epoch_hours = sec_per_step * len(train_df) / 3600
print(f"warmup: {done} steps reels, {sec_per_step:.2f}s/step")
print(f"projection : {projected_epoch_hours:.2f}h pour {EPOCHS} epoch (+ ~1.3h inference)")
if projected_epoch_hours > MAX_WALL_HOURS - 1.3:
    print(f"ATTENTION : projection ({projected_epoch_hours:.2f}h) proche ou depasse la marge "
          f"disponible avant MAX_WALL_HOURS={MAX_WALL_HOURS} (moins ~1.3h d'inference).")
""")

md("## Entrainement : 1 epoch, LR reduit, un seul warmup+cosine (meme discipline que le round \"smooth\")")

code("""
print(f"PEAK_LR (valeur naturelle 1e-4*0.7^7) : {PEAK_LR:.2e}")

optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=PEAK_LR)
total_steps = (len(train_df) // GRAD_ACCUM) * EPOCHS
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
LR_WARMUP_OPT_STEPS = 50
_opt_step_count = 0
t_start = time.time()
epochs_done = 0

for epoch in range(1, EPOCHS + 1):
    global_epoch = PREV_EPOCHS + epoch
    model.train()
    order = train_df.sample(frac=1.0, random_state=SEED + global_epoch).reset_index(drop=True)
    t0 = time.time()
    total_loss, n_steps = 0.0, 0
    optimizer.zero_grad()
    for i, row in enumerate(order.itertuples()):
        try:
            ex = encode_example(row.ID, str(row.Target), image_dir=row.image_dir)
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
        n_steps += 1

        if n_steps % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), 1.0)
            _opt_step_count += 1
            if _opt_step_count <= LR_WARMUP_OPT_STEPS:
                warm = _opt_step_count / LR_WARMUP_OPT_STEPS
                for g in optimizer.param_groups:
                    g["lr"] = PEAK_LR * warm
            optimizer.step()
            if _opt_step_count > LR_WARMUP_OPT_STEPS:
                scheduler.step()
            optimizer.zero_grad()

        if (i + 1) % 200 == 0:
            cur_lr = optimizer.param_groups[0]["lr"]
            print(f"  epoch {global_epoch} [{i+1}/{len(order)}]  avg_loss {total_loss/max(n_steps,1):.4f}  "
                  f"lr={cur_lr:.2e}  ({time.time()-t0:.0f}s)")

    if n_steps < 0.5 * len(order):
        raise RuntimeError(f"epoch {global_epoch} : seulement {n_steps}/{len(order)} echantillons encodes.")

    print(f"epoch {global_epoch}  avg_loss {total_loss/max(n_steps,1):.4f}  ({time.time()-t0:.0f}s)")
    epochs_done += 1

    model.save_pretrained(f"{OUT_DIR}/qwen_stackmix_native_last")
    json.dump({"total_epochs_trained": PREV_EPOCHS + epochs_done, "best_cer": None,
               "note": f"1 epoch avec {N_STACKMIX} lignes StackMix natif ajoutees -- premier test de signal"},
              open(f"{OUT_DIR}/qwen_stackmix_native_last/training_meta.json", "w"))

    elapsed_h = (time.time() - t_start) / 3600
    print(f"  temps ecoule : {elapsed_h:.2f}h")
    if elapsed_h > MAX_WALL_HOURS:
        print(f"MAX_WALL_HOURS={MAX_WALL_HOURS} atteint -- arret propre")
        break

print(f"\\nEpochs cumulees : {PREV_EPOCHS + epochs_done}")
""")

md("## Inference sur Test.csv -> submission.csv")

code("""
model.eval()
test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]

all_ids, all_preds = [], []
t0 = time.time()
for i, row in enumerate(test_df.itertuples()):
    pred = generate_text(row.ID, image_dir=IMAGE_DIR)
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen_stackmix_native_v2" / "qwen_stackmix_native_v2.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
