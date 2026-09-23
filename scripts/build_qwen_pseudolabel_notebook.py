"""Genere notebooks/qwen_pseudolabel/qwen_pseudolabel.ipynb : continue le fine-tuning LoRA de
Qwen2.5-VL-3B-Instruct depuis le checkpoint de production actuel (4 epochs, quick-val-CER 0.0526,
mirroir Kaggle modestesavadogomaths/barbados-htr-qwen-lora-checkpoint-mirror), en ajoutant les 166
pseudo-labels extraits du VRAI test set (scripts/extract_pseudo_labels.py, critere calibre sur le
val fige : accord-exact CRNN-vote<->Qwen + confiance>=percentile70 -> 100% precision a <=2
caracteres sur le val, verifie aussi visuellement sur 4 images test choisies au hasard -- les 4
correspondaient exactement).

Reutilise TEL QUEL l'infrastructure de scripts/build_qwen_lora_notebook.py (meme GPU-compat P100,
meme chargement/augmentation d'image, meme mecanisme de reprise de checkpoint avec decroissance
de LR geometrique 0.7^PREV_EPOCHS, meme garde-fou de projection de duree) -- seule la composition
du train_df change (166 lignes test pseudo-etiquetees ajoutees aux ~3623 lignes train normales)
et EPOCHS=1 (round volontairement court et prudent : les 166 lignes ne representent que ~4.4% du
volume d'entrainement, et le round precedent montrait deja des signes de surapprentissage --
loss d'entrainement 0.0395 tres basse, val stagnante -- donc pas question de forcer plusieurs
epochs sur un modele deja proche de la convergence).

Aucune fuite possible : les 166 IDs pseudo-etiquetes viennent du TEST set, disjoint par
construction du split train/val (verifie : 0 chevauchement avec Train.csv).

Ce notebook ne fait que produire un CANDIDAT (qwen_val_preds.csv sur le val fige, submission.csv
sur le test) -- la decision d'integrer ce nouveau checkpoint a la production passe par le meme
protocole hold-out+bootstrap que TrOCR/TRIDIS/le modele de casse, execute SEPAREMENT en local
apres recuperation des resultats.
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
# Qwen2.5-VL LoRA -- round pseudo-labeling (166 lignes test, critere calibre)

Continue le checkpoint de production (4 epochs, quick-val-CER 0.0526) avec 166 pseudo-labels
extraits du vrai test set. Round court et prudent (1 epoch) vu le volume marginal ajoute et les
signes de surapprentissage deja observes au round precedent. Attache
`barbados-htr-data` + `barbados-htr-qwen-lora-checkpoint-mirror`. Necessite internet pour le
telechargement HF Hub initial (poids de base Qwen2.5-VL-3B).
""")

md("""
## GPU compat fix (identique au notebook d'entrainement original)

Reinstalle torch==2.4.1+cu118 / torchvision==0.19.1 pour la compatibilite Pascal (sm_60), et
supprime torchao (peft le rejette dans la version preinstallee par Kaggle, et une version plus
recente exigerait torch>=2.6, incompatible avec le pin sm_60 ci-dessus).
""")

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

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
SEED = 42
MAX_PIXELS = 1024 * 768
MIN_PIXELS = 256 * 28
EPOCHS = 1                # round court et prudent -- voir docstring du generateur
LR = 1e-4
GRAD_ACCUM = 8
LORA_R = 16
LORA_ALPHA = 32
TRAIN_VISION_TOWER = False
NUM_BEAMS = 4
LENGTH_PENALTY = 0.8
QUICK_VAL_N = 150
MAX_NEW_TOKENS = 160

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

print("torch:", torch.__version__, " arch list:", torch.cuda.get_arch_list())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    sm = f"sm_{cc[0]}{cc[1]}"
    print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc} ({sm})")
    assert sm in torch.cuda.get_arch_list(), (
        f"Installed PyTorch build has no compiled kernels for {sm} (only {torch.cuda.get_arch_list()})"
    )
    _t = torch.randn(4, 4, device=DEVICE, dtype=torch.float16)
    _ = (_t @ _t).sum().item()
    print("CUDA kernel smoke test OK")
import torchvision
print("torchvision:", torchvision.__version__, "import OK")
import importlib.util
assert importlib.util.find_spec("torchao") is None, "torchao is still installed -- uninstall step failed"
print("device:", DEVICE)
""")

md("## Train/val split (identique au CRNN et aux rounds Qwen precedents) + ajout des 166 pseudo-labels test")

code(f"""
BAD_IDS = {{"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}}

train_full_df = pd.read_csv(f"{{DATA_DIR}}/Train.csv")
train_full_df.columns = [c.strip().lstrip("\\ufeff") for c in train_full_df.columns]
train_full_df = train_full_df[~train_full_df.ID.isin(BAD_IDS)].reset_index(drop=True)

FROZEN_VAL_IDS = {FROZEN_VAL_IDS!r}
val_df = train_full_df[train_full_df.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
train_df = train_full_df[~train_full_df.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
print("train (avant pseudo-labels) :", len(train_df), " val (fige) :", len(val_df))

pseudo_df = pd.read_csv(find_dir_with("pseudo_labels.csv") + "/pseudo_labels.csv")
overlap = set(pseudo_df.ID) & (set(train_df.ID) | set(val_df.ID))
assert not overlap, f"fuite detectee : {{len(overlap)}} IDs pseudo-labels chevauchent train/val"
print(f"pseudo-labels test charges : {{len(pseudo_df)}} lignes (0 chevauchement confirme)")

train_df = pd.concat([train_df[["ID", "Target"]], pseudo_df[["ID", "Target"]]], ignore_index=True)
print("train (avec pseudo-labels) :", len(train_df),
      f"({{len(pseudo_df)}} lignes pseudo-labels, {{len(pseudo_df)/len(train_df)*100:.1f}}% du total)")
""")

md("## Load model + processor (fp16, LoRA), reprise depuis le checkpoint de production")

code("""
CKPT_DIR = None
for candidate in ("adapter_config.json",):
    try:
        found = find_dir_with(candidate)
        last_sibling = os.path.join(os.path.dirname(found), "qwen_lora_last")
        CKPT_DIR = last_sibling if os.path.isdir(last_sibling) else found
    except FileNotFoundError:
        pass
print("Resume checkpoint:", CKPT_DIR or "none -- ATTENTION, ce round est concu pour reprendre un checkpoint existant")
assert CKPT_DIR is not None, "aucun checkpoint trouve -- verifier dataset_sources (barbados-htr-qwen-lora-checkpoint-mirror)"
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

PREV_EPOCHS, PREV_BEST_CER = 0, float("inf")
meta_path = os.path.join(CKPT_DIR, "training_meta.json")
if os.path.exists(meta_path):
    _meta = json.load(open(meta_path))
    PREV_EPOCHS = _meta.get("total_epochs_trained", 0)
    PREV_BEST_CER = _meta.get("best_cer", float("inf"))

model = PeftModel.from_pretrained(model, CKPT_DIR, is_trainable=True)
print(f"Resumed adapter: {PREV_EPOCHS} prior epochs, best_cer so far {PREV_BEST_CER:.4f}")
model.print_trainable_parameters()
""")

md("## Data: chat-format prompt/response pairs (identique aux rounds precedents)")

code("""
from qwen_vl_utils import process_vision_info

PROMPT = ("Transcribe this handwritten historical document line exactly as written, preserving "
          "original spelling and any markup symbols (^ _ | ~). Output only the transcription, "
          "nothing else.")

USE_AUGMENTATION = True

import cv2

MEDIAN_CONTRAST = 32.217
MEDIAN_SHARPNESS = 1485.983
COMBO_MIN = 1.2

def is_clear_enough(img):
    contrast = img.std()
    sharpness = cv2.Laplacian(img, cv2.CV_64F).var()
    combo = (contrast / MEDIAN_CONTRAST) + (sharpness / MEDIAN_SHARPNESS)
    return combo >= COMBO_MIN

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
    if train and USE_AUGMENTATION and is_clear_enough(img):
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
    prompt_len = prompt_enc["input_ids"].shape[1]
    labels[:prompt_len] = -100

    return {
        "input_ids": input_ids,
        "attention_mask": full_enc["attention_mask"][0],
        "labels": labels,
        "pixel_values": full_enc["pixel_values"],
        "image_grid_thw": full_enc["image_grid_thw"],
    }
""")

md("## Boucle d'entrainement (1 epoch, LR decroissant selon PREV_EPOCHS -- identique au mecanisme existant)")

code("""
EFFECTIVE_LR = max(1e-5, LR * (0.7 ** PREV_EPOCHS))
print(f"LR effectif pour ce round : {EFFECTIVE_LR:.2e}  (base {LR:.0e}, {PREV_EPOCHS} epochs deja faits)")

optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=EFFECTIVE_LR)
total_steps = (len(train_df) // GRAD_ACCUM) * EPOCHS
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))

LR_WARMUP_OPT_STEPS = 50
_opt_step_count = 0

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

@torch.no_grad()
def quick_val_cer(n=QUICK_VAL_N):
    model.eval()
    sample = val_df.sample(min(n, len(val_df)), random_state=0)
    char_ed = char_len = 0
    for _, row in sample.iterrows():
        pred = generate_text(row.ID)
        char_ed += edit_distance(list(pred), list(str(row.Target)))
        char_len += max(len(str(row.Target)), 1)
    model.train()
    return char_ed / char_len
""")

md("## Garde-fou de duree (mesure le cout reel avant de s'engager)")

code("""
WARMUP_STEPS = 20
MAX_PROJECTED_HOURS = 3.0

model.train()
warmup_order = train_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
t_warm = time.time()
done = 0
seen, failed = 0, 0
for row in warmup_order.itertuples():
    if done >= WARMUP_STEPS:
        break
    seen += 1
    try:
        ex = encode_example(row.ID, str(row.Target))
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
optimizer.zero_grad()

sec_per_step = (time.time() - t_warm) / max(done, 1)
projected_epoch_hours = sec_per_step * len(train_df) / 3600
projected_total_hours = projected_epoch_hours * EPOCHS
print(f"warmup: {done} steps, {sec_per_step:.2f}s/step")
print(f"projected: {projected_epoch_hours:.2f}h/epoch, {projected_total_hours:.2f}h for {EPOCHS} epochs")

if projected_total_hours > MAX_PROJECTED_HOURS:
    EPOCHS = max(1, int(MAX_PROJECTED_HOURS / max(projected_epoch_hours, 0.01)))
    print(f"WARNING: projected time exceeds {MAX_PROJECTED_HOURS}h cap -> reducing EPOCHS to {EPOCHS}")
""")

md("## Boucle d'entrainement")

code("""
best_cer = PREV_BEST_CER

for epoch in range(1, EPOCHS + 1):
    global_epoch = PREV_EPOCHS + epoch
    model.train()
    order = train_df.sample(frac=1.0, random_state=SEED + global_epoch).reset_index(drop=True)
    t0 = time.time()
    total_loss, n_steps = 0.0, 0
    optimizer.zero_grad()
    for i, row in enumerate(order.itertuples()):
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
        n_steps += 1

        if n_steps % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), 1.0)
            _opt_step_count += 1
            if _opt_step_count <= LR_WARMUP_OPT_STEPS:
                warm = _opt_step_count / LR_WARMUP_OPT_STEPS
                for g in optimizer.param_groups:
                    g["lr"] = EFFECTIVE_LR * warm
            optimizer.step()
            if _opt_step_count > LR_WARMUP_OPT_STEPS:
                scheduler.step()
            optimizer.zero_grad()

        if (i + 1) % 200 == 0:
            print(f"  epoch {global_epoch} [{i+1}/{len(order)}]  avg_loss {total_loss/max(n_steps,1):.4f}  ({time.time()-t0:.0f}s)")

    if n_steps < 0.5 * len(order):
        raise RuntimeError(f"epoch {global_epoch} : seulement {n_steps}/{len(order)} echantillons encodes.")

    val_cer = quick_val_cer()
    print(f"epoch {global_epoch}  avg_loss {total_loss/max(n_steps,1):.4f}  quick_val_CER {val_cer:.4f}  ({time.time()-t0:.0f}s)")

    if val_cer < best_cer:
        best_cer = val_cer
        model.save_pretrained(f"{OUT_DIR}/qwen_lora_best")
        print(f"  -> new best, saved (CER {best_cer:.4f})")

    model.save_pretrained(f"{OUT_DIR}/qwen_lora_last")
    json.dump({"total_epochs_trained": global_epoch, "best_cer": best_cer},
              open(f"{OUT_DIR}/qwen_lora_last/training_meta.json", "w"))

TOTAL_EPOCHS_TRAINED = PREV_EPOCHS + EPOCHS
print(f"\\nCumulative epochs trained across all chained runs: {TOTAL_EPOCHS_TRAINED}, best_cer {best_cer:.4f}")
""")

md("## Validation complete (val fige, 475 lignes, metrique officielle 0.5*CER+0.5*WER)")

code("""
if os.path.isdir(f"{OUT_DIR}/qwen_lora_best"):
    _score_from = f"{OUT_DIR}/qwen_lora_best"
else:
    _score_from = f"{OUT_DIR}/qwen_lora_last"
print("Scoring/inference from:", _score_from)
model.load_adapter(_score_from, adapter_name="best")
model.set_adapter("best")
model.eval()

def wer_edit(pred, ref):
    return edit_distance(pred.split(), ref.split())

val_preds, char_ed, char_len, word_ed, word_len = [], 0, 0, 0, 0
t0 = time.time()
for i, row in enumerate(val_df.itertuples()):
    pred = generate_text(row.ID)
    ref = str(row.Target)
    val_preds.append((row.ID, pred))
    char_ed += edit_distance(list(pred), list(ref)); char_len += max(len(ref), 1)
    word_ed += wer_edit(pred, ref); word_len += max(len(ref.split()), 1)
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(val_df)}  ({time.time()-t0:.0f}s)")

cer_w = char_ed / char_len
wer_w = word_ed / word_len
final = 0.5 * cer_w + 0.5 * wer_w
print(f"\\nQwen2.5-VL LoRA + pseudo-labels  val CER {cer_w:.4f}  WER {wer_w:.4f}  final {final:.4f}")
print("(compare au checkpoint de production sans pseudo-labels : final 0.1128)")

pd.DataFrame(val_preds, columns=["ID", "Target"]).to_csv(f"{OUT_DIR}/qwen_val_preds.csv", index=False)
""")

md("## Inference sur Test.csv -> submission.csv (candidat pour re-test du vote, pas deploiement direct)")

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
print(sub.shape, "rows written -- CANDIDAT seulement, a valider par hold-out+bootstrap avant tout deploiement")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen_pseudolabel" / "qwen_pseudolabel.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
