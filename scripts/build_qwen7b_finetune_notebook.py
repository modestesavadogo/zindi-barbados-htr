"""Genere notebooks/qwen7b_finetune/qwen7b_finetune.ipynb : PREMIER ROUND REEL de fine-tuning
LoRA pour Qwen2.5-VL-7B-Instruct (4-bit NF4 + double quant), suite au smoke-test REUSSI
(notebooks/qwen7b_feasibility) : VRAM pic 11.88 Go / 15.6 Go (3.75 Go de marge), 5 pas reels
sains, ~1.5s/pas (vs 2.09s/pas pour le 3B fp16 -- seulement 1.5x plus lent pour 2.2x plus de
parametres).

Pari strategique (voir STRATEGY.md, diagnostic "verrou perceptif") : le decodage/ensemble est
deja plafonne (oracle CRNN 24-best -> public~=0.907 MAXIMUM meme avec decodeur parfait ; 65% des
erreurs jamais percues). Qwen a ete choisi a l'origine comme "biggest-ceiling bet". Un Qwen plus
grand est le prolongement direct de cette logique -- plus de capacite de perception, pas un
nouvel ajustement de decodage comme les 7 tentatives qui ont echoue cette session.

Cout et garde-fou de session : projection 3.14h/epoch (mesuree, pas estimee). Kaggle plafonne
une session a 12h. MAX_WALL_HOURS=7.5 arrete la boucle AVANT de lancer une epoch qui ferait
depasser la session (le controle se fait entre epochs, chaque epoch est atomique) -- avec cette
marge, ~3 epochs completes tiennent dans une session (9.42h) plus la validation complete finale
(~0.75h estime par analogie au round 3B), laissant une marge de securite reelle. RUN_TEST_INFERENCE
desactive dans ce round (reserve a un kernel d'inference dedie une fois le checkpoint valide) --
meme discipline que le chainage Qwen 3B.

Reprise/chainage : mecanisme identique au 3B (training_meta.json, decroissance geometrique du LR
selon les epochs deja faites) -- ce round est le PREMIER (PREV_EPOCHS=0 si aucun checkpoint
Qwen-7B n'est trouve), les rounds suivants pourront enchainer via le meme dataset_sources que le
3B (checkpoint mirroir a publier apres validation).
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
# Qwen2.5-VL-7B-Instruct -- premier round de fine-tuning LoRA (4-bit NF4)

Suite au smoke-test reussi (VRAM pic 11.88/15.6 Go, gradient sain, ~1.5s/pas). Round chaine avec
garde-fou de duree (MAX_WALL_HOURS=7.5, ~3 epochs completes attendues dans cette session).
Attache `barbados-htr-data`. Necessite internet (telechargement HF Hub, 7B).
""")

md("## Setup (torch preinstalle Kaggle, PAS de retrogradation -- voir smoke-test)")

code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.49.0", "accelerate", "peft",
                "bitsandbytes>=0.43.0", "qwen-vl-utils[decord]"], check=True)
""")

code("""
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import json as _json, time, random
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

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MAX_PIXELS = 1024 * 768
MIN_PIXELS = 256 * 28
EPOCHS = 4                # cible -- le garde-fou de duree tranchera le nombre reel realise
LR = 1e-4
GRAD_ACCUM = 8
LORA_R = 16
LORA_ALPHA = 32
NUM_BEAMS = 4
LENGTH_PENALTY = 0.8
QUICK_VAL_N = 150
MAX_NEW_TOKENS = 160
MAX_WALL_HOURS = 7.5       # voir docstring du generateur pour le calcul de marge de session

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

md("## Split train/val (identique au reste du projet, val fige 475 lignes)")

code(f"""
BAD_IDS = {{"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}}

train_full_df = pd.read_csv(f"{{DATA_DIR}}/Train.csv")
train_full_df.columns = [c.strip().lstrip("\\ufeff") for c in train_full_df.columns]
train_full_df = train_full_df[~train_full_df.ID.isin(BAD_IDS)].reset_index(drop=True)

FROZEN_VAL_IDS = {FROZEN_VAL_IDS!r}
val_df = train_full_df[train_full_df.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
train_df = train_full_df[~train_full_df.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
print("train:", len(train_df), " val:", len(val_df))
""")

md("""
## Reprise de checkpoint (chainage, meme mecanisme que le 3B)

Premier round : aucun checkpoint Qwen-7B a trouver normalement (PREV_EPOCHS=0). Les rounds
suivants pourront reprendre depuis un dataset mirroir publie apres validation de ce round.
""")

code("""
CKPT_DIR = None
for candidate in ("adapter_config.json",):
    try:
        found = find_dir_with(candidate)
        last_sibling = os.path.join(os.path.dirname(found), "qwen7b_lora_last")
        CKPT_DIR = last_sibling if os.path.isdir(last_sibling) else found
    except FileNotFoundError:
        pass
print("Resume checkpoint:", CKPT_DIR or "aucun -- entrainement depuis le modele de base (round 1)")
""")

md("## Chargement quantifie 4-bit NF4 + LoRA (config validee par le smoke-test)")

code("""
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map={"": 0}, attn_implementation="sdpa",
)
torch.cuda.empty_cache()
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model.config.use_cache = False

LM_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

def build_target_modules(m, include_vision=False):
    lm_names, vis_names = [], []
    for name, mod in m.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        is_vision = "visual" in name or "vision" in name
        if is_vision:
            if leaf in ("qkv", "proj", "fc1", "fc2"):
                vis_names.append(name)
        elif leaf in LM_TARGETS:
            lm_names.append(name)
    print(f"modules LM cibles     : {len(lm_names)}")
    print(f"modules vision cibles : {len(vis_names)} (tour vision gelee)")
    return lm_names + (vis_names if include_vision else [])

PREV_EPOCHS, PREV_BEST_CER = 0, float("inf")
if CKPT_DIR:
    meta_path = os.path.join(CKPT_DIR, "training_meta.json")
    if os.path.exists(meta_path):
        _meta = _json.load(open(meta_path))
        PREV_EPOCHS = _meta.get("total_epochs_trained", 0)
        PREV_BEST_CER = _meta.get("best_cer", float("inf"))
    model = PeftModel.from_pretrained(model, CKPT_DIR, is_trainable=True)
    print(f"Resumed adapter: {PREV_EPOCHS} prior epochs, best_cer so far {PREV_BEST_CER:.4f}")
else:
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none",
        target_modules=build_target_modules(model, include_vision=False),
        task_type="CAUSAL_LM",
    ))
model.print_trainable_parameters()
print(f"VRAM apres LoRA : {torch.cuda.memory_allocated()/1e9:.2f} Go")
""")

md("## Donnees : chat-format, meme recette d'augmentation que le 3B")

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
""")

md("## Fonctions d'evaluation")

code("""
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

md("## Garde-fou de duree : mesure le cout reel AVANT de s'engager sur EPOCHS complets")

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
    pixel_values = ex["pixel_values"].to(DEVICE)
    image_grid_thw = ex["image_grid_thw"].to(DEVICE)
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels,
                pixel_values=pixel_values, image_grid_thw=image_grid_thw)
    (out.loss / GRAD_ACCUM).backward()
    done += 1

for p in model.parameters():  # decharge les gradients de warmup sans les appliquer
    if p.grad is not None:
        p.grad = None

sec_per_step = (time.time() - t_warm) / max(done, 1)
projected_epoch_hours = sec_per_step * len(train_df) / 3600
projected_total_hours = projected_epoch_hours * EPOCHS
print(f"warmup: {done} steps reels, {sec_per_step:.2f}s/step")
print(f"projection : {projected_epoch_hours:.2f}h/epoch, {projected_total_hours:.2f}h pour {EPOCHS} epochs")
print(f"MAX_WALL_HOURS={MAX_WALL_HOURS} -- arretera la boucle entre deux epochs si depasse")
if projected_epoch_hours > MAX_WALL_HOURS:
    raise RuntimeError(
        f"UNE SEULE epoch ({projected_epoch_hours:.2f}h) depasse deja MAX_WALL_HOURS -- "
        "config non viable en l'etat, ne pas lancer la boucle complete.")
""")

md("## Boucle d'entrainement (chainee, garde-fou de duree entre epochs)")

code("""
EFFECTIVE_LR = max(1e-5, LR * (0.7 ** PREV_EPOCHS))
print(f"LR effectif : {EFFECTIVE_LR:.2e} (base {LR:.0e}, {PREV_EPOCHS} epochs deja faites)")

optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=EFFECTIVE_LR)
total_steps = (len(train_df) // GRAD_ACCUM) * EPOCHS
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
LR_WARMUP_OPT_STEPS = 50
_opt_step_count = 0

best_cer = PREV_BEST_CER
t_start = time.time()
epochs_done_this_round = 0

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
        pixel_values = ex["pixel_values"].to(DEVICE)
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
    epochs_done_this_round += 1

    if val_cer < best_cer:
        best_cer = val_cer
        model.save_pretrained(f"{OUT_DIR}/qwen7b_lora_best")
        print(f"  -> new best, saved (CER {best_cer:.4f})")

    model.save_pretrained(f"{OUT_DIR}/qwen7b_lora_last")
    _json.dump({"total_epochs_trained": global_epoch, "best_cer": best_cer},
               open(f"{OUT_DIR}/qwen7b_lora_last/training_meta.json", "w"))

    elapsed_h = (time.time() - t_start) / 3600
    print(f"  temps ecoule ce round : {elapsed_h:.2f}h")
    if elapsed_h > MAX_WALL_HOURS:
        print(f"MAX_WALL_HOURS={MAX_WALL_HOURS} atteint apres {epochs_done_this_round} epoch(s) -- arret propre")
        break

TOTAL_EPOCHS_TRAINED = PREV_EPOCHS + epochs_done_this_round
print(f"\\nEpochs cumulees : {TOTAL_EPOCHS_TRAINED}, best_cer {best_cer:.4f}")
""")

md("## Validation complete (475 lignes, metrique officielle 0.5*CER+0.5*WER)")

code("""
if os.path.isdir(f"{OUT_DIR}/qwen7b_lora_best"):
    _score_from = f"{OUT_DIR}/qwen7b_lora_best"
elif CKPT_DIR is not None:
    _score_from = CKPT_DIR
else:
    _score_from = f"{OUT_DIR}/qwen7b_lora_last"
print("Scoring depuis :", _score_from)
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
print(f"\\nQwen2.5-VL-7B LoRA  val CER {cer_w:.4f}  WER {wer_w:.4f}  final {final:.4f}")
print("(reference Qwen 3B production : final 0.1128 ; vote4 production : ~0.1017)")

pd.DataFrame(val_preds, columns=["ID", "Target"]).to_csv(f"{OUT_DIR}/qwen7b_val_preds.csv", index=False)
print("ecrit qwen7b_val_preds.csv -- PAS de decodage test dans ce round (voir docstring), "
      "inference dediee une fois ce checkpoint valide par hold-out+bootstrap")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen7b_finetune" / "qwen7b_finetune.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
