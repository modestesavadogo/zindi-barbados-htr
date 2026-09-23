"""Genere des notebooks Qwen2.5-VL-3B LoRA pour LIGNAGES INDEPENDANTS (from scratch, autre seed).

Motivation (cf. STRATEGY.md, record 0.90876902) : en arbitrage par ligne, ce qui rapporte est
l'INDEPENDANCE du lignage (le candidat `production`, lignage distinct, a apporte +0.002 alors que
`soup`, derive de record+v1, n'apportait rien). On fabrique donc de nouveaux lignages a partir du
modele de base, avec un autre seed / une autre recette de donnees.

Chaque lignage = 5 epochs en 2 sessions Kaggle (< 12h chacune) :
  session 1 : epochs 1-3 (LR pic 1e-4, warmup 50 pas, cosine sur la session)
  session 2 : epochs 4-5 (LR pic 1e-4*0.7^3, meme schema) + inference val (si hold-out) + test
La session 2 reprend la sortie de la session 1 via `kernel_sources` (pas d'upload/partage).

Lignages :
  x1 : seed 7,  val fige TENU A L'ECART (475 lignes)  -> predictions val NON contaminees, donc on
       pourra valider rigoureusement les mecanismes d'arbitrage (hold-out + bootstrap).
  y1 : seed 11, entrainement integral (4096 lignes) + 1000 lignes StackMix natif des le depart.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from frozen_val_ids import FROZEN_VAL_IDS  # noqa: E402

TEMPLATE = r'''
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch==2.4.1", "torchvision==0.19.1",
                "--index-url", "https://download.pytorch.org/whl/cu118"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch==2.4.1", "torchvision==0.19.1",
                "transformers>=4.49.0", "accelerate", "peft", "qwen-vl-utils[decord]"], check=True)
'''

CONFIG_AND_IMPORTS = r'''
import os, re, json, time, random
import numpy as np
import pandas as pd
import torch
from PIL import Image

LINEAGE = "@@LINEAGE@@"
SESSION = @@SESSION@@
SEED = @@SEED@@
HOLD_OUT_VAL = @@HOLD_OUT@@
N_STACKMIX = @@N_STACKMIX@@
EPOCHS_THIS_SESSION = @@EPOCHS@@
BASE_LR = 1e-4
LR_DECAY_PER_EPOCH = 0.7
RUN_INFERENCE = @@RUN_INFERENCE@@
MAX_TRAIN_HOURS = @@MAX_TRAIN_HOURS@@

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"
if N_STACKMIX > 0:
    STACKMIX_DIR = find_dir_with("stackmix_train.csv")
    STACKMIX_IMAGE_DIR = f"{STACKMIX_DIR}/images"

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MAX_PIXELS = 1024 * 768
MIN_PIXELS = 256 * 28
GRAD_ACCUM = 8
LORA_R, LORA_ALPHA = 16, 32
NUM_BEAMS, LENGTH_PENALTY, MAX_NEW_TOKENS = 4, 0.8, 160

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch:", torch.__version__, " arch list:", torch.cuda.get_arch_list())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    _t = torch.randn(4, 4, device=DEVICE, dtype=torch.float16); _ = (_t @ _t).sum().item()
    print("CUDA kernel smoke test OK")
import importlib.util
assert importlib.util.find_spec("torchao") is None, "torchao encore installe"
print(f"lignage={LINEAGE} session={SESSION} seed={SEED} hold_out_val={HOLD_OUT_VAL} "
      f"n_stackmix={N_STACKMIX} epochs={EPOCHS_THIS_SESSION}")
'''

DATA_CELL = r'''
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}
FROZEN_VAL_IDS = @@FROZEN@@

train_full_df = pd.read_csv(f"{DATA_DIR}/Train.csv")
train_full_df.columns = [c.strip().lstrip("﻿") for c in train_full_df.columns]
train_full_df = train_full_df[~train_full_df.ID.isin(BAD_IDS)].reset_index(drop=True)

if HOLD_OUT_VAL:
    val_df = train_full_df[train_full_df.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
    real_df = train_full_df[~train_full_df.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
    assert len(val_df) == 475, len(val_df)
else:
    val_df = None
    real_df = train_full_df.copy()
real_df = real_df[["ID", "Target"]].copy()
real_df["image_dir"] = IMAGE_DIR

if N_STACKMIX > 0:
    sm_df = pd.read_csv(f"{STACKMIX_DIR}/stackmix_train.csv")
    sm_df = sm_df.sample(n=min(N_STACKMIX, len(sm_df)), random_state=SEED)[["ID", "Target"]].copy()
    sm_df["image_dir"] = STACKMIX_IMAGE_DIR
    train_df = pd.concat([real_df, sm_df], ignore_index=True)
else:
    train_df = real_df
print(f"train : {len(train_df)} lignes ({len(real_df)} reelles + {len(train_df)-len(real_df)} StackMix natif)"
      + (f"  val tenu a l'ecart : {len(val_df)}" if HOLD_OUT_VAL else "  (entrainement integral, pas de val)"))
'''

MODEL_CELL = r'''
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model, PeftModel

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map=None, attn_implementation="sdpa").to(DEVICE)
model.gradient_checkpointing_enable()
model.config.use_cache = False

LM_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
def build_target_modules(m):
    names = []
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] in LM_TARGETS \
                and "visual" not in name and "vision" not in name:
            names.append(name)
    print(f"modules LM cibles : {len(names)} (tour vision gelee)")
    return names

PREV_EPOCHS = 0
if SESSION > 1:
    CKPT_DIR = find_dir_with("adapter_config.json")
    meta = json.load(open(os.path.join(CKPT_DIR, "training_meta.json")))
    PREV_EPOCHS = meta["total_epochs_trained"]
    assert meta.get("lineage") == LINEAGE, f"checkpoint d'un autre lignage : {meta}"
    model = PeftModel.from_pretrained(model, CKPT_DIR, is_trainable=True)
    print(f"reprise de {CKPT_DIR} : {PREV_EPOCHS} epochs deja faites (lignage {LINEAGE})")
else:
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none",
        target_modules=build_target_modules(model), task_type="CAUSAL_LM"))
    print("adaptateur LoRA neuf (from scratch)")
model.print_trainable_parameters()
'''

DATA_FUNCS = r'''
from qwen_vl_utils import process_vision_info
import cv2

PROMPT = ("Transcribe this handwritten historical document line exactly as written, preserving "
          "original spelling and any markup symbols (^ _ | ~). Output only the transcription, "
          "nothing else.")

def load_rgb(image_id, image_dir=IMAGE_DIR):
    img = cv2.imread(f"{image_dir}/{image_id}.jpg", cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"{image_dir}/{image_id}.jpg")
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return Image.fromarray(img).convert("RGB")

def build_messages(image, target_text=None):
    user_msg = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}
    return [user_msg] if target_text is None else [user_msg, {"role": "assistant", "content": target_text}]

def encode_example(image_id, target_text, image_dir=IMAGE_DIR):
    image = load_rgb(image_id, image_dir)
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
    return {"input_ids": input_ids, "attention_mask": full_enc["attention_mask"][0], "labels": labels,
            "pixel_values": full_enc["pixel_values"], "image_grid_thw": full_enc["image_grid_thw"]}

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
    image = load_rgb(image_id, image_dir)
    messages = build_messages(image)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    enc = processor(text=[text], images=image_inputs, return_tensors="pt").to(DEVICE)
    out_ids = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=NUM_BEAMS,
                             length_penalty=LENGTH_PENALTY, no_repeat_ngram_size=6)
    return processor.decode(out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def step_on(ex):
    return model(input_ids=ex["input_ids"].unsqueeze(0).to(DEVICE),
                 attention_mask=ex["attention_mask"].unsqueeze(0).to(DEVICE),
                 labels=ex["labels"].unsqueeze(0).to(DEVICE),
                 pixel_values=ex["pixel_values"].to(DEVICE, dtype=torch.float16),
                 image_grid_thw=ex["image_grid_thw"].to(DEVICE))
'''

SMOKE_CELL = r'''
model.train()
t_warm = time.time(); done = failed = 0
for row in train_df.sample(frac=1.0, random_state=SEED).itertuples():
    if done >= 20:
        break
    try:
        ex = encode_example(row.ID, str(row.Target), row.image_dir)
    except Exception as exc:
        failed += 1
        print(f"  [smoke skip] {row.ID}: {exc}")
        if failed >= 20:
            raise RuntimeError("encode_example echoue sur 20 exemples consecutifs -- arret avant d'engager le GPU")
        continue
    (step_on(ex).loss / GRAD_ACCUM).backward()
    done += 1
for p in model.parameters():
    p.grad = None
sec_per_line = (time.time() - t_warm) / max(done, 1)
proj_epoch_h = sec_per_line * len(train_df) / 3600
print(f"smoke-test OK : {sec_per_line:.2f}s/ligne -> {proj_epoch_h:.2f}h/epoch, "
      f"{proj_epoch_h*EPOCHS_THIS_SESSION:.2f}h pour {EPOCHS_THIS_SESSION} epochs")
'''

TRAIN_CELL = r'''
PEAK_LR = BASE_LR * (LR_DECAY_PER_EPOCH ** PREV_EPOCHS)
print(f"LR de pic : {PEAK_LR:.2e} (PREV_EPOCHS={PREV_EPOCHS})")
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=PEAK_LR)
total_steps = (len(train_df) // GRAD_ACCUM) * EPOCHS_THIS_SESSION
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
WARMUP_STEPS = 50
opt_steps = 0
t_start = time.time()
epochs_done = 0

for epoch in range(1, EPOCHS_THIS_SESSION + 1):
    global_epoch = PREV_EPOCHS + epoch
    model.train()
    order = train_df.sample(frac=1.0, random_state=SEED + global_epoch).reset_index(drop=True)
    t0, total_loss, n_steps = time.time(), 0.0, 0
    optimizer.zero_grad()
    for i, row in enumerate(order.itertuples()):
        try:
            ex = encode_example(row.ID, str(row.Target), row.image_dir)
        except Exception as exc:
            print(f"  [skip] {row.ID}: {exc}")
            continue
        out = step_on(ex)
        (out.loss / GRAD_ACCUM).backward()
        total_loss += out.loss.item(); n_steps += 1
        if n_steps % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt_steps += 1
            if opt_steps <= WARMUP_STEPS:
                for g in optimizer.param_groups:
                    g["lr"] = PEAK_LR * opt_steps / WARMUP_STEPS
            optimizer.step()
            if opt_steps > WARMUP_STEPS:
                scheduler.step()
            optimizer.zero_grad()
        if (i + 1) % 400 == 0:
            print(f"  epoch {global_epoch} [{i+1}/{len(order)}] avg_loss {total_loss/max(n_steps,1):.4f} "
                  f"lr={optimizer.param_groups[0]['lr']:.2e} ({time.time()-t0:.0f}s)")
    if n_steps < 0.5 * len(order):
        raise RuntimeError(f"epoch {global_epoch} : seulement {n_steps}/{len(order)} exemples encodes")
    print(f"epoch {global_epoch} avg_loss {total_loss/max(n_steps,1):.4f} ({time.time()-t0:.0f}s)")
    epochs_done += 1
    ckpt = f"{OUT_DIR}/qwen_lineage_{LINEAGE}_last"
    model.save_pretrained(ckpt)
    json.dump({"total_epochs_trained": PREV_EPOCHS + epochs_done, "lineage": LINEAGE, "seed": SEED,
               "hold_out_val": HOLD_OUT_VAL, "n_stackmix": N_STACKMIX}, open(f"{ckpt}/training_meta.json", "w"))
    elapsed_h = (time.time() - t_start) / 3600
    print(f"  checkpoint ecrit ({PREV_EPOCHS + epochs_done} epochs cumulees), {elapsed_h:.2f}h ecoulees")
    if elapsed_h > MAX_TRAIN_HOURS:
        print(f"MAX_TRAIN_HOURS={MAX_TRAIN_HOURS} atteint -- arret propre apres cette epoch")
        break
print("epochs cumulees :", PREV_EPOCHS + epochs_done)
'''

INFER_CELL = r'''
if not RUN_INFERENCE:
    print("inference desactivee pour cette session (session intermediaire) -- checkpoint seul")
else:
    model.eval()
    model.config.use_cache = True
    if HOLD_OUT_VAL:
        t0, preds, ced, cl, wed, wl = time.time(), [], 0, 0, 0, 0
        for i, row in enumerate(val_df.itertuples()):
            p = generate_text(row.ID)
            preds.append((row.ID, p))
            ref = str(row.Target)
            ced += edit_distance(list(p), list(ref)); cl += max(len(ref), 1)
            wed += edit_distance(p.split(), ref.split()); wl += max(len(ref.split()), 1)
            if (i + 1) % 100 == 0:
                print(f"  val {i+1}/{len(val_df)} ({time.time()-t0:.0f}s)")
        cer, wer = ced / cl, wed / wl
        print(f"VAL (475, non contamine) : CER {cer:.4f} WER {wer:.4f} final {0.5*cer+0.5*wer:.4f}")
        pd.DataFrame(preds, columns=["ID", "Target"]).to_csv(f"{OUT_DIR}/qwen_{LINEAGE}_val_preds.csv", index=False)

    test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
    test_df.columns = [c.strip().lstrip("﻿") for c in test_df.columns]
    ids, outs, t0 = [], [], time.time()
    for i, row in enumerate(test_df.itertuples()):
        outs.append(generate_text(row.ID)); ids.append(row.ID)
        if (i + 1) % 100 == 0:
            print(f"  test {i+1}/{len(test_df)} ({time.time()-t0:.0f}s)")
    sub = pd.DataFrame({"ID": ids, "Target": outs})
    sample_sub = pd.read_csv(f"{DATA_DIR}/SampleSubmission.csv")
    sub = sample_sub[["ID"]].merge(sub, on="ID", how="left")
    sub["Target"] = sub["Target"].fillna("")
    sub.to_csv(f"{OUT_DIR}/submission.csv", index=False)
    sub.to_csv(f"{OUT_DIR}/qwen_{LINEAGE}_test_preds.csv", index=False)
    print(sub.shape, "lignes ecrites")
'''

SESSIONS = [
    # nom, compte, lignage, session, seed, hold_out, n_stackmix, epochs, inference, max_train_h, datasets, kernel_sources
    dict(name="x1-s1", owner="daniokodan", lineage="x1", session=1, seed=7, hold_out=True, n_stackmix=0,
         epochs=3, inference=False, max_train_h=10.5, sources=["barbados-htr-data"], kernels=[]),
    dict(name="x1-s2", owner="daniokodan", lineage="x1", session=2, seed=7, hold_out=True, n_stackmix=0,
         epochs=2, inference=True, max_train_h=8.0, sources=["barbados-htr-data"],
         kernels=["daniokodan/barbados-lineage-x1-s1"]),
    dict(name="y1-s1", owner="modestesavadogomaths", lineage="y1", session=1, seed=11, hold_out=False,
         n_stackmix=1000, epochs=3, inference=False, max_train_h=10.5,
         sources=["barbados-htr-data", "barbados-stackmix-native"], kernels=[]),
    dict(name="y1-s2", owner="modestesavadogomaths", lineage="y1", session=2, seed=11, hold_out=False,
         n_stackmix=1000, epochs=2, inference=True, max_train_h=8.0,
         sources=["barbados-htr-data", "barbados-stackmix-native"],
         kernels=["modestesavadogomaths/barbados-lineage-y1-s1"]),
]


def cell_code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def cell_md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def build(s):
    cfg = (CONFIG_AND_IMPORTS
           .replace("@@LINEAGE@@", s["lineage"]).replace("@@SESSION@@", str(s["session"]))
           .replace("@@SEED@@", str(s["seed"])).replace("@@HOLD_OUT@@", str(s["hold_out"]))
           .replace("@@N_STACKMIX@@", str(s["n_stackmix"])).replace("@@EPOCHS@@", str(s["epochs"]))
           .replace("@@RUN_INFERENCE@@", str(s["inference"])).replace("@@MAX_TRAIN_HOURS@@", str(s["max_train_h"])))
    data = DATA_CELL.replace("@@FROZEN@@", repr(set(FROZEN_VAL_IDS)))
    cells = [
        cell_md(f"# Lignage independant `{s['lineage']}` -- session {s['session']} (seed {s['seed']})\n\n"
                "From scratch (session 1) ou reprise (session 2). Voir scripts/build_qwen_lineage_notebooks.py."),
        cell_code(TEMPLATE), cell_code(cfg), cell_code(data), cell_code(MODEL_CELL),
        cell_code(DATA_FUNCS), cell_code(SMOKE_CELL), cell_code(TRAIN_CELL), cell_code(INFER_CELL),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
          "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    d = ROOT / "notebooks" / f"qwen_lineage_{s['name'].replace('-', '_')}"
    d.mkdir(parents=True, exist_ok=True)
    fname = f"qwen_lineage_{s['name'].replace('-', '_')}.ipynb"
    (d / fname).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {
        "id": f"{s['owner']}/barbados-lineage-{s['name']}", "title": f"Barbados Lineage {s['name']}",
        "code_file": fname, "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"modestesavadogomaths/{x}" for x in s["sources"]],
        "competition_sources": [], "kernel_sources": s["kernels"],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    src = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    compile(src, fname, "exec")
    print("ok", d, "| syntaxe OK")


if __name__ == "__main__":
    for s in SESSIONS:
        build(s)
