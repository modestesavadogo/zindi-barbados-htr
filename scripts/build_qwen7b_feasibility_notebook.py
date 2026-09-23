"""Genere notebooks/qwen7b_feasibility/qwen7b_feasibility.ipynb : SMOKE-TEST de faisabilite pour
Qwen2.5-VL-7B-Instruct en LoRA quantifie 8-bit sur T4, AVANT tout engagement d'un round complet.

Contexte strategique : relecture de STRATEGY.md, diagnostic deja etabli avant cette session --
oracle sur le 24-best du beam CRNN : 0.0865 CER (vs 0.1195 top-1), soit public~=0.907 MEME AVEC
UN DECODEUR PARFAIT. Dans 65% des erreurs, la bonne reponse n'est dans AUCUNE hypothese -- jamais
percue, pas juste mal choisie. C'est le "verrou perceptif" qui explique pourquoi 7 interventions
consecutives cote decodage/ensemble/donnees marginales (TrOCR, TRIDIS, casse, pseudo-labeling x2)
ont toutes echoue cette session : aucune ne touchait au bon levier. Qwen a ete choisi a l'origine
comme "biggest-ceiling bet" precisement pour cette raison -- passer a un Qwen plus grand est le
prolongement direct de cette meme logique, pas un nouveau pari au hasard.

Pourquoi la quantification 8-bit est maintenant EXPLOITABLE (elle ne l'etait pas avant) :
la raison historique d'eviter bitsandbytes etait le risque d'assignation GPU Pascal/P100 (pas de
support quantification correct) -- mais tous les runs recents de cette session ciblent
explicitement T4 (Turing, sm_75) via machine_shape dans kernel-metadata.json, et T4 supporte bien
bitsandbytes. Qwen2.5-VL-7B-Instruct en fp16 (~14 Go) ne tient pas sur les 16 Go d'un T4 avec
marge pour l'entrainement -- la quantification 8-bit (~7 Go de poids) est necessaire, pas
optionnelle, pour que ce pari soit tentable du tout.

CE NOTEBOOK NE FAIT PAS DE ROUND D'ENTRAINEMENT COMPLET. Il verifie, dans l'ordre : (1) le
chargement quantifie tient en memoire, (2) LoRA s'applique correctement par-dessus, (3) un
forward+backward reel sur de vraies donnees (pas des tenseurs aleatoires) produit une perte finie
et un gradient sain, (4) mesure la VRAM de pic et le temps par pas pour projeter le cout reel
d'un round complet AVANT de s'engager dessus -- exactement la discipline deja appliquee a chaque
autre modele cette session (TrOCR, TRIDIS, modele de casse).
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
# Smoke-test de faisabilite : Qwen2.5-VL-7B-Instruct, LoRA 8-bit sur T4

**Ce notebook ne fait PAS de round d'entrainement complet.** Il verifie que le chargement
quantifie + LoRA tient en memoire sur un T4 (16 Go), qu'un forward+backward reel sur de vraies
donnees produit un gradient sain, et mesure le cout reel (VRAM pic, temps/pas) pour decider,
sur preuve et pas sur intuition, si un round complet est jouable avant d'y engager du quota GPU.

Attache `barbados-htr-data`. Necessite internet pour le telechargement HF Hub (7B, plus gros que
le 3B deja utilise -- premier telechargement plus long).
""")

md("""
## Setup : PAS de retrogradation torch (correctif apres 1er essai)

Le pin `torch==2.4.1+cu118` des notebooks Qwen 3B existants etait un contournement SPECIFIQUE
au risque d'assignation GPU Pascal/P100 (kernels manquants pour sm_60 dans le build par defaut).
Sur T4 (sm_75, cible explicite ici), ce contournement est inutile -- et s'est revele
CONTRE-PRODUCTIF : le code de quantification bitsandbytes de `transformers` recent appelle
`nn.Module.set_submodule` (ajoute dans PyTorch 2.3+), absent de torch 2.4.1 tel qu'installe ici
la premiere fois (`AttributeError: ... object has no attribute 'set_submodule'`, echec au
chargement, avant meme le smoke-test). Le torch preinstalle par Kaggle est deja recent (>=2.6,
confirme par les notebooks TRIDIS/TrOCR de cette session qui l'utilisent tel quel) -- on le
garde donc SANS le retrograder, on installe seulement les paquets manquants par-dessus.
""")

code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.49.0", "accelerate", "peft",
                "bitsandbytes>=0.43.0", "qwen-vl-utils[decord]"], check=True)
""")

code("""
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"  # reduit la fragmentation --
                                                                  # suggere par le message OOM du
                                                                  # 2e essai, doit etre positionne
                                                                  # AVANT toute allocation CUDA
import time, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

random.seed(42); np.random.seed(42); torch.manual_seed(42)

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MAX_PIXELS = 1024 * 768
MIN_PIXELS = 256 * 28

print("torch:", torch.__version__, " arch list:", torch.cuda.get_arch_list())
_tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
assert _tv >= (2, 3), (
    f"torch {torch.__version__} < 2.3 -- nn.Module.set_submodule (requis par la quantification "
    "bitsandbytes de transformers recent) n'existe pas avant torch 2.3. Ne PAS retrograder vers "
    "2.4.1+cu118 ici (c'etait le bug du 1er essai) -- verifier plutot pourquoi le torch "
    "preinstalle de Kaggle serait si ancien.")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert torch.cuda.is_available(), "GPU requis pour ce smoke-test (quantification 8-bit)"
cc = torch.cuda.get_device_capability()
sm = f"sm_{cc[0]}{cc[1]}"
print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc} ({sm})")
assert sm in torch.cuda.get_arch_list(), f"pas de kernels compiles pour {sm}"
total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"VRAM totale : {total_vram_gb:.1f} Go")
if "T4" not in torch.cuda.get_device_name():
    print(f"ATTENTION : GPU attendu T4, obtenu {torch.cuda.get_device_name()} -- "
          "la quantification 8-bit peut se comporter differemment sur un autre GPU.")

import bitsandbytes
print("bitsandbytes:", bitsandbytes.__version__)
""")

md("""
## Chargement quantifie 4-bit NF4 + LoRA (correctif apres OOM sur 8-bit)

**2e correctif** : la quantification 8-bit chargeait (9.79 Go) mais l'etape de preparation LoRA
(`prepare_model_for_kbit_training`, qui remonte les LayerNorm en fp32) a echoue OOM en demandant
2.03 Go de plus alors qu'il ne restait que 520 Mo libres sur les 14.56 Go du T4 -- manque
d'environ 2 Go, pas une impossibilite de fond. La quantification **4-bit NF4 avec double
quantification** (recette QLoRA standard, precisement concue pour ce type de contrainte) reduit
le poids du modele de ~7 Go a ~3.5 Go, ce qui doit degager assez de marge.

`prepare_model_for_kbit_training` (peft) : helper standard QLoRA -- caste les LayerNorm en
fp32, gere le gradient checkpointing compatible avec les poids quantifies. Reutilise le meme
mecanisme de selection de modules LoRA (`build_target_modules`) que le notebook 3B existant,
tour vision gelee par defaut (coherent avec la config de production).
""")

code("""
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

t_load = time.time()
processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map={"": 0}, attn_implementation="sdpa",
)
print(f"modele charge en {time.time()-t_load:.0f}s")
print(f"VRAM apres chargement : {torch.cuda.memory_allocated()/1e9:.2f} Go alloues, "
      f"{torch.cuda.memory_reserved()/1e9:.2f} Go reserves")
torch.cuda.empty_cache()  # limite la fragmentation avant l'etape de cast fp32 qui a OOM au 2e essai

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

model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    target_modules=build_target_modules(model, include_vision=False),
    task_type="CAUSAL_LM",
))
model.print_trainable_parameters()
print(f"VRAM apres LoRA : {torch.cuda.memory_allocated()/1e9:.2f} Go alloues")
""")

md("## Donnees reelles (pas de tenseurs aleatoires) -- meme encodage que le notebook 3B")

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

def encode_example(image_id, target_text):
    image = load_rgb(image_id)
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

train_df = pd.read_csv(f"{DATA_DIR}/Train.csv")
train_df.columns = [c.strip().lstrip("\\ufeff") for c in train_df.columns]
sample_rows = train_df.sample(5, random_state=42)
print(f"{len(sample_rows)} exemples reels charges pour le smoke-test")
""")

md("""
## Smoke-test : 3 pas reels (forward + backward + optimizer.step), mesure VRAM pic et temps/pas

Meme discipline que tous les autres smoke-tests de cette session : appelle un VRAI
`optimizer.step()` (pas juste `backward()`) pour forcer l'allocation de l'etat AdamW persistant
-- c'est le moment de pic memoire reel, pas le simple forward.
""")

code("""
optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
model.train()
torch.cuda.reset_peak_memory_stats()

step_times = []
for _i, (_, row) in enumerate(sample_rows.iterrows()):
    t0 = time.time()
    ex = encode_example(row.ID, str(row.Target))
    input_ids = ex["input_ids"].unsqueeze(0).to(DEVICE)
    attention_mask = ex["attention_mask"].unsqueeze(0).to(DEVICE)
    labels = ex["labels"].unsqueeze(0).to(DEVICE)
    pixel_values = ex["pixel_values"].to(DEVICE)
    image_grid_thw = ex["image_grid_thw"].to(DEVICE)

    optimizer.zero_grad()
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels,
                pixel_values=pixel_values, image_grid_thw=image_grid_thw)
    assert torch.isfinite(out.loss), f"perte non-finie au pas {_i} : {out.loss}"
    out.loss.backward()
    grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), 1.0)
    optimizer.step()

    dt = time.time() - t0
    step_times.append(dt)
    healthy = np.isfinite(grad_norm) and grad_norm > 0
    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    print(f"  pas {_i}: loss={out.loss.item():.4f}  grad_norm={grad_norm:.4f}  "
          f"healthy={healthy}  temps={dt:.1f}s  VRAM_pic={peak_vram:.2f} Go")
    assert healthy, f"smoke-test echoue au pas {_i}"

print(f"\\nSMOKE-TEST REUSSI : {len(step_times)} pas reels, aucun OOM, gradient sain a chaque pas")
print(f"VRAM pic observee : {torch.cuda.max_memory_allocated()/1e9:.2f} Go / "
      f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} Go disponibles")
print(f"temps moyen/pas : {np.mean(step_times):.1f}s (vs Qwen 3B fp16 mesure precedemment : "
      f"voir warmup du round pseudo-labeling)")
""")

md("""
## Projection du cout d'un round complet (avant tout engagement)

Extrapole le temps d'une epoch complete (3621 lignes) a partir du temps/pas mesure ci-dessus,
pour decider EN CONNAISSANCE DE CAUSE si un round de fine-tuning complet est raisonnable avant
de le lancer -- pas de round lance depuis ce notebook.
""")

code("""
N_TRAIN = 3621  # taille du train_split habituel (hors val fige, hors BAD_IDS)
avg_step_time = np.mean(step_times)
projected_epoch_hours = avg_step_time * N_TRAIN / 3600
print(f"temps moyen par exemple : {avg_step_time:.2f}s")
print(f"projection pour 1 epoch complete ({N_TRAIN} lignes) : {projected_epoch_hours:.2f}h")
print(f"projection pour 4 epochs (comme le round initial 3B) : {projected_epoch_hours*4:.2f}h")
print(f"\\nVRAM pic {torch.cuda.max_memory_allocated()/1e9:.2f} Go / "
      f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} Go -- "
      f"marge de {(torch.cuda.get_device_properties(0).total_memory/1e9 - torch.cuda.max_memory_allocated()/1e9):.2f} Go")
print("\\nDECISION A PRENDRE SUR CES CHIFFRES : lancer un round complet seulement si la "
      "projection tient dans le budget GPU disponible ET si la marge VRAM est suffisante "
      "pour absorber la variabilite entre exemples (lignes plus larges que la moyenne).")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen7b_feasibility" / "qwen7b_feasibility.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
