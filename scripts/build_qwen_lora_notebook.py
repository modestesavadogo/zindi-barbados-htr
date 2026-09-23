"""Generates notebooks/qwen_vl_lora/qwen_vl_lora.ipynb: LoRA fine-tunes Qwen2.5-VL-3B-Instruct
for line-level HTR on the Barbados dataset.

Deliberate choices, each grounded in something already learned this session:
- fp16 (not bf16), no bitsandbytes 4-bit quant: this Kaggle account keeps getting assigned a
  Pascal (P100) GPU, which has poor/no support for bf16 or bitsandbytes' quant kernels. Designed
  around that known risk instead of discovering it after another multi-hour run.
- max_pixels capped: our widest image produced 7,160 vision tokens uncapped (verified locally
  earlier) -- too heavy per-sample at batch_size=1 with gradient accumulation.
- Images fed at original (CLAHE-enhanced) resolution, not the CRNN's 96px-height preprocessing --
  Qwen's own dynamic-resolution processor should see the best available source.
- The one confirmed-bad label from the data audit (79tMUVyfIdy3GzkG) is excluded.
- Same group-aware train/val split as the CRNN, so CER/WER are directly comparable.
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
# Qwen2.5-VL-3B-Instruct LoRA fine-tune for Barbados HTR

fp16 + LoRA (no bitsandbytes quantization -- designed around this Kaggle account's Pascal GPU
assignment). Attach `barbados-htr-data`. Needs internet for the HF Hub download.
""")

md("""
## GPU compat fix

Same issue found and fixed in the CRNN notebook: Kaggle's default GPU assignment for this account
is a Tesla P100 (Pascal, sm_60), but the preinstalled PyTorch build in this image only ships
kernels for sm_70+ (it silently dropped Pascal support). Reinstalling a cu118 build restores sm_60
kernels. Pinned again in the second install call so peft/accelerate can't pull a newer torch back
in as a transitive dependency. torchvision is pinned to the release paired with torch==2.4.1
(0.19.1) -- reinstalling torch alone leaves the preinstalled torchvision built against a different
torch ABI, which crashes on import (transformers pulls in torchvision for image resizing).

torchao is explicitly uninstalled, not upgraded. Kaggle's base image ships torchao==0.10.0, which
peft rejects (`is_torchao_available()` finds it present but below its minimum). Any torchao version
peft would accept (>=0.16.0) imports `torch.int1`/etc at module load, which don't exist before
torch~=2.6+ -- incompatible with the sm_60-compatible torch==2.4.1 this GPU needs. But both peft's
and transformers' torchao checks are gated on `find_spec("torchao") is None` (verified in their
source): "not installed" is the clean no-op path, only "installed but too old" hard-errors. We
don't use torchao's quantization features at all, so removing it entirely is the correct fix.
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
VAL_FRAC = 0.12
MAX_PIXELS = 1024 * 768   # plafonne les tokens visuels : patches 14x14 avec merge spatial 2x2,
                          # soit 28x28=784 px par token -> ~1000 tokens à ce budget (et non 4-5k
                          # comme indiqué par erreur auparavant). Contrôle le coût dominant en
                          # mémoire d'activation.
MIN_PIXELS = 256 * 28
EPOCHS = 4
INFERENCE_ONLY = False  # True : saute l'entrainement, decode seulement val+test
LR = 1e-4
GRAD_ACCUM = 8            # effective batch size 8 at per-step batch_size=1
LORA_R = 16
LORA_ALPHA = 32
TRAIN_VISION_TOWER = False  # ROUND 6 : passer à True pour adapter aussi la tour vision.
                          # Hypothèse testée : le plateau observé (0.1458 -> 0.1237 -> 0.1188 ->
                          # 0.1186) viendrait de l'impossibilité d'adapter la PERCEPTION. Avec la
                          # tour vision gelée, le modèle ne peut qu'ajuster son interprétation
                          # linguistique de features visuelles figées -- une limite plausible sur
                          # une écriture secrétaire du 17e s., très éloignée de son pré-entraînement.
NUM_BEAMS = 4             # beam search au décodage (cf. generate_text) -- 5-15% de CER relatif
LENGTH_PENALTY = 0.8      # <1 : nos lignes cibles sont courtes, on décourage la sur-génération
QUICK_VAL_N = 150         # était 60 : avec un CER attendu vers 0.05-0.15, 60 échantillons donnent
                          # +/-0.02-0.04 de bruit d'échantillonnage, soit l'ordre de grandeur de
                          # l'amélioration qu'on cherche à détecter -> la sélection du "best"
                          # checkpoint se faisait donc en partie sur du bruit.
MAX_NEW_TOKENS = 160

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

print("torch:", torch.__version__, " arch list:", torch.cuda.get_arch_list())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    sm = f"sm_{cc[0]}{cc[1]}"
    print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc} ({sm})")
    if cc[0] < 7:
        print("WARNING: pre-Volta GPU detected (Pascal or older) -- fp16 without bitsandbytes "
              "quantization is the deliberate choice here for exactly this case.")
    assert sm in torch.cuda.get_arch_list(), (
        f"Installed PyTorch build has no compiled kernels for {sm} "
        f"(only {torch.cuda.get_arch_list()}) -- the cu118 reinstall above didn't take effect. "
        "Failing fast instead of burning the run on a later CUDA error."
    )
    # Smoke-test an actual kernel launch (arch_list can list a target without it working end-to-end).
    _t = torch.randn(4, 4, device=DEVICE, dtype=torch.float16)
    _ = (_t @ _t).sum().item()
    print("CUDA kernel smoke test OK")
import torchvision
print("torchvision:", torchvision.__version__, "import OK")
import importlib.util
assert importlib.util.find_spec("torchao") is None, "torchao is still installed -- uninstall step failed"
print("torchao: confirmed absent (clean no-op path for peft/transformers)")
print("device:", DEVICE)
""")

md("## Same group-aware split as the CRNN (direct CER/WER comparability), minus the one confirmed-bad label")

code(f"""
BAD_IDS = {{"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}}  # confirmed bad labels (image/text mismatch)

train_full_df = pd.read_csv(f"{{DATA_DIR}}/Train.csv")
train_full_df = train_full_df[~train_full_df.ID.isin(BAD_IDS)].reset_index(drop=True)

# FROZEN val split (475 IDs, generated once by src/split.py) -- NOT a fresh GroupShuffleSplit.
# A fresh split silently shifts whenever anything upstream changes (adding a BAD_ID etc.), which
# makes before/after model comparisons invalid even though they look apples-to-apples. Caught
# this the hard way: a model that looked better on a post-shift val set scored WORSE on the real
# Zindi test set than the model it was meant to replace. This is also what keeps this notebook's
# split identical to the CRNN's for direct comparability -- the whole point of this cell's title.
FROZEN_VAL_IDS = {FROZEN_VAL_IDS!r}
val_df = train_full_df[train_full_df.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
train_df = train_full_df[~train_full_df.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
print("train:", len(train_df), " val:", len(val_df))
""")

md("## Load model + processor (fp16, LoRA on the language-model projections, vision tower frozen)")

md('''
## Checkpoint resume

Each run is time-capped (see the guardrail below) to fit one Kaggle session, so multi-epoch
training happens by chaining runs: attach the previous run's checkpoint dataset (if any) and
continue from it, rather than needing everything to fit in one sitting. Prefers `qwen_lora_last`
(the most recent state, saved every epoch) over `qwen_lora_best` (only saved on CER improvement)
so a resume never loses a run's final progress to a mid-run regression.
''')

code("""
CKPT_DIR = None
for candidate in ("adapter_config.json",):
    try:
        found = find_dir_with(candidate)
        # prefer a sibling "qwen_lora_last" over whatever we happened to find first
        last_sibling = os.path.join(os.path.dirname(found), "qwen_lora_last")
        CKPT_DIR = last_sibling if os.path.isdir(last_sibling) else found
    except FileNotFoundError:
        pass
print("Resume checkpoint:", CKPT_DIR or "none -- training from scratch")
""")

code("""
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model, PeftModel

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map=None,
    # Explicite plutôt que de dépendre du repli automatique : Flash-Attention 2 n'a pas de
    # kernels sm_60 (Pascal), et selon la version de transformers le repli peut être bruyant
    # voire échouer au moment du forward -- c'est-à-dire APRÈS le chargement du modèle. Sur
    # P100, sdpa et eager utilisent tous deux le backend math, donc aucune perte de perf ici.
    attn_implementation="sdpa",
).to(DEVICE)
model.gradient_checkpointing_enable()
model.config.use_cache = False

LM_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_target_modules(m, include_vision):
    \"\"\"Construit la liste EXPLICITE des modules à adapter, par inspection du modèle.

    On n'utilise pas des noms courts type "proj" : peft matche par suffixe, donc "proj"
    capturerait aussi o_proj/q_proj/... du LM et rendrait l'expérience ininterprétable.
    On liste donc les noms complets, en séparant explicitement tour vision et LM.
    \"\"\"
    import torch.nn as nn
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
    print(f"modules LM ciblés     : {len(lm_names)}")
    print(f"modules vision ciblés : {len(vis_names)}"
          f"{' (TOUR VISION GELÉE)' if not include_vision else ''}")
    return lm_names + (vis_names if include_vision else [])


PREV_EPOCHS, PREV_BEST_CER = 0, float("inf")
if CKPT_DIR:
    meta_path = os.path.join(CKPT_DIR, "training_meta.json")
    if os.path.exists(meta_path):
        _meta = json.load(open(meta_path))
        PREV_EPOCHS = _meta.get("total_epochs_trained", 0)
        PREV_BEST_CER = _meta.get("best_cer", float("inf"))

if CKPT_DIR and not TRAIN_VISION_TOWER:
    # Reprise standard : même géométrie d'adaptateur, on recharge simplement les poids LoRA.
    model = PeftModel.from_pretrained(model, CKPT_DIR, is_trainable=True)
    print(f"Resumed adapter: {PREV_EPOCHS} prior epochs, best_cer so far {PREV_BEST_CER:.4f}")
elif CKPT_DIR and TRAIN_VISION_TOWER:
    # On veut AJOUTER des modules (tour vision) à un adaptateur qui n'en avait pas : les clés
    # ne correspondent plus, from_pretrained échouerait. On fusionne donc l'apprentissage
    # accumulé dans les poids de base, puis on repart sur un adaptateur neuf couvrant LM+vision.
    # Les 4 epochs déjà faits ne sont pas perdus : ils vivent désormais dans les poids fusionnés.
    model = PeftModel.from_pretrained(model, CKPT_DIR, is_trainable=False)
    model = model.merge_and_unload()
    print(f"adaptateur précédent ({PREV_EPOCHS} epochs) fusionné dans les poids de base")
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none",
        target_modules=build_target_modules(model, include_vision=True),
        task_type="CAUSAL_LM",
    ))
else:
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none",
        target_modules=build_target_modules(model, include_vision=TRAIN_VISION_TOWER),
        task_type="CAUSAL_LM",
    ))
model.print_trainable_parameters()
""")

md("## Data: chat-format prompt/response pairs, with the prompt portion masked out of the loss")

code("""
from qwen_vl_utils import process_vision_info

PROMPT = ("Transcribe this handwritten historical document line exactly as written, preserving "
          "original spelling and any markup symbols (^ _ | ~). Output only the transcription, "
          "nothing else.")

USE_AUGMENTATION = True  # regularisation contre le surapprentissage constate au round 6
                          # (loss d'entrainement 0.0395 en chute alors que la validation stagne :
                          # signature classique de surapprentissage sur seulement 3621 exemples
                          # reels pour 37M de parametres entrainables). StackMix n'est PAS
                          # reutilisable ici : ses images sont figees a 96px de haut (extraites
                          # du pipeline CRNN), ce qui contredirait le choix delibere de Qwen de
                          # voir les images en resolution native. On applique donc plutot, sur
                          # les images REELLES a leur pleine resolution, exactement la recette
                          # d'augmentation deja validee empiriquement pour le CRNN (rotation+
                          # cisaillement legers, contraste occasionnel, flou leger occasionnel) --
                          # reprise telle quelle plutot que d'en inventer une nouvelle non testee.

# cv2 doit etre importe au niveau MODULE : is_clear_enough() et augment() ci-dessous sont des
# fonctions de module qui le referencent. Tant que l'augmentation etait desactivee, seul
# load_rgb() utilisait cv2 et son import local suffisait ; brancher is_clear_enough() a fait
# lever NameError sur CHAQUE image (round 7 : 3621/3621 skips, avg_loss 0.0000, une heure de
# GPU perdue sans qu'aucun garde-fou ne le signale). D'ou aussi le garde-fou de la cellule
# d'entrainement.
import cv2

# Seuils mesures sur l'ensemble des 4098 images d'entrainement (contraste = ecart-type des
# niveaux de gris, nettete = variance du Laplacien). Un score compose < COMBO_MIN exclut
# l'image de l'augmentation : on ne veut pas deformer/assombrir/flouter davantage des scans
# deja pales, flous ou tachetes -- verifie visuellement que ce score separe bien les images
# nettes des images degradees (papier taché, encre effacee) avant de fixer ce seuil.
MEDIAN_CONTRAST = 32.217
MEDIAN_SHARPNESS = 1485.983
COMBO_MIN = 1.2  # exclut ~28% des images (les plus pales/floues) de l'augmentation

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
    # CLAHE-enhanced, ORIGINAL resolution -- Qwen's own dynamic-resolution processor should see
    # the best available source, not the CRNN pipeline's 96px-height downsample.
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

md("## Training loop (manual, batch_size=1 with gradient accumulation -- per-sample vision token counts are too variable to batch naively)")

code("""
# Le chaînage de runs recrée l'optimiseur à chaque fois : sans correction, le LR REMONTE à sa
# valeur initiale (1e-4) à chaque round et le cosine redescend sur ce seul epoch -- un "warm
# restart" involontaire, bien trop agressif sur un modèle déjà convergé. Symptôme observé au
# round 4 : la loss stagnait puis remontait dans le round (0.15 -> 0.17) alors que la loss de
# départ, elle, baissait bien d'un round à l'autre (1.20 -> 0.46 -> 0.28 -> 0.15).
# Correctif 1 : décroissance géométrique du LR selon le nombre d'epochs déjà accumulés.
if TRAIN_VISION_TOWER and CKPT_DIR:
    # Cas particulier : l'adaptateur vient d'être recréé de zéro (fusion + nouveaux modules
    # vision). Ses paramètres sont donc à leur initialisation, et la décroissance basée sur
    # PREV_EPOCHS serait ici trop agressive -- elle suppose un adaptateur déjà convergé.
    # On repart sur une valeur intermédiaire : assez haute pour que les nouveaux paramètres
    # apprennent, assez basse pour ne pas déstabiliser les poids de base déjà entraînés.
    EFFECTIVE_LR = 5e-5
    print(f"LR effectif : {EFFECTIVE_LR:.2e} (adaptateur neuf LM+vision sur poids déjà entraînés)")
else:
    EFFECTIVE_LR = max(1e-5, LR * (0.7 ** PREV_EPOCHS))
    print(f"LR effectif pour ce round : {EFFECTIVE_LR:.2e}  (base {LR:.0e}, {PREV_EPOCHS} epochs déjà faits)")

optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=EFFECTIVE_LR)
total_steps = (len(train_df) // GRAD_ACCUM) * EPOCHS
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))

# Correctif 2 : l'état d'AdamW (moments m, v) n'est pas transporté d'un round à l'autre -- le
# sauvegarder coûterait ~300 Mo par round (2 moments x 37M params) pour un gain marginal. À la
# place, un court warmup linéaire laisse Adam réestimer sa variance sans à-coup en début de round.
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
    # Beam search plutôt que greedy : sur du HTR autorégressif avec un fort a priori de langue,
    # c'est typiquement 5-15% de CER relatif pour ~2x le temps d'inférence -- négligeable ici
    # (1849 échantillons à décoder au total). length_penalty < 1 décourage la sur-génération,
    # nos lignes cibles étant courtes ; no_repeat_ngram_size coupe les boucles dégénérées.
    out_ids = model.generate(
        **enc,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        num_beams=NUM_BEAMS,
        length_penalty=LENGTH_PENALTY,
        no_repeat_ngram_size=6,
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

md("## Timing guardrail: project total run time from the first steps, cap EPOCHS if it's unreasonable")

code("""
# Learned the expensive way earlier this session (Kraken run left going for 4h+ on a mis-sized
# pretrained model before anyone checked the pace): measure actual per-step cost FIRST, then
# decide the epoch budget from real numbers instead of hoping.
WARMUP_STEPS = 20
if INFERENCE_ONLY:
    EPOCHS = 0
    print('INFERENCE_ONLY : entrainement saute')
MAX_PROJECTED_HOURS = 3.0

model.train()
warmup_order = train_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
t_warm = time.time()
done = 0
# Garde-fou : au round 7, un NameError sur cv2 a fait echouer l'encodage des 3621 images. Comme
# l'exception etait avalee par le `continue`, le warmup a parcouru tout le jeu sans jamais
# atteindre `break`, la projection de duree est devenue absurde (40h/epoch = temps total / 1),
# et l'epoch s'est deroulee avec avg_loss 0.0000 : une heure de GPU pour zero pas d'optimisation.
# On echoue desormais bruyamment des les premiers echecs.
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
            raise RuntimeError(
                f"encode_example echoue sur les {failed} premieres images ({exc}). "
                "Arret immediat plutot que de bruler un run GPU sur un no-op.")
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
optimizer.zero_grad()  # discard warmup gradients, don't let them leak into real training

sec_per_step = (time.time() - t_warm) / max(done, 1)
projected_epoch_hours = sec_per_step * len(train_df) / 3600
projected_total_hours = projected_epoch_hours * EPOCHS
print(f"warmup: {done} steps, {sec_per_step:.2f}s/step")
print(f"projected: {projected_epoch_hours:.2f}h/epoch, {projected_total_hours:.2f}h for {EPOCHS} epochs")

if projected_total_hours > MAX_PROJECTED_HOURS:
    EPOCHS = max(1, int(MAX_PROJECTED_HOURS / max(projected_epoch_hours, 0.01)))
    print(f"WARNING: projected time exceeds {MAX_PROJECTED_HOURS}h cap -> reducing EPOCHS to {EPOCHS}")
""")

md("## Training loop (manual, batch_size=1 with gradient accumulation -- per-sample vision token counts are too variable to batch naively)")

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

    # Second garde-fou : une epoch qui n'a vu presque aucun echantillon ne doit pas etre
    # comptabilisee comme entrainee -- sinon total_epochs_trained gonfle sans rien apprendre.
    if n_steps < 0.5 * len(order):
        raise RuntimeError(
            f"epoch {global_epoch} : seulement {n_steps}/{len(order)} echantillons encodes. "
            "Entrainement invalide, on n'ecrit pas de checkpoint.")

    val_cer = quick_val_cer()
    print(f"epoch {global_epoch}  avg_loss {total_loss/max(n_steps,1):.4f}  quick_val_CER {val_cer:.4f}  ({time.time()-t0:.0f}s)")

    if val_cer < best_cer:
        best_cer = val_cer
        model.save_pretrained(f"{OUT_DIR}/qwen_lora_best")
        print(f"  -> new best, saved (CER {best_cer:.4f})")

    # Always save the latest state too (not just improvements) -- this is what the *next* chained
    # run resumes from, so a run that ends on a worse epoch than an earlier one still hands off
    # its real progress instead of silently losing it.
    model.save_pretrained(f"{OUT_DIR}/qwen_lora_last")
    json.dump({"total_epochs_trained": global_epoch, "best_cer": best_cer},
              open(f"{OUT_DIR}/qwen_lora_last/training_meta.json", "w"))

TOTAL_EPOCHS_TRAINED = PREV_EPOCHS + EPOCHS
print(f"\\nCumulative epochs trained across all chained runs: {TOTAL_EPOCHS_TRAINED}, best_cer {best_cer:.4f}")
""")

md("## Full validation CER/WER (real metric: micro-averaged, 0.5*CER + 0.5*WER)")

code("""
# OUT_DIR ne contient que les poids de CETTE session. Si aucun epoch de cette session n'a battu
# PREV_BEST_CER (ce qui arrive d'autant plus que quick_val_cer est bruité), qwen_lora_best n'est
# jamais écrit ici -- et scorer depuis qwen_lora_last prendrait le DERNIER état plutôt que le
# meilleur, alors que les meilleurs poids sont dans /kaggle/input via CKPT_DIR. On préfère donc
# explicitement le checkpoint repris. Ce cas devient de plus en plus probable à mesure qu'on
# chaîne les runs et que le modèle converge.
if os.path.isdir(f"{OUT_DIR}/qwen_lora_best"):
    _score_from = f"{OUT_DIR}/qwen_lora_best"
elif CKPT_DIR is not None:
    _score_from = CKPT_DIR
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
print(f"\\nQwen2.5-VL LoRA  val CER {cer_w:.4f}  WER {wer_w:.4f}  final {final:.4f}")
print("(compare to CRNN+LM best: val final ~0.127 under the same corrected metric)")

pd.DataFrame(val_preds, columns=["ID", "Target"]).to_csv(f"{OUT_DIR}/qwen_val_preds.csv", index=False)
""")

md("## Inference on Test.csv -> submission.csv")

code("""
# Le décodage du test (1374 lignes) coûte ~96 min avec le beam search, et ne sert à rien tant
# qu'on n'a pas l'intention de soumettre CE checkpoint. Comme le quota GPU est de 6h/jour et
# qu'un run d'entraînement en consomme déjà ~3h + ~45 min de validation, on le rend optionnel :
# les rounds de chaînage tournent sans, et on ne l'active que pour produire une soumission.
RUN_TEST_INFERENCE = INFERENCE_ONLY   # en mode inference seule, on veut la soumission

test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]

all_ids, all_preds = [], []
t0 = time.time()
for i, row in enumerate(test_df.itertuples() if RUN_TEST_INFERENCE else []):
    pred = generate_text(row.ID)
    all_ids.append(row.ID); all_preds.append(pred)
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(test_df)}  ({time.time()-t0:.0f}s)")
if not RUN_TEST_INFERENCE:
    print("inférence test désactivée (RUN_TEST_INFERENCE=False) -- aucune soumission générée")

if RUN_TEST_INFERENCE:
    sub = pd.DataFrame({"ID": all_ids, "Target": all_preds})
    sample_sub = pd.read_csv(f"{DATA_DIR}/SampleSubmission.csv")
    sub = sample_sub[["ID"]].merge(sub, on="ID", how="left")
    sub["Target"] = sub["Target"].fillna("")
    sub.to_csv(f"{OUT_DIR}/submission.csv", index=False)
    print(sub.shape, "rows written")
else:
    # On n'écrit PAS de submission.csv vide : un fichier de 1374 lignes vides pourrait être
    # soumis par erreur et gâcher une soumission.
    print("pas de submission.csv écrit (inférence test désactivée)")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen_vl_lora" / "qwen_vl_lora.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
