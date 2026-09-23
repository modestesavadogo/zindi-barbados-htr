"""Generates notebooks/qwen_grpo_diag/qwen_grpo_diag.ipynb : diagnostic pour trancher entre deux
explications du resultat NEGATIF observe sous beam search (round-1 +1.2%, round-2 +0.9% pires
que la reference round-6, malgre 319 pas d'optimiseur au round-2) :

HYPOTHESE A (decalage entrainement/inference) : GRPO entraine la distribution
D'ECHANTILLONNAGE (temperature=1.0) vers de meilleures recompenses relatives, mais ce
deplacement ne beneficie pas au decodage BEAM (deterministe, mode de la distribution) utilise a
l'evaluation -- la politique s'est bien deplacee, juste pas dans le mode utile a ce decodeur.

HYPOTHESE B (la configuration GRPO elle-meme degrade le modele) : le deplacement de policy est
mauvais dans l'absolu, quel que soit le mode de decodage utilise pour l'observer.

Test : evaluer "reference" (round-6, jamais entraine par GRPO) ET "policy" (round-2, 2557
exemples/319 pas) TOUTES LES DEUX par ECHANTILLONNAGE (meme temperature=1.0, top_p=0.95 qu'a
l'entrainement), sur les MEMES 475 exemples de validation -- comparaison equitable
(sampling-vs-sampling), pas policy-en-sampling contre reference-en-beam.

Si policy fait MIEUX que reference sous ce protocole -> hypothese A confirmee (le mecanisme
fonctionne, il ne profite juste pas au beam actuel -- pistes : augmenter LR/nombre de steps,
ou changer le decodage d'evaluation/production).
Si policy fait PAREIL ou PIRE que reference sous ce protocole aussi -> hypothese B confirmee
(le probleme est plus fondamental que le choix du decodeur) -- fermeture de la piste GRPO
justifiee sans ambiguite.

Reutilise integralement le code deja valide : chargement double-adaptateur (meme mecanisme que
le notebook d'entrainement, teste avec un modele-jouet local avant tout lancement GPU) et
l'echantillonnage groupe (meme num_return_sequences deja mesure empiriquement cette session).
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
# Diagnostic GRPO : le deplacement de policy beneficie-t-il au SAMPLING meme s'il ne beneficie
pas au BEAM ?

Compare "reference" (round-6, jamais touche par GRPO) et "policy" (round-2, 2557 ex./319 pas)
TOUTES LES DEUX sous echantillonnage (meme regime que l'entrainement), sur les 475 exemples de
validation. Attache `barbados-htr-data`, le mirroir du checkpoint round-6, et le dataset
`barbados-htr-qwen-grpo-policy-round2`.
""")

md("## GPU compat fix + correctif fragmentation memoire (identifie au round precedent)")

code("""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import subprocess, sys
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "torch==2.4.1", "torchvision==0.19.1", "--index-url", "https://download.pytorch.org/whl/cu118"],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "torch==2.4.1", "torchvision==0.19.1", "transformers>=4.49.0", "accelerate",
                "peft>=0.20.0", "qwen-vl-utils[decord]"], check=True)
""")

code("""
import json as _json, time
import numpy as np
import pandas as pd
import torch
from PIL import Image

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

def find_dir_with_all(filenames):
    for root, dirs, files in os.walk("/kaggle/input"):
        if all(f in files for f in filenames):
            return root
    return None

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MAX_PIXELS = 768 * 512   # meme budget que les rounds d'entrainement/eval GRPO
MIN_PIXELS = 256 * 28
MAX_NEW_TOKENS = 160
GROUP_SIZE = 4            # meme k qu'a l'entrainement -- comparaison sous le MEME regime
TEMPERATURE = 1.0
TOP_P = 0.95

print("torch:", torch.__version__, " arch list:", torch.cuda.get_arch_list())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    sm = f"sm_{cc[0]}{cc[1]}"
    print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc} ({sm})")
    assert sm in torch.cuda.get_arch_list(), f"pas de kernels compiles pour {sm}"
    _t = torch.randn(4, 4, device=DEVICE, dtype=torch.float16)
    _ = (_t @ _t).sum().item()
    print("CUDA kernel smoke test OK")
import torchvision
print("torchvision:", torchvision.__version__, "import OK")
import importlib.util
assert importlib.util.find_spec("torchao") is None, "torchao encore installe"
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
print("val (echantillon COMPLET) :", len(val_df))

REFERENCE_CKPT = find_dir_with_all(["adapter_config.json", "training_meta.json"])
if REFERENCE_CKPT is None:
    raise FileNotFoundError("checkpoint round-6 introuvable")
print("reference (round-6, jamais touche par GRPO) :", REFERENCE_CKPT)

POLICY_CKPT = find_dir_with_all(["adapter_config.json", "grpo_policy_meta.json"])
if POLICY_CKPT is None:
    raise FileNotFoundError("checkpoint policy round-2 introuvable")
print("policy (round-2, 2557 ex./319 pas) :", POLICY_CKPT)
print("meta policy :", _json.load(open(f"{POLICY_CKPT}/grpo_policy_meta.json")))
""")

md("## Modele + DEUX adaptateurs (meme mecanisme que le notebook d'entrainement, deja valide)")

code("""
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map=None, attn_implementation="sdpa",
).to(DEVICE)

model = PeftModel.from_pretrained(base_model, REFERENCE_CKPT, adapter_name="reference",
                                   is_trainable=False)
model.load_adapter(POLICY_CKPT, adapter_name="policy", is_trainable=False)
model.eval()
model.config.use_cache = True
print("les deux adaptateurs sont charges (aucun entrainement ici -- pur diagnostic)")
""")

md("## Chargement image + prompt (identique a la production)")

code('''
import cv2
from qwen_vl_utils import process_vision_info

PROMPT = ("Transcribe this handwritten historical document line exactly as written, preserving "
          "original spelling and any markup symbols (^ _ | ~). Output only the transcription, "
          "nothing else.")

def load_rgb(image_id):
    img = cv2.imread(f"{IMAGE_DIR}/{image_id}.jpg", cv2.IMREAD_GRAYSCALE)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return Image.fromarray(img).convert("RGB")

def build_messages(image):
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]

def _encode(image_id):
    image = load_rgb(image_id)
    messages = build_messages(image)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    return processor(text=[text], images=image_inputs, return_tensors="pt").to(DEVICE)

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

def cer(pred, ref):
    if len(ref) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return edit_distance(list(pred), list(ref)) / len(ref)

def wer(pred, ref):
    rw = ref.split()
    if len(rw) == 0:
        return 0.0 if len(pred.split()) == 0 else 1.0
    return edit_distance(pred.split(), rw) / len(rw)

def reward_from_text(pred, ref):
    return -(0.5 * cer(pred, ref) + 0.5 * wer(pred, ref))

PAD_ID = processor.tokenizer.pad_token_id

@torch.no_grad()
def sample_k(adapter_name, image_id, k=GROUP_SIZE):
    model.set_adapter(adapter_name)
    enc = _encode(image_id)
    prompt_len = enc["input_ids"].shape[1]
    gen_ids = model.generate(
        **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, num_beams=1,
        num_return_sequences=k, temperature=TEMPERATURE, top_p=TOP_P,
        no_repeat_ngram_size=6, pad_token_id=PAD_ID,
    )
    return [processor.decode(g[prompt_len:], skip_special_tokens=True).strip() for g in gen_ids]
''')

md("""
## Boucle de diagnostic : pour chaque exemple de validation, k=4 echantillons sous CHAQUE
adaptateur, meme temperature qu'a l'entrainement -- comparaison equitable sampling-vs-sampling.
Garde-fou OOM identique aux notebooks precedents (l'image la reutilise pas de gradient/
checkpointing ici, donc le risque memoire est bien moindre, mais le garde-fou reste peu couteux
a garder).
""")

code("""
rows = []
t0 = time.time()
n_skipped = 0
for i, row in enumerate(val_df.itertuples()):
    ref_text = str(row.Target)
    try:
        ref_samples = sample_k("reference", row.ID)
        pol_samples = sample_k("policy", row.ID)
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        n_skipped += 1
        print(f"  [OOM, exemple ignore] {row.ID}: {exc}")
        continue

    ref_rewards = [reward_from_text(t, ref_text) for t in ref_samples]
    pol_rewards = [reward_from_text(t, ref_text) for t in pol_samples]
    rows.append({
        "ID": row.ID,
        "ref_reward_mean": float(np.mean(ref_rewards)), "ref_reward_best": float(max(ref_rewards)),
        "pol_reward_mean": float(np.mean(pol_rewards)), "pol_reward_best": float(max(pol_rewards)),
        "ref_best_text": ref_samples[int(np.argmax(ref_rewards))],
        "pol_best_text": pol_samples[int(np.argmax(pol_rewards))],
    })

    if (i + 1) % 50 == 0:
        elapsed_min = (time.time() - t0) / 60
        print(f"  {i+1}/{len(val_df)} (ignores: {n_skipped})  ecoule {elapsed_min:.1f}min", flush=True)

diag_df = pd.DataFrame(rows)
diag_df.to_csv("/kaggle/working/grpo_sampling_diagnostic.csv", index=False)
print(f"\\ntermine : {len(diag_df)} exemples ({n_skipped} ignores), {(time.time()-t0)/60:.1f} min")
""")

md("## Resultat : reference vs policy, TOUTES LES DEUX sous echantillonnage")

code("""
ref_mean = diag_df.ref_reward_mean.mean()
pol_mean = diag_df.pol_reward_mean.mean()
ref_best_mean = diag_df.ref_reward_best.mean()
pol_best_mean = diag_df.pol_reward_best.mean()

print(f"recompense moyenne des {GROUP_SIZE} echantillons (moyenne sur {len(diag_df)} ex.) :")
print(f"  reference (round-6)  : {ref_mean:.4f}")
print(f"  policy (round-2 GRPO): {pol_mean:.4f}")
print(f"  delta (policy - reference, positif = policy MEILLEURE) : {pol_mean-ref_mean:+.4f}")
print()
print(f"recompense du MEILLEUR des {GROUP_SIZE} echantillons (oracle du groupe) :")
print(f"  reference (round-6)  : {ref_best_mean:.4f}")
print(f"  policy (round-2 GRPO): {pol_best_mean:.4f}")
print(f"  delta : {pol_best_mean-ref_best_mean:+.4f}")

# Bootstrap par re-echantillonnage des EXEMPLES (paire par paire -- meme exemple pour les deux
# modeles a chaque tirage, controle la difficulte de la ligne) : meme protocole que le reste de
# la session, pour ne pas re-tomber dans le piege d'un delta qui a l'air net mais ne l'est pas.
rng = np.random.default_rng(42)
n = len(diag_df)
diffs = np.empty(2000)
vals = (diag_df.pol_reward_mean - diag_df.ref_reward_mean).to_numpy()
for b in range(2000):
    idx = rng.integers(0, n, size=n)
    diffs[b] = vals[idx].mean()
lo, hi = np.percentile(diffs, [2.5, 97.5])
p_no_gain = float((diffs <= 0).mean())
print(f"\\nIC95% du delta (bootstrap, n=2000) : [{lo:+.4f}, {hi:+.4f}]")
print(f"P(policy pas meilleure que reference) : {p_no_gain:.3f}")
if lo > 0:
    print(">>> HYPOTHESE A confirmee : policy EST meilleure sous sampling -- le deplacement de "
          "policy est reel, il ne beneficie juste pas au beam actuel.")
elif hi < 0:
    print(">>> HYPOTHESE B confirmee : policy est PIRE meme sous sampling -- probleme plus "
          "fondamental que le choix du decodeur.")
else:
    print(">>> NI L'UNE NI L'AUTRE clairement : pas de difference significative sous sampling "
          "non plus (0 dans l'IC95%).")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen_grpo_diag" / "qwen_grpo_diag.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
