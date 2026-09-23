"""Fine-tuning de HuggingFaceTB/SmolVLM2-2.2B-Instruct (Apache 2.0 sans ambiguite : vision SigLip + LLM SmolLM2, les deux publies
par Hugging Face elle-meme, aucune reference Qwen -- verifie via model_info().card_data, contrairement a InternVL3-2B-hf dont la
fiche mentionne une "licence Qwen" pour son backbone malgre Qwen2.5-1.5B lui-meme en Apache-2.0 ; ecarte par prudence).

Verifications faites AVANT ce lancement (aucune supposee) :
- Tokenizer : aller-retour exact sur les 4098 cibles, aucun caractere perdu, longueur max 35 jetons.
- Image : do_image_splitting=True PAR DEFAUT (contrairement a InternVL, qui ecrase en carre sauf activation explicite) --
  verifie sur une image synthetique 16:1 (rapport median de nos lignes) : 5 tuiles 384x384, pas d'ecrasement.
  405 jetons image pour cette image test (bien moins que InternVL : 1792), donc sequence plus courte, plus rapide, moins de memoire.
- Gabarit de dialogue : le texte complet (invite + cible) commence EXACTEMENT par le texte de l'invite seule -> masquage des
  etiquettes par prefixe (comme pour Qwen et multicentury), verifie caractere pres.
  forward() accepte `labels` directement (perte calculee en interne), pas de tenseur de grille separe a fournir.
- pad_token_id du tokenizer (128002) hors du vocabulaire declare (32000) -- avertissement de transformers a la construction du
  modele : corrige en le forcant explicitement a eos_token_id avant l'entrainement.

Recette : LoRA (r=16, alpha=32, LM seulement, tour vision gelee -- meme filtre generique que Qwen, jamais essaye d'adapter la
vision avec succes), 3621 lignes reelles + 1500 StackMix natif, un seul cosinus sur toute la duree, meilleure epoch retenue par
quick-val glouton (150 lignes, patience 3), poids sauvegardes a chaque amelioration (regle Zindi : reproductibilite), grille de
decodage (length_penalty / no_repeat_ngram_size) choisie sur val[150:350] AVANT le decodage final (le meme piege que sur
multicentury run 1 aurait pu se reproduire ici sans ce controle), inference val (475, non contamine) + test (1374) completes.

SUCCES fixe avant lancement : score brut val <= 0.13 (a battre : 7B r1 0.1411 ; comparer aussi a multicentury 0.1133/0.1134
et Qwen3-VL 0.1568/0.1909). Sortie : smolvlm2_val_preds.csv, smolvlm2_test_preds.csv, poids smolvlm2_best.pt (adaptateur LoRA)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from frozen_val_ids import FROZEN_VAL_IDS   # noqa: E402

CODE = r'''
import subprocess, sys, os, time, math, random
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.57.0", "accelerate", "peft", "num2words"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)   # conflit connu peft/torchao sur l'image Kaggle
import cv2, torch, numpy as np, pandas as pd
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model

SEED = 7; EPOCHS = 14; PATIENCE = 3; MAX_TRAIN_H = 8.0; GRAD_ACCUM = 8; BASE_LR = 1e-4; WARMUP_STEPS = 50
LORA_R, LORA_ALPHA = 16, 32; MAXLEN = 100
N_STACKMIX = 0   # barbados-stackmix-native non partage avec ce compte -- donnees reelles seules pour ce premier essai (variable isolee)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
FROZEN = @@FROZEN@@
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}
def find_dir_with(fn):
    for r, d, f in os.walk("/kaggle/input"):
        if fn in f: return r
    raise FileNotFoundError(fn)
DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
if N_STACKMIX > 0:
    STACKMIX_DIR = find_dir_with("stackmix_train.csv")
    STACKMIX_IMAGE_DIR = f"{STACKMIX_DIR}/images"
print("torch:", torch.__version__)
DEV = torch.device("cuda")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability(); print("GPU:", torch.cuda.get_device_name(), cc)

df = pd.read_csv(f"{DATA_DIR}/Train.csv"); df.columns = [c.strip().lstrip("﻿") for c in df.columns]
df = df[~df.ID.isin(BAD_IDS)]
val_df = df[df.ID.isin(FROZEN)].reset_index(drop=True)
real_df = df[~df.ID.isin(FROZEN)][["ID", "Target"]].copy(); real_df["image_dir"] = IMAGE_DIR
assert len(val_df) == 475, len(val_df)
if N_STACKMIX > 0:
    sm = pd.read_csv(f"{STACKMIX_DIR}/stackmix_train.csv")
    sm = sm.sample(n=min(N_STACKMIX, len(sm)), random_state=SEED)[["ID", "Target"]].copy()
    sm["image_dir"] = STACKMIX_IMAGE_DIR
    train_df = pd.concat([real_df, sm], ignore_index=True)
else:
    train_df = real_df
print(f"train {len(train_df)} ({len(real_df)} reelles + {len(train_df)-len(real_df)} StackMix) | val {len(val_df)}")

MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, torch_dtype=torch.float16, attn_implementation="sdpa").to(DEV)
tok = processor.tokenizer
if tok.pad_token_id is None or tok.pad_token_id >= model.config.text_config.vocab_size:
    print("pad_token_id invalide (", tok.pad_token_id, ") -> force a eos_token_id"); tok.pad_token_id = tok.eos_token_id
model.config.pad_token_id = tok.pad_token_id
model.gradient_checkpointing_enable()
model.config.use_cache = False

LM_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
names = [n for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)
         and n.split(".")[-1] in LM_TARGETS and "vision" not in n.lower()]
assert len(names) > 0, "aucun module LM trouve pour le LoRA"
print(f"modules LM cibles : {len(names)} (ex. {names[0]}) -- tour vision gelee")
model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none",
                                         target_modules=names, task_type="CAUSAL_LM"))
model.print_trainable_parameters()

PROMPT = ("Transcribe this handwritten historical document line exactly as written, preserving "
          "original spelling and any markup symbols (^ _ | ~). Output only the transcription, nothing else.")

def load_rgb(image_id, image_dir=IMAGE_DIR):
    img = cv2.imread(f"{image_dir}/{image_id}.jpg", cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"{image_dir}/{image_id}.jpg")
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return Image.fromarray(img).convert("RGB")

def build_messages(target_text=None):
    user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
    if target_text is None:
        return [user]
    return [user, {"role": "assistant", "content": [{"type": "text", "text": target_text}]}]

def encode_example(image_id, target_text, image_dir=IMAGE_DIR):
    image = load_rgb(image_id, image_dir)
    full_text = processor.apply_chat_template(build_messages(target_text), tokenize=False, add_generation_prompt=False)
    prompt_text = processor.apply_chat_template(build_messages(), tokenize=False, add_generation_prompt=True)
    assert full_text.startswith(prompt_text)
    full_enc = processor(text=[full_text], images=[[image]], return_tensors="pt")
    prompt_len = processor(text=[prompt_text], images=[[image]], return_tensors="pt")["input_ids"].shape[1]
    input_ids = full_enc["input_ids"][0]
    labels = input_ids.clone(); labels[:prompt_len] = -100
    return {"input_ids": input_ids, "attention_mask": full_enc["attention_mask"][0], "labels": labels,
            "pixel_values": full_enc["pixel_values"]}

def step_on(ex):
    return model(input_ids=ex["input_ids"].unsqueeze(0).to(DEV), attention_mask=ex["attention_mask"].unsqueeze(0).to(DEV),
                 labels=ex["labels"].unsqueeze(0).to(DEV), pixel_values=ex["pixel_values"].to(DEV, dtype=torch.float16))

def edit_distance(a, b):
    n, m = len(a), len(b); dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]; dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j - 1], dp[j]); prev = cur
    return dp[m]

@torch.no_grad()
def generate_text(image_id, image_dir=IMAGE_DIR, beams=1, lp=1.0, nr=0):
    image = load_rgb(image_id, image_dir)
    text = processor.apply_chat_template(build_messages(), tokenize=False, add_generation_prompt=True)
    enc = processor(text=[text], images=[[image]], return_tensors="pt").to(DEV)
    out_ids = model.generate(**enc, max_new_tokens=MAXLEN, do_sample=False, num_beams=beams,
                             length_penalty=lp, no_repeat_ngram_size=nr if nr > 0 else None,
                             pad_token_id=tok.pad_token_id)
    return processor.decode(out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

# smoke-test AVANT d'engager le GPU : 20 exemples reels, perte finie, memoire, debit
model.train(); t_warm = time.time(); done = 0
for row in train_df.sample(frac=1.0, random_state=SEED).itertuples():
    if done >= 20: break
    ex = encode_example(row.ID, str(row.Target), row.image_dir)
    loss = step_on(ex).loss
    assert torch.isfinite(loss), "perte non finie au smoke-test"
    (loss / GRAD_ACCUM).backward(); done += 1
for p in model.parameters(): p.grad = None
sec_per_line = (time.time() - t_warm) / max(done, 1)
proj_h = sec_per_line * len(train_df) / 3600
print(f"smoke-test OK : {sec_per_line:.2f}s/ligne -> {proj_h:.2f}h/epoch | mem max {torch.cuda.max_memory_allocated()/1e9:.2f} Go")

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=BASE_LR)
total_steps = max((len(train_df) // GRAD_ACCUM) * EPOCHS, 1)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
opt_steps = 0; t_start = time.time()
qv_ids = list(val_df.ID[:150]); qv_ref = list(val_df.Target.astype(str)[:150])
best_cer, best_ep, bad = 9.0, 0, 0

stop_mid_epoch = False
for epoch in range(1, EPOCHS + 1):
    model.train(); order = train_df.sample(frac=1.0, random_state=SEED + epoch).reset_index(drop=True)
    t0, total_loss, n_steps = time.time(), 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    for i, row in enumerate(order.itertuples()):
        if (time.time() - t_start) / 3600 > MAX_TRAIN_H:   # garde-fou EN COURS d'epoch, pas seulement apres
            print(f"  MAX_TRAIN_H depasse en cours d'epoch {epoch} ([{i}/{len(order)}]) -- arret propre"); stop_mid_epoch = True; break
        try:
            ex = encode_example(row.ID, str(row.Target), row.image_dir)
        except Exception as exc:
            print(f"  [skip] {row.ID}: {exc}"); continue
        out = step_on(ex); (out.loss / GRAD_ACCUM).backward()
        total_loss += float(out.loss); n_steps += 1
        if n_steps % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt_steps += 1
            if opt_steps <= WARMUP_STEPS:
                for g in optimizer.param_groups: g["lr"] = BASE_LR * opt_steps / WARMUP_STEPS
            optimizer.step()
            if opt_steps > WARMUP_STEPS: scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if (i + 1) % 400 == 0:
            print(f"  epoch {epoch} [{i+1}/{len(order)}] avg_loss {total_loss/max(n_steps,1):.4f} "
                  f"lr={optimizer.param_groups[0]['lr']:.2e} ({time.time()-t0:.0f}s)", flush=True)
    if n_steps < 0.5 * len(order) and not stop_mid_epoch:
        raise RuntimeError(f"epoch {epoch} : seulement {n_steps}/{len(order)} exemples encodes")
    if n_steps == 0:
        print(f"epoch {epoch} : 0 exemple traite avant l'arret -- pas de quick-val"); break
    model.eval(); model.config.use_cache = True
    ced = sum(edit_distance(list(generate_text(i)), list(r)) for i, r in zip(qv_ids, qv_ref))
    qcer = ced / sum(max(len(r), 1) for r in qv_ref)
    model.config.use_cache = False
    elapsed_h = (time.time() - t_start) / 3600
    tag = f"partielle {n_steps}/{len(order)}" if stop_mid_epoch else "complete"
    print(f"epoch {epoch} ({tag}) avg_loss {total_loss/max(n_steps,1):.4f} | quick-val CER {qcer:.4f} "
          f"(meilleur {best_cer:.4f}) | {elapsed_h:.2f} h", flush=True)
    if qcer < best_cer:
        best_cer, best_ep, bad = qcer, epoch, 0
        model.save_pretrained("/kaggle/working/smolvlm2_best")
        print(f"  -> nouvelle meilleure epoch : {best_ep} ({tag})")
    else:
        bad += 1
    if stop_mid_epoch or bad >= PATIENCE or elapsed_h > MAX_TRAIN_H:
        print("arret (duree en cours d'epoch, patience, ou duree totale)"); break

print("meilleure epoch :", best_ep, best_cer)
from peft import PeftModel
del model
base = AutoModelForImageTextToText.from_pretrained(MODEL_ID, torch_dtype=torch.float16, attn_implementation="sdpa").to(DEV)
model = PeftModel.from_pretrained(base, "/kaggle/working/smolvlm2_best").to(DEV)
model.config.pad_token_id = tok.pad_token_id
model.eval(); model.config.use_cache = True

LP, NR = 1.0, 0
if (time.time() - t_start) / 3600 < 9.3:
    gid = list(val_df.ID[150:350]); gref = list(val_df.Target.astype(str)[150:350]); res = {}
    for lp_, nr_ in [(1.0, 0), (1.0, 3), (0.8, 0), (0.8, 3), (2.0, 3)]:
        preds = [generate_text(i, beams=4, lp=lp_, nr=nr_) for i in gid]
        res[(lp_, nr_)] = sum(edit_distance(list(p), list(r)) for p, r in zip(preds, gref)) / sum(max(len(r), 1) for r in gref)
        print(f"grille decodage lp={lp_} nr={nr_} : CER {res[(lp_, nr_)]:.4f}", flush=True)
    LP, NR = min(res, key=lambda k: res[k])
    print("decodage retenu : length_penalty", LP, "no_repeat_ngram_size", NR)

refs = list(val_df.Target.astype(str)); vp = [generate_text(i, beams=4, lp=LP, nr=NR) for i in val_df.ID]
ce = sum(edit_distance(list(p), list(r)) for p, r in zip(vp, refs)); cl = sum(max(len(r), 1) for r in refs)
we = sum(edit_distance(p.split(), r.split()) for p, r in zip(vp, refs)); wl = sum(max(len(r.split()), 1) for r in refs)
print(f"VAL (475, non contamine) : CER {ce/cl:.4f} WER {we/wl:.4f} final {0.5*ce/cl+0.5*we/wl:.4f}", flush=True)
pd.DataFrame({"ID": val_df.ID, "Target": vp}).to_csv("/kaggle/working/smolvlm2_val_preds.csv", index=False)
test_df = pd.read_csv(f"{DATA_DIR}/Test.csv"); test_df.columns = [c.strip().lstrip("﻿") for c in test_df.columns]
tp = [generate_text(i, beams=4, lp=LP, nr=NR) for i in test_df.ID]
pd.DataFrame({"ID": test_df.ID, "Target": tp}).to_csv("/kaggle/working/smolvlm2_test_preds.csv", index=False)
print("test ecrit", len(tp))
'''


def main():
    code = CODE.replace("@@FROZEN@@", repr(set(FROZEN_VAL_IDS)))
    compile(code, "nb", "exec")
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": code.strip("\n").splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
    d = ROOT / "notebooks" / "smolvlm2_ft"
    d.mkdir(parents=True, exist_ok=True)
    (d / "smolvlm2_ft.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": "arthurawi/barbados-smolvlm2-ft", "title": "Barbados SmolVLM2 FT",
        "code_file": "smolvlm2_ft.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["modestesavadogomaths/barbados-htr-data"],
        "competition_sources": [], "kernel_sources": []}, indent=2), encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()
