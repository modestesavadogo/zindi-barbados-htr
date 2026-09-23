"""Generates notebooks/tridis_finetune/tridis_finetune.ipynb : fine-tuning COMPLET (pas de LoRA)
de magistermilitum/tridis_v2_HTR_historical_manuscripts sur nos ~3600 lignes d'entrainement,
meme split fige que tout le reste de la session.

ATTENTION LICENCE (decision utilisateur, deja discutee) : la question de l'admissibilite de
TRIDIS (pretraine par un tiers sur des corpus EXTERNES -- latin medieval/ancien francais/ancien
espagnol) reste GENUINEMENT NON TRANCHEE par Zindi a ce jour (discussion 34712 ouverte, sans
reponse des organisateurs a la date de verification). Fine-tuner et evaluer reste une experience
low-stakes (rien n'est soumis) ; ne PAS soumettre de resultat base sur ce modele sans
clarification explicite prealable.

Reutilise integralement les lecons du fine-tuning TrOCR (meme session, notebooks/trocr_finetune) :
- PAS d'AMP (autocast+GradScaler) : le fine-tuning TrOCR a montre un NaN de gradient persistant
  en fp16 pour cette architecture de base (trocr-large-handwritten) -- TRIDIS partage la MEME
  architecture de base, le meme risque s'applique tres probablement. fp32 complet des le depart.
- BATCH_SIZE=4 + GRAD_ACCUM=2 (meme batch effectif 8) : le fine-tuning fp32 complet a batch=8
  a sature la memoire (609.7M parametres, etat Adam ~4.9 Go) sur le meme modele de base.
- Smoke-test a 3 pas d'optimiseur REELS (avec .step()) : un smoke-test qui evite .step() rate
  l'allocation de l'etat Adam, deja rencontre deux fois cette session (GRPO, puis ce meme
  fine-tuning TrOCR).
- MAX_TARGET_LENGTH=64 : mesure localement sous le tokenizer SPECIFIQUE de TRIDIS (vocab_size=
  8000, bien plus petit que les ~50265 de TrOCR -- p99=40, max=52 tokens, PAS les 48 de TrOCR).
- Chargement du modele : architecture trocr-large-handwritten de base + vocabulaire/projection
  de sortie remplaces par ceux du tokenizer TRIDIS + poids TRIDIS charges par dessus -- code
  EXACT de la fiche du modele, deja verifie et fonctionnel dans le notebook de comparaison
  zero-shot (notebooks/trocr_tridis_zeroshot).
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
# Fine-tuning complet de TRIDIS v2 sur Barbados

ATTENTION : admissibilite de TRIDIS non tranchee par Zindi a ce jour (cf. STRATEGY.md) --
experience low-stakes (rien n'est soumis sans clarification prealable). Attache
`barbados-htr-data`. Meme split fige que tout le reste de la session. Reutilise toutes les
corrections faites sur le fine-tuning TrOCR (meme architecture de base, memes pieges attendus) :
pas d'AMP (NaN persistant observe), batch reduit, smoke-test a 3 pas reels.
""")

md("## Setup (T4, pas de contournement Pascal)")

code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.49.0", "accelerate", "huggingface_hub"], check=True)
""")

code("""
import os, time, json as _json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"

print("torch:", torch.__version__, " arch list:", torch.cuda.get_arch_list())
_tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
assert _tv >= (2, 6), f"torch {torch.__version__} < 2.6 : chargement de trocr-large-handwritten (.bin) echouera"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    sm = f"sm_{cc[0]}{cc[1]}"
    print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc} ({sm})")
    assert sm in torch.cuda.get_arch_list(), f"pas de kernels compiles pour {sm}"
    _t = torch.randn(4, 4, device=DEVICE, dtype=torch.float16)
    _ = (_t @ _t).sum().item()
    print("CUDA kernel smoke test OK")
print("device:", DEVICE)

SEED = 42
torch.manual_seed(SEED)

MAX_TARGET_LENGTH = 64   # mesure localement sous le tokenizer SPECIFIQUE de TRIDIS (vocab=8000) :
                          # p99=40, max=52 tokens -- PAS les 48 mesures pour TrOCR (vocab different)
LR = 4e-5
WEIGHT_DECAY = 0.01
BATCH_SIZE = 4            # meme reduction que TrOCR (memoire fp32 complet, meme base architecture)
GRAD_ACCUM = 2
MAX_EPOCHS = 15
PATIENCE = 3
GRAD_CLIP = 1.0
# Plafond de duree AJOUTE ici (absent du tout premier lancement de ce fine-tuning) : la session
# Kaggle a une limite plateforme de 12h (verifiee), et le rythme mesure (~40 min/epoch pour
# TrOCR sur la meme base architecture) rend un run a 15 epochs (~10h) trop proche de cette
# limite pour rester confortable. 10h laisse une marge de securite ; le meilleur checkpoint est
# deja sauvegarde a chaque amelioration pendant la boucle (pas seulement a la toute fin), donc
# meme un arret sur ce plafond ne perd pas le progres deja fait.
MAX_WALL_HOURS = 10.0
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
train_df = train_full[~train_full.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
print("train:", len(train_df), " val:", len(val_df))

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
""")

md("""
## Modele + processeur -- chargement EXACT de la fiche TRIDIS (architecture TrOCR-large de base
+ vocabulaire/projection de sortie remplaces + poids TRIDIS charges par dessus), deja verifie et
fonctionnel dans le notebook de comparaison zero-shot.
""")

code("""
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

tridis_dir = snapshot_download("magistermilitum/tridis_v2_HTR_historical_manuscripts")
processor = TrOCRProcessor.from_pretrained(tridis_dir)
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten")

model.config.decoder.vocab_size = processor.tokenizer.vocab_size
model.config.vocab_size = model.config.decoder.vocab_size
model.decoder.output_projection = nn.Linear(1024, processor.tokenizer.vocab_size)
model.decoder.embed_tokens = nn.Embedding(processor.tokenizer.vocab_size, 1024, padding_idx=1)

state_dict = load_file(f"{tridis_dir}/model.safetensors")
model.load_state_dict(state_dict)
model.to(DEVICE)

# Config decoder standard pour le FINE-TUNING (distincte de la config de generation zero-shot
# deja utilisee) -- meme pattern que TrOCR, avec le tokenizer specifique de TRIDIS.
model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.generation_config.max_length = MAX_TARGET_LENGTH
model.generation_config.early_stopping = True
model.generation_config.no_repeat_ngram_size = 3
model.generation_config.num_beams = 4

n_params = sum(p.numel() for p in model.parameters())
print(f"parametres totaux (fine-tuning COMPLET, pas de LoRA) : {n_params:,}")
""")

md("""
## Dataset -- pretraitement image PAR DEFAUT (meme justification que TrOCR : ratio d'aspect
median 16.4 rend le padding-apres-redimensionnement pire que l'ecrasement), labels avec -100 sur
le padding.
""")

code("""
class LineDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(f"{IMAGE_DIR}/{row.ID}.jpg").convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.squeeze()
        labels = processor.tokenizer(str(row.Target), padding="max_length",
                                      truncation=True, max_length=MAX_TARGET_LENGTH).input_ids
        labels = [l if l != processor.tokenizer.pad_token_id else -100 for l in labels]
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}

train_loader = DataLoader(LineDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
print(f"{len(train_df)} exemples train, {len(train_loader)} batches/epoch (batch_size={BATCH_SIZE})")
""")

md("## Validation COMPLETE (475 ech.)")

code("""
@torch.no_grad()
def validate():
    model.eval()
    char_ed = char_len = word_ed = word_len = 0
    for _, row in val_df.iterrows():
        image = Image.open(f"{IMAGE_DIR}/{row.ID}.jpg").convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(DEVICE)
        generated_ids = model.generate(pixel_values)
        pred = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        ref = str(row.Target)
        char_ed += edit_distance(list(pred), list(ref)); char_len += max(len(ref), 1)
        word_ed += edit_distance(pred.split(), ref.split()); word_len += max(len(ref.split()), 1)
    model.train()
    c, w = char_ed / char_len, word_ed / word_len
    return c, w, 0.5 * c + 0.5 * w
""")

md("""
## Garde-fou : jusqu'a 3 pas d'optimiseur REELS (fp32, pas d'AMP -- lecon deja tiree sur TrOCR)
avant de s'engager dans la boucle complete.
""")

code("""
print("=== smoke-test : jusqu'a 3 pas d'optimiseur COMPLETS (fp32, avec .step()) ===")
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
_train_iter = iter(train_loader)
_healthy_step_seen = False
for _i in range(3):
    _batch = next(_train_iter)
    _out = model(pixel_values=_batch["pixel_values"].to(DEVICE), labels=_batch["labels"].to(DEVICE))
    assert torch.isfinite(_out.loss), f"perte non-finie : {_out.loss}"
    _out.loss.backward()
    _grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    optimizer.zero_grad()
    _healthy = np.isfinite(_grad_norm) and _grad_norm > 0
    print(f"  pas {_i+1}/3 : loss={_out.loss.item():.4f}  grad_norm={_grad_norm:.4g}  "
          f"{'sain' if _healthy else 'PROBLEME'}")
    if _healthy:
        _healthy_step_seen = True

assert _healthy_step_seen, "aucun des 3 pas n'a produit une mise a jour saine -- probleme reel"
print("  au moins un pas sain confirme, etat Adam alloue")

_small_val = val_df.head(5)
model.eval()
with torch.no_grad():
    for _, row in _small_val.iterrows():
        image = Image.open(f"{IMAGE_DIR}/{row.ID}.jpg").convert("RGB")
        pv = processor(images=image, return_tensors="pt").pixel_values.to(DEVICE)
        pred = processor.batch_decode(model.generate(pv), skip_special_tokens=True)[0].strip()
        print(f"    {row.ID} : cible={str(row.Target)!r}  pred={pred!r}")
model.train()
print("smoke-test reussi -- la boucle complete peut demarrer")
""")

md("## Boucle d'entrainement : jusqu'a MAX_EPOCHS, meilleur checkpoint sur CER de validation, arret anticipe")

code("""
from transformers import get_linear_schedule_with_warmup

steps_per_epoch = -(-len(train_loader) // GRAD_ACCUM)
total_steps = steps_per_epoch * MAX_EPOCHS
warmup_steps = max(1, int(0.1 * total_steps))
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
print(f"steps_per_epoch={steps_per_epoch}  total_steps={total_steps}  warmup_steps={warmup_steps}")

best_cer, best_epoch, epochs_without_improvement = float("inf"), -1, 0
history = []
t_start = time.time()

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    t0 = time.time()
    total_loss, n_micro = 0.0, 0
    optimizer.zero_grad()
    for i, batch in enumerate(train_loader):
        out = model(pixel_values=batch["pixel_values"].to(DEVICE), labels=batch["labels"].to(DEVICE))
        loss = out.loss / GRAD_ACCUM
        loss.backward()
        total_loss += out.loss.item()
        n_micro += 1

        is_last_in_epoch = (i + 1) == len(train_loader)
        if (i + 1) % GRAD_ACCUM == 0 or is_last_in_epoch:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

    c, w, final = validate()
    avg_loss = total_loss / max(n_micro, 1)
    elapsed = (time.time() - t0) / 60
    print(f"epoch {epoch}  loss {avg_loss:.4f}  val CER {c:.4f}  WER {w:.4f}  final {final:.4f}  ({elapsed:.1f}min)", flush=True)
    history.append({"epoch": epoch, "loss": avg_loss, "cer": c, "wer": w, "final": final})

    if final < best_cer:
        best_cer = final
        best_epoch = epoch
        epochs_without_improvement = 0
        model.save_pretrained(f"{OUT_DIR}/tridis_best")
        processor.save_pretrained(f"{OUT_DIR}/tridis_best")
        print(f"  -> nouveau meilleur checkpoint (final={final:.4f}), sauvegarde")
    else:
        epochs_without_improvement += 1
        print(f"  pas d'amelioration ({epochs_without_improvement}/{PATIENCE})")
        if epochs_without_improvement >= PATIENCE:
            print(f"ARRET ANTICIPE : {PATIENCE} epochs sans amelioration (meilleur : epoch {best_epoch}, final={best_cer:.4f})")
            break

    if (time.time() - t_start) / 3600 > MAX_WALL_HOURS:
        print(f"ARRET : plafond de {MAX_WALL_HOURS}h atteint -- meilleur checkpoint deja sauvegarde (epoch {best_epoch}, final={best_cer:.4f})")
        break

print(f"\\ntermine en {(time.time()-t_start)/60:.1f} min total. Meilleur : epoch {best_epoch}, final={best_cer:.4f}")
pd.DataFrame(history).to_csv(f"{OUT_DIR}/training_history.csv", index=False)
""")

md("## Validation finale du MEILLEUR checkpoint + ecriture des predictions")

code("""
from transformers import VisionEncoderDecoderModel as _VED
model = _VED.from_pretrained(f"{OUT_DIR}/tridis_best").to(DEVICE)
model.eval()

val_preds = []
with torch.no_grad():
    for _, row in val_df.iterrows():
        image = Image.open(f"{IMAGE_DIR}/{row.ID}.jpg").convert("RGB")
        pv = processor(images=image, return_tensors="pt").pixel_values.to(DEVICE)
        pred = processor.batch_decode(model.generate(pv), skip_special_tokens=True)[0].strip()
        val_preds.append((row.ID, pred))

c, w, final = validate()
print(f"MEILLEUR checkpoint (epoch {best_epoch}) -- validation complete (475 ech.) :")
print(f"  CER {c:.4f}  WER {w:.4f}  final {final:.4f}")
print(f"pour reference : TRIDIS zero-shot final 0.4083 | TrOCR zero-shot final 0.5266 | Qwen round-6 final 0.1128 | vote4 (prod) final ~0.1017")

pd.DataFrame(val_preds, columns=["ID", "Target"]).to_csv(f"{OUT_DIR}/tridis_val_preds.csv", index=False)
print("ecrit tridis_val_preds.csv")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "tridis_finetune" / "tridis_finetune.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
