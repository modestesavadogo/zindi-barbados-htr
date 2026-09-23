"""Generates notebooks/trocr_finetune/trocr_finetune.ipynb : fine-tuning COMPLET (pas de LoRA --
le modele est assez petit) de microsoft/trocr-large-handwritten sur nos ~3600 lignes
d'entrainement, meme split fige que tout le reste de la session.

Hyperparametres choisis avec verification prealable (pas repris a l'aveugle d'ailleurs) :
- max_target_length=48 : mesure localement sous le tokenizer TrOCR sur les vraies cibles du
  train (p99=28, max=35 tokens -- tres different des 160 utilises pour Qwen, dont le
  tokenizer/prompt sont differents).
- Pretraitement image PAR DEFAUT (ViTImageProcessor, size=384, ecrasement en carre, pas de
  redimensionnement preservant le ratio + padding) : nos lignes ont un ratio largeur/hauteur
  median de 16.4 (jusqu'a 30) -- un redimensionnement preservant le ratio puis complete par du
  padding donnerait une hauteur de texte effective d'environ 23px sur un canevas de 384px,
  gaspillant la majorite des patches du ViT sur du vide. L'ecrasement, bien que deformant,
  utilise tout le canevas. Le test zero-shot (meme prealable) a deja produit des transcriptions
  coherentes avec ce prétraitement -- pas casse, donc pas de raison de changer deux variables
  (prétraitement ET fine-tuning) a la fois.
- LR=4e-5, AdamW, weight_decay=0.01, warmup lineaire ~10% des pas : pratique etablie pour le
  fine-tuning complet de TrOCR (pas LoRA, tous les ~558M parametres bougent).
- batch_size=8 : toutes les images font 384x384 fixe apres pretraitement, pas de complexite de
  padding variable comme pour Qwen -- un batching simple et sur.
- Jusqu'a 15 epochs, MEILLEUR checkpoint selon le CER de validation COMPLETE (475 ech., pas un
  sous-echantillon -- le cout est faible ici, ~0.4s/exemple mesure au zero-shot, donc pas besoin
  du compromis QUICK_VAL_N qui nous a deja trompes avec GRPO), arret anticipe si pas
  d'amelioration sur 3 epochs consecutives.
- decoder_start_token_id/pad_token_id fixes explicitement (pattern standard de fine-tuning
  TrOCR, repris du code de reference deja verifie sur la fiche TRIDIS).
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
# Fine-tuning complet de TrOCR-large-handwritten sur Barbados

Attache `barbados-htr-data`. Meme split fige (475 val / reste train) que tout le reste de la
session. Hyperparametres justifies en tete du script generateur -- voir STRATEGY.md pour le
detail des verifications faites avant ce lancement.
""")

md("## Setup (T4, pas de contournement Pascal -- inutile ici)")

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
random_state = np.random.default_rng(SEED)
torch.manual_seed(SEED)

MAX_TARGET_LENGTH = 48   # mesure localement : p99=28, max=35 tokens sous le tokenizer TrOCR
LR = 4e-5
WEIGHT_DECAY = 0.01
# BATCH_SIZE reduit de 8 a 4 + GRAD_ACCUM=2 (meme batch effectif 8) suite a l'OOM du premier
# lancement : fine-tuning COMPLET (609.7M parametres reels, mesure) en fp32 -- l'etat Adam
# (moments m et v, 2x la taille du modele) n'est alloue qu'au premier VRAI optimizer.step(),
# jamais atteint par le smoke-test (qui evite deliberement de gaspiller un pas sur des donnees
# factices) -- angle mort qui a laisse passer un smoke-test "reussi" avant un OOM plus loin
# dans la boucle reelle. Corrige aussi par un smoke-test qui appelle desormais .step().
BATCH_SIZE = 4
GRAD_ACCUM = 2
MAX_EPOCHS = 15
PATIENCE = 3             # arret si pas d'amelioration du CER de validation sur 3 epochs
GRAD_CLIP = 1.0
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
## Modele + processeur -- config decoder standard pour le fine-tuning TrOCR (decoder_start_token_id,
pad_token_id, vocab_size) -- pattern documente, pas invente ici.
""")

code("""
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten").to(DEVICE)

model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.vocab_size = model.config.decoder.vocab_size
model.generation_config.max_length = MAX_TARGET_LENGTH
model.generation_config.early_stopping = True
model.generation_config.no_repeat_ngram_size = 3
model.generation_config.num_beams = 4

n_params = sum(p.numel() for p in model.parameters())
print(f"parametres totaux (fine-tuning COMPLET, pas de LoRA) : {n_params:,}")
""")

md("""
## Dataset -- pretraitement image PAR DEFAUT (ecrasement 384x384, cf. justification en tete de
fichier), labels avec -100 sur le padding pour que la loss les ignore.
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

md("## Validation COMPLETE (475 ech., pas un sous-echantillon -- cout mesure faible pour ce modele)")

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
## Garde-fou avant la boucle complete : un pas d'entrainement + une validation sur un petit
sous-ensemble, pour verifier que rien ne plante avant de s'engager pour plusieurs epochs.
""")

code("""
# AMP (autocast+GradScaler) ABANDONNE ici : v3 a montre un NaN de gradient PERSISTANT sur 3 pas
# consecutifs, avec l'echelle du scaler qui redescend en continu (65536->32768->16384->8192)
# sans jamais se stabiliser -- ce n'est PAS la calibration normale de debut d'AMP (qui se
# stabilise typiquement en 1-2 pas), c'est une instabilite numerique reelle du calcul BACKWARD
# en fp16 (le forward, lui, restait sain : loss finie et raisonnable a chaque pas). Plutot que
# de bricoler l'echelle initiale du scaler (n'aurait pas corrige une instabilite structurelle,
# puisque la magnitude de l'echelle de perte n'affecte pas la precision fp16 de chaque
# activation interne), retour a un calcul fp32 complet -- plus lent et plus gourmand en memoire,
# mais numeriquement sur. BATCH_SIZE=4 + GRAD_ACCUM=2 (deja reduits suite a l'OOM du tout
# premier essai) sont conserves pour absorber le cout memoire de l'abandon d'AMP.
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
    # .step() INDISPENSABLE ici, pas seulement .backward() : AdamW n'alloue son etat persistant
    # (moments m et v, 2x la taille du modele) qu'au tout premier appel reel a .step() -- un
    # smoke-test qui l'evite passe a cote de l'essentiel du pic memoire (lecon deja tiree deux
    # fois cette session, pour GRPO et pour le premier essai de ce meme notebook).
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
print("smoke-test reussi (etat Adam alloue) -- la boucle complete peut demarrer")
""")

md("## Boucle d'entrainement : jusqu'a MAX_EPOCHS, meilleur checkpoint sur CER de validation, arret anticipe")

code("""
from transformers import get_linear_schedule_with_warmup

# steps_per_epoch compte les pas d'OPTIMISEUR reels (apres accumulation), pas les micro-batches
# -- sinon le scheduler avancerait GRAD_ACCUM fois trop vite par rapport aux vraies mises a jour.
steps_per_epoch = -(-len(train_loader) // GRAD_ACCUM)  # division entiere arrondie au superieur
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
        model.save_pretrained(f"{OUT_DIR}/trocr_best")
        processor.save_pretrained(f"{OUT_DIR}/trocr_best")
        print(f"  -> nouveau meilleur checkpoint (final={final:.4f}), sauvegarde")
    else:
        epochs_without_improvement += 1
        print(f"  pas d'amelioration ({epochs_without_improvement}/{PATIENCE})")
        if epochs_without_improvement >= PATIENCE:
            print(f"ARRET ANTICIPE : {PATIENCE} epochs sans amelioration (meilleur : epoch {best_epoch}, final={best_cer:.4f})")
            break

print(f"\\ntermine en {(time.time()-t_start)/60:.1f} min total. Meilleur : epoch {best_epoch}, final={best_cer:.4f}")
pd.DataFrame(history).to_csv(f"{OUT_DIR}/training_history.csv", index=False)
""")

md("## Validation finale du MEILLEUR checkpoint + ecriture des predictions")

code("""
from transformers import VisionEncoderDecoderModel as _VED
model = _VED.from_pretrained(f"{OUT_DIR}/trocr_best").to(DEVICE)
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
print(f"pour reference : TrOCR zero-shot final 0.5266 | Qwen round-6 final 0.1128 | vote4 (prod) final ~0.1017")

pd.DataFrame(val_preds, columns=["ID", "Target"]).to_csv(f"{OUT_DIR}/trocr_val_preds.csv", index=False)
print("ecrit trocr_val_preds.csv")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "trocr_finetune" / "trocr_finetune.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
