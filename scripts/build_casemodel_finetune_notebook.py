"""Genere notebooks/casemodel_finetune/casemodel_finetune.ipynb : fine-tune BERT-base-cased en
classification de tokens (3 classes : LOWER / CAP / OTHER) pour restaurer la casse des mots,
en s'appuyant sur le diagnostic deja fait dans STRATEGY.md :

- 24.9% des erreurs a distance d'edition 1 sont de la CASSE PURE (S<->s, A<->a...), et l'oracle
  casse-parfaite mesure sur v13 donne -11.3% relatif sur la metrique finale (0.1188 -> 0.1054) --
  un plafond reel, comparable en ampleur au vote a 3 CRNN (+7.8%).
- 4 tentatives par HEURISTIQUE ont echoue (frequence 33.6%, position 41.8%, re-scoring LM
  circulaire 57.4% pire que le hasard, table combinee -14.1%) -- toutes pour la meme raison :
  la casse suit des conventions CONTEXTUELLES formulaires du document legal du 17e ("by the Grace
  of God", "In Witnes whereof") qu'aucune regle de frequence/position ne capture.

Choix d'architecture (recherche menee avant construction, voir conversation) : BERT + tete de
classification de tokens est l'approche dominante dans la litterature pour le truecasing (NeMo,
AssemblyAI, plusieurs papiers academiques convergent sur ce design), et fournit un signal
CONTEXTUEL INDEPENDANT du LM caractere utilise au decodage -- contrairement a la tentative #3
(re-scoring avec le meme LM), donc pas circulaire. bert-base-cased (Google, Apache 2.0, 110M
params) est admissible sous la regle Zindi (licence permissive, pas de clause de restriction
transferee).

Distribution mesuree sur Train.csv (4098 lignes, 46209 mots) : LOWER 77.6%, CAP (majuscule
initiale) 19.4%, NOLETTER (ponctuation seule) 2.9%, MIXED 0.1%, UPPER 0.0% -- d'ou le choix de
3 classes (LOWER/CAP/OTHER) plutot que le schema a 4 classes habituel : UPPER et MIXED sont trop
rares pour justifier une classe dediee, et regroupes dans OTHER (a la reconstruction : la casse
ORIGINALE du mot decode est preservee telle quelle, plutot que de forcer une reconstruction
risquee sur des cas ambigus -- prudence motivee par le risque de "sur-correction sur input
deja propre" identifie dans la competition ICDAR 2026 HIPE-OCRepair sur la post-correction OCR
de documents historiques par LLM).

Entrainement UNIQUEMENT sur les donnees de la competition (train_split, hors val fige) --
conforme a la regle Zindi. La validation du GAIN REEL sur le vote de production (vote4) se fait
SEPAREMENT, en local (CPU, texte seul, pas besoin de GPU), avec le meme protocole hold-out +
bootstrap deja utilise pour TrOCR/TRIDIS -- CE notebook ne fait qu'entrainer et valider la
PRECISION DE CLASSIFICATION du modele de casse lui-meme (etape necessaire mais pas suffisante).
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
# Fine-tuning BERT pour restauration de casse (truecasing)

Modele leger (110M params, texte seul) entraine UNIQUEMENT sur les donnees de la competition
(hors val fige), pour predire la casse par mot (LOWER/CAP/OTHER) de maniere CONTEXTUELLE --
independant du LM caractere utilise au decodage, contrairement aux 4 tentatives heuristiques
precedentes qui ont toutes echoue (voir STRATEGY.md). Ce notebook entraine et valide la
PRECISION DE CLASSIFICATION du modele ; le gain reel sur le vote de production sera mesure
separement en local avec le protocole hold-out+bootstrap habituel.
""")

md("## Setup")

code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.49.0", "accelerate"], check=True)
""")

code("""
import os, time, json, re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

DATA_DIR = find_dir_with("Train.csv")

print("torch:", torch.__version__)
_tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
assert _tv >= (2, 6), f"torch {torch.__version__} < 2.6"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    sm = f"sm_{cc[0]}{cc[1]}"
    print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc} ({sm})")
    assert sm in torch.cuda.get_arch_list(), f"pas de kernels compiles pour {sm}"
print("device:", DEVICE)
""")

md("## Donnees : split train/val (hors val fige), labels de casse par mot")

code(f"""
FROZEN_VAL_IDS = set({FROZEN_VAL_IDS!r})
""")

code("""
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}
df = pd.read_csv(f"{DATA_DIR}/Train.csv")
df.columns = [c.strip().lstrip("\\ufeff") for c in df.columns]
df = df[~df.ID.isin(BAD_IDS)]
train_pool = df[~df.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
print(f"train_pool (hors val fige) : {len(train_pool)} lignes")

LABELS = ["LOWER", "CAP", "OTHER"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

def case_class(word):
    letters = [c for c in word if c.isalpha()]
    if not letters:
        return "OTHER"
    if all(c.islower() for c in letters):
        return "LOWER"
    if letters[0].isupper() and all(c.islower() for c in letters[1:]):
        return "CAP"
    return "OTHER"

def make_examples(rows):
    examples = []
    for text in rows:
        words = str(text).split()
        if not words:
            continue
        labels = [case_class(w) for w in words]
        lower_words = [w.lower() for w in words]
        examples.append((lower_words, labels))
    return examples

rng = np.random.default_rng(42)
perm = rng.permutation(len(train_pool))
n_val = max(1, int(0.1 * len(train_pool)))
val_idx, train_idx = perm[:n_val], perm[n_val:]
sub_train = train_pool.iloc[train_idx].Target.astype(str).tolist()
sub_val = train_pool.iloc[val_idx].Target.astype(str).tolist()

train_examples = make_examples(sub_train)
val_examples = make_examples(sub_val)
print(f"sub-train (fit) : {len(train_examples)} lignes  |  sub-val (early stopping) : {len(val_examples)} lignes")

label_counts = {}
for _, labels in train_examples:
    for l in labels:
        label_counts[l] = label_counts.get(l, 0) + 1
print("distribution des labels (sub-train) :", label_counts)
""")

md("## Tokenisation avec alignement mot -> sous-mots (label sur le premier sous-mot, -100 sinon)")

code("""
from transformers import BertTokenizerFast, BertForTokenClassification

TOKENIZER_NAME = "bert-base-cased"
tokenizer = BertTokenizerFast.from_pretrained(TOKENIZER_NAME)

MAX_LEN = 64  # p95 mots/ligne = 16 -> largement suffisant apres sous-tokenisation

class CaseDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        words, labels = self.examples[idx]
        enc = tokenizer(words, is_split_into_words=True, truncation=True,
                         max_length=MAX_LEN, padding="max_length", return_tensors="pt")
        word_ids = enc.word_ids(batch_index=0)
        label_ids = []
        prev_word = None
        for wid in word_ids:
            if wid is None:
                label_ids.append(-100)
            elif wid != prev_word:
                label_ids.append(LABEL2ID[labels[wid]])
            else:
                label_ids.append(-100)
            prev_word = wid
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(label_ids, dtype=torch.long)
        return item

train_ds = CaseDataset(train_examples)
val_ds = CaseDataset(val_examples)
print(f"train_ds : {len(train_ds)}  val_ds : {len(val_ds)}")
""")

md("## Modele et hyperparametres")

code("""
LR = 3e-5
WEIGHT_DECAY = 0.01
BATCH_SIZE = 32
MAX_EPOCHS = 20
PATIENCE = 4
GRAD_CLIP = 1.0
MAX_WALL_HOURS = 2.0  # tache legere -- garde-fou large, ne devrait jamais etre atteint

model = BertForTokenClassification.from_pretrained(TOKENIZER_NAME, num_labels=len(LABELS)).to(DEVICE)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
total_steps = len(train_loader) * MAX_EPOCHS
scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=total_steps)
print(f"total optimizer steps prevus : {total_steps}")
""")

md("## Smoke-test (3 pas reels, verifie l'absence de NaN et l'allocation memoire Adam)")

code("""
model.train()
_train_iter = iter(train_loader)
for _i in range(3):
    _batch = next(_train_iter)
    _batch = {k: v.to(DEVICE) for k, v in _batch.items()}
    _out = model(**_batch)
    assert torch.isfinite(_out.loss), f"perte non-finie : {_out.loss}"
    _out.loss.backward()
    _grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    optimizer.zero_grad()
    _healthy = np.isfinite(_grad_norm) and _grad_norm > 0
    print(f"  step {_i}: loss={_out.loss.item():.4f}  grad_norm={_grad_norm:.4f}  healthy={_healthy}")
    assert _healthy, f"smoke-test echoue au pas {_i}"
print("smoke-test OK -- reinitialisation du modele pour l'entrainement complet")

model = BertForTokenClassification.from_pretrained(TOKENIZER_NAME, num_labels=len(LABELS)).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=total_steps)
""")

md("## Boucle d'entrainement (fp32, early stopping sur accuracy per-mot du sub-val)")

code("""
def evaluate(loader):
    model.eval()
    total_loss = n_batches = 0
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            out = model(**batch)
            total_loss += out.loss.item(); n_batches += 1
            preds = out.logits.argmax(-1)
            mask = batch["labels"] != -100
            correct += (preds[mask] == batch["labels"][mask]).sum().item()
            total += mask.sum().item()
    return total_loss / max(n_batches, 1), correct / max(total, 1)

OUT_DIR = "/kaggle/working"
history = []
best_acc = -1.0
epochs_no_improve = 0
t_start = time.time()

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for batch in train_loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        train_loss += out.loss.item()
    train_loss /= len(train_loader)

    val_loss, val_acc = evaluate(val_loader)
    elapsed = (time.time() - t_start) / 60
    print(f"epoch {epoch:2d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
          f"val_acc={val_acc:.4f}  ({elapsed:.1f}min)", flush=True)
    history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})

    if val_acc > best_acc:
        best_acc = val_acc
        epochs_no_improve = 0
        model.save_pretrained(f"{OUT_DIR}/casemodel_best")
        tokenizer.save_pretrained(f"{OUT_DIR}/casemodel_best")
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print(f"early stopping (patience={PATIENCE}) a l'epoch {epoch}")
            break

    if (time.time() - t_start) / 3600 > MAX_WALL_HOURS:
        print(f"MAX_WALL_HOURS={MAX_WALL_HOURS} atteint, arret")
        break

pd.DataFrame(history).to_csv(f"{OUT_DIR}/casemodel_history.csv", index=False)
print(f"\\nmeilleure accuracy per-mot (sub-val) : {best_acc:.4f}")
""")

md("## Baseline de reference : accuracy si on predit toujours LOWER (classe majoritaire, 77.6%)")

code("""
baseline_correct = baseline_total = 0
for _, labels in val_examples:
    for l in labels:
        baseline_total += 1
        if l == "LOWER":
            baseline_correct += 1
print(f"baseline (toujours LOWER) : {baseline_correct/baseline_total:.4f}")
print(f"modele entraine            : {best_acc:.4f}")
print(f"le modele doit battre nettement la baseline pour etre utile -- sinon il n'a rien appris "
      f"de contextuel et ne vaut pas mieux que les heuristiques deja tentees.")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "casemodel_finetune" / "casemodel_finetune.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
