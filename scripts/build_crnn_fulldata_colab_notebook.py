"""Genere notebooks/crnn_fulldata_colab/crnn_fulldata_colab.ipynb : entrainement CRNN v13
"integral" (Train.csv complet 4098 lignes, hors 2 BAD_IDS = 4096 + 166 pseudo-labels = 4262
lignes de train) -- version Colab, sauvegarde/reprise sur Drive.

Repart du checkpoint v13 de PRODUCTION original (pas la tentative de pseudo-labeling seule qui
avait ECHOUE plus tot cette session -- 2 epochs, aucune amelioration, checkpoint reste identique
a l'original). Cette fois l'intervention est differente : ~641 lignes reelles supplementaires
(475 val + 166 pseudo-labels, +17.7% du volume original) au lieu de seulement 166 (+4.4%) --
volume nettement plus consequent, methode differente (donnees REELLES du val fige, pas juste
pseudo-labels).

ATTENTION -- meme aller simple methodologique que pour Qwen : une fois le val fige replace dans
le train, plus de hold-out interne pour cette lignee de checkpoint. Consequence pratique
importante : on ne peut plus choisir "le meilleur epoch par val_CER" comme le faisait
l'entrainement original -- on entraine un nombre FIXE et prudent d'epochs (peu, checkpoint deja
converge a 55 epochs, cf training_history.csv) et on garde le dernier. Validation uniquement par
soumission leaderboard reelle (via le vote, comme d'habitude).

CRNN est beaucoup plus rapide que Qwen par epoch (CTC + BiLSTM, pas de VLM) -- checkpoint Drive
quand meme actif par prudence, mais les deconnexions Colab sont moins probables de couper une
epoch en plein milieu.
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
# CRNN v13 -- entrainement integral (version Colab, sauvegarde/reprise sur Drive)

Continue le checkpoint v13 de PRODUCTION (55 epochs, val_CER 0.0708) en ajoutant les 475 lignes
jusqu'ici reservees a la validation + les 166 pseudo-labels du test. **A partir de ce round,
plus de hold-out interne pour cette lignee -- validation uniquement par soumission leaderboard
(via le vote).**

**Avant de lancer : Runtime > Modifier le type d'execution > T4 GPU.**
""")

md("## Etape 1 : token Kaggle (telechargement de dataset -- pas soumis au quota GPU)")

code("""
import os

KAGGLE_API_TOKEN = ""  # <-- COLLER LE TOKEN ICI (kaggle.com/settings -> API -> Create New Token)
assert KAGGLE_API_TOKEN, "renseigner KAGGLE_API_TOKEN ci-dessus avant de continuer"

os.makedirs("/root/.kaggle", exist_ok=True)
with open("/root/.kaggle/access_token", "w") as f:
    f.write(KAGGLE_API_TOKEN)
os.chmod("/root/.kaggle/access_token", 0o600)
print("credentials Kaggle installes")
""")

md("## Etape 2 : Google Drive (checkpoint de reprise)")

code("""
from google.colab import drive
drive.mount("/content/drive")

DRIVE_CKPT_DIR = "/content/drive/MyDrive/barbados_crnn_fulldata_ckpt"
os.makedirs(DRIVE_CKPT_DIR, exist_ok=True)
print("dossier de checkpoint Drive :", DRIVE_CKPT_DIR)
""")

md("## Etape 3 : telecharger les donnees + le checkpoint v13 de production + pseudo-labels")

code("""
!pip install -q kaggle
!mkdir -p /content/data /content/v13_ckpt /content/pseudo
!kaggle datasets download -d modestesavadogomaths/barbados-htr-data -p /content/data --unzip
!kaggle datasets download -d modestesavadogomaths/barbados-v13-crnn-checkpoint -p /content/v13_ckpt --unzip
!kaggle datasets download -d modestesavadogomaths/barbados-pseudo-labels-round1 -p /content/pseudo --unzip
print("telechargements termines")
""")

code("""
import re, math, time, random
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def find_dir_with(base, filename):
    for root, dirs, files_ in os.walk(base):
        if filename in files_:
            return root
    raise FileNotFoundError(f"{filename} introuvable sous {base}")

DATA_DIR = find_dir_with("/content/data", "Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
CKPT_DIR = find_dir_with("/content/v13_ckpt", "best_crnn.pt")

TARGET_HEIGHT = 96   # VERIFIE par forensics sur le checkpoint (voir build_crnn_pseudolabel_notebook.py)
MAX_WIDTH = 3072
BATCH_SIZE = 16
LR = 5e-5             # 10x plus bas que le LR d'entrainement original (5e-4)
WEIGHT_DECAY = 1e-4
EPOCHS = 3             # court et prudent -- pas de val pour choisir le meilleur, on garde le dernier
CHECKPOINT_EVERY_BATCHES = 100  # sauvegarde Drive en cours d'epoch, par prudence

print("torch:", torch.__version__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert torch.cuda.is_available(), (
    "Pas de GPU detecte -- verifier Runtime > Modifier le type d'execution > T4 GPU.")
print(f"GPU: {torch.cuda.get_device_name()}")
print("DATA_DIR:", DATA_DIR, " CKPT_DIR:", CKPT_DIR)
""")

md("## Etape 4 : vocabulaire (charge depuis le checkpoint v13, ordre des indices doit matcher)")

code("""
vocab = json.load(open(f"{CKPT_DIR}/vocab.json", encoding="utf-8"))
print("num_classes :", len(vocab))

class CharTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.char_to_idx = {c: i for i, c in enumerate(vocab)}
        self.blank_idx = 0

    def encode(self, text):
        return [self.char_to_idx[c] for c in text]

    def decode_greedy(self, indices):
        out, prev = [], None
        for idx in indices:
            if idx != prev and idx != self.blank_idx:
                out.append(self.vocab[idx])
            prev = idx
        return "".join(out)

    @property
    def num_classes(self):
        return len(self.vocab)

tok = CharTokenizer(vocab)
""")

md("## Etape 5 : donnees -- Train.csv COMPLET + pseudo-labels, plus de split train/val")

code(f"""
BAD_IDS = {{"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}}

train_full_df = pd.read_csv(f"{{DATA_DIR}}/Train.csv")
train_full_df.columns = [c.strip().lstrip("\\ufeff") for c in train_full_df.columns]
train_full_df = train_full_df[~train_full_df.ID.isin(BAD_IDS)].reset_index(drop=True)
train_full_df["image_path"] = train_full_df.ID.apply(lambda i: f"{{IMAGE_DIR}}/{{i}}.jpg")
print(f"Train.csv complet : {{len(train_full_df)}} lignes -- TOUTES utilisees pour l'entrainement")

pseudo_dir = find_dir_with("/content/pseudo", "pseudo_labels.csv")
pseudo_df = pd.read_csv(f"{{pseudo_dir}}/pseudo_labels.csv")
overlap = set(pseudo_df.ID) & set(train_full_df.ID)
assert not overlap, f"fuite detectee : {{len(overlap)}} IDs"

pl_chars = set()
for t in pseudo_df.Target.astype(str):
    pl_chars.update(t)
missing_chars = pl_chars - set(vocab)
assert not missing_chars, f"caracteres pseudo-labels absents du vocab : {{missing_chars}}"
pseudo_df["image_path"] = pseudo_df.ID.apply(lambda i: f"{{IMAGE_DIR}}/{{i}}.jpg")
print(f"pseudo-labels : {{len(pseudo_df)}} lignes (0 chevauchement, vocab compatible)")

train_df = pd.concat([train_full_df[["ID", "Target", "image_path"]],
                       pseudo_df[["ID", "Target", "image_path"]]], ignore_index=True)
print(f"train final : {{len(train_df)}} lignes")
""")

md("## Etape 6 : preprocessing + augmentation (recette de production identique)")

code("""
def load_and_enhance(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)

def resize_to_height(img, target_height=96, max_width=3072):
    h, w = img.shape[:2]
    scale = target_height / h
    new_w = min(max_width, max(1, round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (new_w, target_height), interpolation=interp)

def pad_to_width(img, target_width, pad_value=255):
    h, w = img.shape[:2]
    if w >= target_width:
        return img[:, :target_width]
    pad = np.full((h, target_width - w), pad_value, dtype=img.dtype)
    return np.concatenate([img, pad], axis=1)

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

class LineDataset(Dataset):
    def __init__(self, df, tokenizer, target_height, max_width, train=False):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.target_height = target_height
        self.max_width = max_width
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = load_and_enhance(row.image_path)
        if self.train:
            img = augment(img)
        img = resize_to_height(img, self.target_height, self.max_width)
        img = img.astype(np.float32) / 255.0
        label = self.tokenizer.encode(str(row.Target)) if self.tokenizer is not None and "Target" in row else None
        return img, label, row.ID

def collate_fn(batch):
    imgs, labels, ids = zip(*batch)
    max_w = max(im.shape[1] for im in imgs)
    padded = np.stack([pad_to_width(im, max_w, pad_value=1.0) for im in imgs])
    img_tensor = torch.from_numpy(padded).unsqueeze(1).float()
    if labels[0] is None:
        return img_tensor, None, None, list(ids)
    label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
    flat_labels = torch.tensor([c for l in labels for c in l], dtype=torch.long)
    return img_tensor, flat_labels, label_lengths, list(ids)

class BucketBatchSampler(Sampler):
    def __init__(self, widths, batch_size, shuffle=True):
        self.order = np.argsort(widths)
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        batches = [self.order[i:i + self.batch_size].tolist() for i in range(0, len(self.order), self.batch_size)]
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.order) / self.batch_size)

def estimate_widths(df, target_height):
    widths = []
    for row in df.itertuples():
        with Image.open(row.image_path) as im:
            w, h = im.size
        widths.append(round(target_height * w / h))
    return np.array(widths)

train_widths = estimate_widths(train_df, TARGET_HEIGHT)
train_ds = LineDataset(train_df, tok, TARGET_HEIGHT, MAX_WIDTH, train=True)
train_loader = DataLoader(train_ds, batch_sampler=BucketBatchSampler(train_widths, BATCH_SIZE, shuffle=True),
                           collate_fn=collate_fn, num_workers=2)
print("train batches :", len(train_loader))
""")

md("## Etape 7 : modele -- reconstruction EXACTE + chargement (reprise Drive prioritaire)")

code("""
class CRNN(nn.Module):
    def __init__(self, num_classes, img_height=96, rnn_hidden=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(512, 512, 2, 1, 0), nn.ReLU(inplace=True),
        )
        cnn_out_h = img_height // 16 - 1
        self.rnn = nn.LSTM(512 * cnn_out_h, rnn_hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x):
        feat = self.cnn(x)
        b, c, h, w = feat.shape
        feat = feat.permute(0, 3, 1, 2).reshape(b, w, c * h)
        rnn_out, _ = self.rnn(feat)
        logits = self.fc(rnn_out)
        return logits.permute(1, 0, 2)

model = CRNN(num_classes=tok.num_classes, img_height=TARGET_HEIGHT).to(DEVICE)

drive_ckpt_path = os.path.join(DRIVE_CKPT_DIR, "barbados_crnn_v13_fulldata_training_ckpt.pt")
drive_progress_path = os.path.join(DRIVE_CKPT_DIR, "barbados_crnn_v13_fulldata_progress.json")
if os.path.exists(drive_ckpt_path) and os.path.exists(drive_progress_path):
    state_dict = torch.load(drive_ckpt_path, map_location=DEVICE)
    progress = json.load(open(drive_progress_path))
    print(f"REPRISE depuis Drive : epoch {progress['epoch']}, batch {progress['batch_in_epoch']}")
else:
    state_dict = torch.load(f"{CKPT_DIR}/best_crnn.pt", map_location=DEVICE)
    progress = {"epoch": 1, "batch_in_epoch": 0}
    print("PREMIER LANCEMENT -- depart du checkpoint v13 de production")

missing, unexpected = model.load_state_dict(state_dict, strict=True)
print(f"charge (strict=True) : missing={missing}, unexpected={unexpected}")
""")

md("## Etape 8 : entrainement AVEC CHECKPOINT DRIVE PERIODIQUE (pas de val -- garde le dernier epoch)")

code("""
ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

def save_drive_checkpoint(epoch, batch_in_epoch):
    torch.save(model.state_dict(), drive_ckpt_path)
    json.dump({"epoch": epoch, "batch_in_epoch": batch_in_epoch},
               open(drive_progress_path, "w"))
    print(f"  -> checkpoint Drive sauvegarde (epoch {epoch}, batch {batch_in_epoch})")

start_epoch = progress["epoch"]
start_batch = progress["batch_in_epoch"]

for epoch in range(start_epoch, EPOCHS + 1):
    model.train()
    t0 = time.time()
    total_loss = 0.0
    n_batches_done = 0
    for bi, (imgs, flat_labels, label_lengths, ids) in enumerate(train_loader):
        if epoch == start_epoch and bi < start_batch:
            continue  # deja fait avant la derniere sauvegarde de CETTE epoch
        imgs = imgs.to(DEVICE)
        flat_labels = flat_labels.to(DEVICE)

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
            logits = model(imgs)
        logits = logits.float()
        input_lengths = torch.full((imgs.shape[0],), logits.shape[0], dtype=torch.long)
        log_probs = torch.log_softmax(logits, dim=2)
        loss = ctc_loss(log_probs, flat_labels, input_lengths, label_lengths)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        n_batches_done += 1

        if (bi + 1) % 50 == 0:
            print(f"  epoch {epoch} [{bi+1}/{len(train_loader)}]  loss {total_loss/n_batches_done:.4f}  "
                  f"({(time.time()-t0)/60:.1f}min)", flush=True)
        if (bi + 1) % CHECKPOINT_EVERY_BATCHES == 0:
            save_drive_checkpoint(epoch, bi + 1)

    print(f"epoch {epoch} termine  avg_loss {total_loss/max(n_batches_done,1):.4f}  ({(time.time()-t0)/60:.1f}min)")
    save_drive_checkpoint(epoch + 1, 0)  # epoch+1/batch 0 = pret pour l'epoch suivante

print(f"\\nEntrainement termine ({EPOCHS} epochs).")
""")

md("## Etape 9 : dump des logits (val fige + test) avec le checkpoint final -- format compatible production")

code("""
model.eval()

FROZEN_VAL_IDS = %r

def dump_logits(ids, out_path):
    store = {}
    t0 = time.time()
    with torch.no_grad():
        for i, image_id in enumerate(ids):
            img = load_and_enhance(f"{IMAGE_DIR}/{image_id}.jpg")
            img = resize_to_height(img, TARGET_HEIGHT, MAX_WIDTH).astype(np.float32) / 255.0
            x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
            store[image_id] = model(x)[:, 0, :].cpu().numpy().astype(np.float16)
            if (i + 1) %% 200 == 0:
                print(f"  {i+1}/{len(ids)} ({time.time()-t0:.0f}s)")
    np.savez_compressed(out_path, **store)
    print(f"wrote {out_path} ({len(store)} samples)")

test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]

PREFIX = "barbados_crnn_v13_fulldata"  # nom explicite : projet_modele_etape, prefixe sur tous les exports

os.makedirs("/content/output", exist_ok=True)
json.dump(vocab, open(f"/content/output/{PREFIX}_vocab.json", "w"), ensure_ascii=False, indent=2)
torch.save(model.state_dict(), f"/content/output/{PREFIX}_model.pt")

dump_logits(FROZEN_VAL_IDS, f"/content/output/{PREFIX}_val_logits.npz")
dump_logits(test_df.ID.tolist(), f"/content/output/{PREFIX}_test_logits.npz")
print("termine")
""" % (FROZEN_VAL_IDS,))

md("## Etape 10 : telecharger les resultats")

code("""
import shutil
for fname in [f"{PREFIX}_vocab.json", f"{PREFIX}_model.pt", f"{PREFIX}_val_logits.npz", f"{PREFIX}_test_logits.npz"]:
    shutil.copy(f"/content/output/{fname}", os.path.join(DRIVE_CKPT_DIR, fname))
print("copie sur Drive terminee -- renvoyer les 4 fichiers (noms prefixes barbados_crnn_v13_fulldata_...)")

from google.colab import files
files.download(f"/content/output/{PREFIX}_vocab.json")
files.download(f"/content/output/{PREFIX}_val_logits.npz")
files.download(f"/content/output/{PREFIX}_test_logits.npz")
""")

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "crnn_fulldata_colab" / "crnn_fulldata_colab.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
