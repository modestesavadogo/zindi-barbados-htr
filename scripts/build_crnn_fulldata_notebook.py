"""Genere notebooks/crnn_fulldata/crnn_fulldata.ipynb : version Kaggle-native de l'entrainement
CRNN v13 "integral" (Train.csv complet 4096 lignes hors BAD_IDS + 166 pseudo-labels = 4262
lignes de train, aucune ligne mise de cote). Repart du checkpoint v13 de PRODUCTION original
(pas la tentative de pseudo-labeling seule qui avait ECHOUE plus tot cette session).

Prefere a la version Colab (notebooks/crnn_fulldata_colab) maintenant qu'un compte Kaggle
fonctionnel est disponible (compte d'Ibrahim, meme mecanisme reussi pour le round Qwen fulldata)
-- plus simple et plus fiable (pas de gestion de deconnexion/reprise manuelle).

Architecture verifiee, meme methode que crnn_pseudolabel : chargement strict=True + assertion
de reproduction de la baseline connue (~0.0706 CER) AVANT de reintegrer le val fige dans le
train -- verification faite pendant que ces lignes sont ENCORE un vrai hold-out, exactement au
bon moment methodologique.

ATTENTION -- meme aller simple que pour Qwen : une fois le val fige integre au train, plus de
selection "meilleur epoch par val_CER" possible pour la SUITE du round -- nombre d'epochs FIXE
et prudent (3), on garde le dernier. Validation uniquement par soumission leaderboard reelle
(via le vote).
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
# CRNN v13 -- entrainement integral (version Kaggle-native)

Continue le checkpoint v13 de PRODUCTION (55 epochs, val_CER 0.0708) en ajoutant les 475 lignes
jusqu'ici reservees a la validation + les 166 pseudo-labels du test. **A partir de la reprise de
l'entrainement, plus de hold-out interne pour cette lignee -- validation uniquement par
soumission leaderboard (via le vote).** Attache `barbados-htr-data`,
`barbados-v13-crnn-checkpoint`, `barbados-pseudo-labels-round1`.
""")

md("## GPU compat fix (identique aux autres notebooks CRNN de cette session)")

code("""
import subprocess, sys
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "torch==2.4.1", "--index-url", "https://download.pytorch.org/whl/cu118"],
    check=True,
)
""")

code("""
import os, re, json, math, random, time
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler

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

CKPT_DIR = find_dir_with("best_crnn.pt")
PSEUDO_DIR = find_dir_with("pseudo_labels.csv")
print("DATA_DIR:", DATA_DIR)
print("CKPT_DIR (v13):", CKPT_DIR)
print("PSEUDO_DIR:", PSEUDO_DIR)

TARGET_HEIGHT = 96   # VERIFIE par forensics sur le checkpoint (rnn.weight_ih_l0.shape=(1024,2560)
                      # -> cnn_out_h=5 -> img_height=96)
MAX_WIDTH = 3072
BATCH_SIZE = 16
LR = 5e-5             # 10x plus bas que le LR d'entrainement original (5e-4)
WEIGHT_DECAY = 1e-4
EPOCHS = 3             # court et prudent -- pas de val pour choisir le meilleur, on garde le dernier
MAX_WALL_HOURS = 3.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)
""")

md("## Vocabulaire (charge depuis le checkpoint v13, PAS reconstruit)")

code("""
vocab = json.load(open(f"{CKPT_DIR}/vocab.json", encoding="utf-8"))
print("num_classes (vocab v13):", len(vocab))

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

md("""
## Etape 1 : charger le val fige a part (POUR VERIFICATION SEULEMENT, avant integration)

Ces 475 lignes servent d'abord a VERIFIER que le checkpoint recharge reproduit la performance
connue -- exactement le bon moment pour ce test, puisqu'elles sont encore un vrai hold-out ici.
""")

code(f"""
BAD_IDS = {{"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}}

train_full_df = pd.read_csv(f"{{DATA_DIR}}/Train.csv")
train_full_df.columns = [c.strip().lstrip("\\ufeff") for c in train_full_df.columns]
train_full_df = train_full_df[~train_full_df.ID.isin(BAD_IDS)].reset_index(drop=True)
train_full_df["image_path"] = train_full_df.ID.apply(lambda i: f"{{IMAGE_DIR}}/{{i}}.jpg")

FROZEN_VAL_IDS = {FROZEN_VAL_IDS!r}
val_df_for_check = train_full_df[train_full_df.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
print(f"Train.csv complet : {{len(train_full_df)}} lignes  (dont {{len(val_df_for_check)}} "
      "vont servir a la verification AVANT d'etre integrees au train)")
""")

md("## Modele : reconstruction EXACTE de l'architecture v13 + chargement des poids")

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

state_dict = torch.load(f"{CKPT_DIR}/best_crnn.pt", map_location=DEVICE)
missing, unexpected = model.load_state_dict(state_dict, strict=True)
print(f"checkpoint v13 charge (strict=True) : missing={missing}, unexpected={unexpected}")
print(sum(p.numel() for p in model.parameters()) / 1e6, "M params")
""")

md("## Preprocessing (recette de production identique)")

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
    ref_words = ref.split()
    if len(ref_words) == 0:
        return 0.0 if len(pred.split()) == 0 else 1.0
    return edit_distance(pred.split(), ref_words) / len(ref_words)
""")

md("## Verification AVANT tout : le checkpoint recharge doit reproduire ~0.0706 CER sur le val fige")

code("""
val_widths_check = estimate_widths(val_df_for_check, TARGET_HEIGHT)
val_ds_check = LineDataset(val_df_for_check, tok, TARGET_HEIGHT, MAX_WIDTH, train=False)
val_loader_check = DataLoader(val_ds_check, batch_sampler=BucketBatchSampler(val_widths_check, BATCH_SIZE, shuffle=False),
                               collate_fn=collate_fn, num_workers=2)

model.eval()
preds, refs = [], []
val_target_by_id = dict(zip(val_df_for_check.ID, val_df_for_check.Target.astype(str)))
with torch.no_grad():
    for imgs, flat_labels, label_lengths, ids in val_loader_check:
        imgs = imgs.to(DEVICE)
        logits = model(imgs)
        batch_preds = logits.argmax(2).permute(1, 0).cpu().tolist()
        decoded = [tok.decode_greedy(p) for p in batch_preds]
        for _id, pred in zip(ids, decoded):
            preds.append(pred)
            refs.append(val_target_by_id[_id])

baseline_cer = sum(cer(p, r) for p, r in zip(preds, refs)) / len(preds)
baseline_wer = sum(wer(p, r) for p, r in zip(preds, refs)) / len(preds)
print(f"CER/WER du checkpoint v13 RECHARGE (doit etre proche de 0.0706/0.2642) : "
      f"{baseline_cer:.4f} / {baseline_wer:.4f}")
assert abs(baseline_cer - 0.0706) < 0.01, (
    f"CER rechargee ({baseline_cer:.4f}) trop eloignee de la valeur attendue -- "
    "verifier le chargement du checkpoint avant de continuer.")
print("verification OK : le checkpoint recharge reproduit bien la performance connue")
""")

md("## Donnees d'entrainement -- Train.csv COMPLET (val fige desormais inclus) + pseudo-labels")

code(f"""
pseudo_df = pd.read_csv(f"{{PSEUDO_DIR}}/pseudo_labels.csv")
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
print(f"train final (TOUT, val fige inclus + pseudo-labels) : {{len(train_df)}} lignes")

train_widths = estimate_widths(train_df, TARGET_HEIGHT)
train_ds = LineDataset(train_df, tok, TARGET_HEIGHT, MAX_WIDTH, train=True)
train_loader = DataLoader(train_ds, batch_sampler=BucketBatchSampler(train_widths, BATCH_SIZE, shuffle=True),
                           collate_fn=collate_fn, num_workers=2)
print("train batches:", len(train_loader))
""")

md("## Smoke-test (3 pas reels) avant le round complet")

code("""
ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

model.train()
_train_iter = iter(train_loader)
for _i in range(3):
    imgs, flat_labels, label_lengths, ids = next(_train_iter)
    imgs = imgs.to(DEVICE)
    flat_labels = flat_labels.to(DEVICE)
    optimizer.zero_grad()
    logits = model(imgs)
    input_lengths = torch.full((imgs.shape[0],), logits.shape[0], dtype=torch.long)
    log_probs = torch.log_softmax(logits, dim=2)
    loss = ctc_loss(log_probs, flat_labels, input_lengths, label_lengths)
    assert torch.isfinite(loss), f"perte non-finie : {loss}"
    loss.backward()
    grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    healthy = np.isfinite(grad_norm) and grad_norm > 0
    print(f"  step {_i}: loss={loss.item():.4f}  grad_norm={grad_norm:.4f}  healthy={healthy}")
    assert healthy, f"smoke-test echoue au pas {_i}"
print("smoke-test OK -- rechargement du checkpoint propre pour l'entrainement complet")

model = CRNN(num_classes=tok.num_classes, img_height=TARGET_HEIGHT).to(DEVICE)
model.load_state_dict(state_dict, strict=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
""")

md("## Boucle d'entrainement (EPOCHS fixe, pas de val pour choisir le meilleur -- on garde le dernier)")

code("""
scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))
WARMUP_STEPS = 50
global_step = 0
history = []
t_start = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train()
    t0 = time.time()
    total_loss = 0.0
    for imgs, flat_labels, label_lengths, ids in train_loader:
        imgs = imgs.to(DEVICE)
        flat_labels = flat_labels.to(DEVICE)

        global_step += 1
        if global_step <= WARMUP_STEPS:
            for g in optimizer.param_groups:
                g["lr"] = LR * global_step / WARMUP_STEPS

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

    dt = time.time() - t0
    print(f"epoch {epoch:02d}  train_loss {total_loss/len(train_loader):.4f}  ({dt:.0f}s)")
    history.append({"epoch": epoch, "train_loss": total_loss/len(train_loader)})

    torch.save(model.state_dict(), f"{OUT_DIR}/best_crnn.pt")  # on garde toujours le dernier (pas de val pour choisir)

    elapsed_h = (time.time() - t_start) / 3600
    if elapsed_h > MAX_WALL_HOURS:
        print(f"MAX_WALL_HOURS={MAX_WALL_HOURS} atteint apres epoch {epoch} -- arret propre")
        break

pd.DataFrame(history).to_csv(f"{OUT_DIR}/training_history.csv", index=False)
print(f"\\nentrainement termine, {len(history)} epoch(s) reellement faites")
""")

md("""
## Dump des logits (val fige + test) -- ATTENTION : le val fige est maintenant DANS le train
pour ce checkpoint, ces logits ne sont PLUS un hold-out valide, juste fournis pour compatibilite
de format. Seul test_logits.npz est un vrai signal (via soumission leaderboard sur le vote).
""")

code("""
model.eval()
json.dump(vocab, open(f"{OUT_DIR}/vocab.json", "w"), ensure_ascii=False, indent=2)

def dump_logits(ids, out_path):
    store = {}
    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for i, image_id in enumerate(ids):
            img = load_and_enhance(f"{IMAGE_DIR}/{image_id}.jpg")
            img = resize_to_height(img, TARGET_HEIGHT, MAX_WIDTH).astype(np.float32) / 255.0
            x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
            store[image_id] = model(x)[:, 0, :].cpu().numpy().astype(np.float16)
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(ids)} ({time.time()-t0:.0f}s)")
    np.savez_compressed(out_path, **store)
    print(f"wrote {out_path} ({len(store)} samples, {os.path.getsize(out_path)/1e6:.1f} MB)")

test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]

dump_logits(FROZEN_VAL_IDS, f"{OUT_DIR}/val_logits.npz")  # in-sample maintenant, format seulement
dump_logits(test_df.ID.tolist(), f"{OUT_DIR}/test_logits.npz")
print("done")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "crnn_fulldata" / "crnn_fulldata.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
