"""Generates notebooks/htrvt_crnn/htrvt_crnn.ipynb: a from-scratch model inspired by the
HTR-VT paper (Zhao et al., Pattern Recognition 2025) -- ResNet-style CNN backbone -> small
Vision Transformer encoder -> CTC head, trained with SAM optimizer + feature-level span masking.

Deliberately NOT a blind port of the paper's exact config:
- Their fixed 512x64 input resolution would catastrophically compress our lines (up to ~2900px
  at h=96, vs IAM's much shorter phrases) -- the same failure mode already ruled out for TrOCR.
  Kept our own proven variable-width, height-normalized, bucketed preprocessing instead.
- Their stride pattern (standard ResNet, 16x downsample in both dims) would give T ~= W/16,
  which for our longest/most-repetitive 120-char labels risks violating CTC's T >= label_length
  (+ repeats) feasibility constraint. Modified later-layer strides to (2,1) instead of (2,2),
  matching our own CRNN's already-validated 4x width / 16x height downsample ratio.
- Batch size kept at 16 (not their 128): their batch size was calibrated for uniform 512x64
  inputs; ours vary up to ~2900px wide, a very different memory profile.
- Same timing-projection guardrail as the Qwen notebook, since SAM doubles compute per step
  (two forward-backward passes) and this is an unproven-on-our-data training regime.

Same CTC head as our CRNN, so all existing LM/beam-search/forced-alignment infrastructure
(src/lm.py, src/decode_lm.py, src/forced_align.py) applies unchanged to this model's logits.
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
# HTR-VT-inspired model: ResNet backbone + small ViT encoder + CTC, SAM optimizer, span masking

Adapted (not ported) from Zhao et al. 2025 -- see script docstring for what was deliberately
changed and why. Attach `barbados-htr-data`.
""")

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

TARGET_HEIGHT = 96
MAX_WIDTH = 3072
BATCH_SIZE = 16
EPOCHS = 20  # diagnostic cap, raised slightly from 15: the LR warmup alone (1000 steps, ~4.4
             # epochs at 227 batches/epoch) needs room to complete before judging whether the
             # model recovers. Two prior attempts collapsed (masking-on and masking-off both
             # produced flat, non-decreasing loss) -- confirm the real fix works cheaply before
             # committing hours to a full run.
LR = 5e-4
WEIGHT_DECAY = 0.05          # HTR-VT used a notably high 0.5; going more conservative first pass
SAM_RHO = 0.05                # SAM neighborhood radius (unused when USE_SAM=False)
USE_SAM = False  # SAM ablation: three consecutive runs (baseline, masking-warmup-off,
                 # LR-warmup) all converged to the IDENTICAL degenerate CER 0.983959. Masking
                 # and LR warmup were independently ruled out by direct ablation -- SAM is the
                 # one remaining common factor across all three. Testing plain AdamW cleanly.
VAL_FRAC = 0.12
PATIENCE = 10
MASK_WARMUP_EPOCHS = 5  # span masking OFF for these epochs. Root-caused the first failed run:
                        # masking 40% of tokens from a randomly-initialized network, stacked on
                        # top of SAM's already-noisy double-gradient step, likely denied the model
                        # enough clean signal to ever find the initial CTC blank/alignment
                        # structure -- the same "bootstrap" phase the CRNN needed epochs 1-5 for,
                        # but that one had clean (unmasked) gradients throughout.
MASK_RATIO = 0.4
MASK_SPAN = 8
BAD_IDS = {"79tMUVyfIdy3GzkG"}  # confirmed bad label from the data audit

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(), "compute capability:", torch.cuda.get_device_capability())
print("device:", DEVICE)
""")

md("## Vocab + same group-aware split as the CRNN runs (direct comparability), minus the bad label")

code("""
BLANK = "<blank>"

def build_vocab(texts):
    chars = set()
    for t in texts:
        chars.update(t)
    return [BLANK] + sorted(chars)

class CharTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.char_to_idx = {c: i for i, c in enumerate(vocab)}
        self.blank_idx = 0
    def encode(self, text):
        return [self.char_to_idx[c] for c in text]
    @property
    def num_classes(self):
        return len(self.vocab)

from sklearn.model_selection import GroupShuffleSplit

def make_group_key(text, prefix_len=20):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())[:prefix_len]

train_full_df = pd.read_csv(f"{DATA_DIR}/Train.csv")
train_full_df = train_full_df[~train_full_df.ID.isin(BAD_IDS)].reset_index(drop=True)
vocab = build_vocab(train_full_df.Target.tolist())
tok = CharTokenizer(vocab)
json.dump(vocab, open(f"{OUT_DIR}/vocab.json", "w"), ensure_ascii=False, indent=2)
print("num_classes:", tok.num_classes)

train_full_df["group"] = train_full_df["Target"].apply(make_group_key)
gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=SEED)
train_idx, val_idx = next(gss.split(train_full_df, groups=train_full_df["group"]))
train_df = train_full_df.iloc[train_idx].drop(columns="group").reset_index(drop=True)
val_df = train_full_df.iloc[val_idx].drop(columns="group").reset_index(drop=True)
assert not (set(train_full_df.iloc[train_idx].group) & set(train_full_df.iloc[val_idx].group))
print("train:", len(train_df), " val:", len(val_df))
""")

md("## Preprocessing + augmentation + Dataset (same proven pipeline as the CRNN)")

code("""
def load_and_enhance(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)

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
    # proven config (val final 0.1030 after LM) -- mild rotation+shear, contrast jitter, blur.
    # A more aggressive version (elastic warp, erode/dilate, gamma, noise) was tested earlier
    # this session and was clearly worse (overfitting is real here, but pixel-level distortion
    # is not the fix -- that's exactly why span masking, a feature-level regularizer, is the
    # bet in this notebook instead).
    h, w = img.shape[:2]
    angle = random.uniform(-2.5, 2.5)
    shear = random.uniform(-0.08, 0.08)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[0, 1] += shear
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    if random.random() < 0.5:
        img = np.clip(img.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-15, 15), 0, 255).astype(np.uint8)
    if random.random() < 0.2:
        img = cv2.GaussianBlur(img, (random.choice([3, 5]),) * 2, 0)
    return img

class LineDataset(Dataset):
    def __init__(self, df, image_dir, tokenizer, target_height, max_width, train=False):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.target_height = target_height
        self.max_width = max_width
        self.train = train
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = load_and_enhance(f"{self.image_dir}/{row.ID}.jpg")
        if self.train:
            img = augment(img)
        img = resize_to_height(img, self.target_height, self.max_width).astype(np.float32) / 255.0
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

from PIL import Image
def estimate_widths(df, image_dir, target_height):
    widths = []
    for _id in df.ID:
        with Image.open(f"{image_dir}/{_id}.jpg") as im:
            w, h = im.size
        widths.append(round(target_height * w / h))
    return np.array(widths)

train_widths = estimate_widths(train_df, IMAGE_DIR, TARGET_HEIGHT)
val_widths = estimate_widths(val_df, IMAGE_DIR, TARGET_HEIGHT)
train_ds = LineDataset(train_df, IMAGE_DIR, tok, TARGET_HEIGHT, MAX_WIDTH, train=True)
val_ds = LineDataset(val_df, IMAGE_DIR, tok, TARGET_HEIGHT, MAX_WIDTH, train=False)
train_loader = DataLoader(train_ds, batch_sampler=BucketBatchSampler(train_widths, BATCH_SIZE, shuffle=True),
                           collate_fn=collate_fn, num_workers=2)
val_loader = DataLoader(val_ds, batch_sampler=BucketBatchSampler(val_widths, BATCH_SIZE, shuffle=False),
                         collate_fn=collate_fn, num_workers=2)
print("train batches:", len(train_loader), "val batches:", len(val_loader))
""")

md("""
## Model: ResNet-style backbone -> ViT encoder -> CTC head

Width downsample kept at 4x and height at 16x, matching our own CRNN's already-validated
ratio (T = W/4 comfortably exceeds our max label length of 120 + repeats), NOT the paper's
uniform 16x/16x -- that would risk T < label_length for our longest, most repetitive lines.
""")

code("""
class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != (1, 1) or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))
    def forward(self, x):
        identity = self.downsample(x) if self.downsample is not None else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)

class ResNetBackbone(nn.Module):
    \"\"\"conv1+maxpool: 4x/4x. layer1: no downsample. layer2/3: (2,1) -- height only.
    Total: width /4, height /16, 256 output channels.\"\"\"
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1))
        self.layer1 = nn.Sequential(BasicBlock(64, 64, (1, 1)), BasicBlock(64, 64, (1, 1)))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, (2, 1)), BasicBlock(128, 128, (1, 1)))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, (2, 1)), BasicBlock(256, 256, (1, 1)))
    def forward(self, x):
        return self.layer3(self.layer2(self.layer1(self.stem(x))))  # (B, 256, H/16, W/4)

def sinusoidal_position_embedding(T, dim, device):
    pos = torch.arange(T, device=device).unsqueeze(1).float()
    i = torch.arange(dim, device=device).unsqueeze(0).float()
    angle = pos / torch.pow(10000, (2 * (i // 2)) / dim)
    pe = torch.zeros(T, dim, device=device)
    pe[:, 0::2] = torch.sin(angle[:, 0::2])
    pe[:, 1::2] = torch.cos(angle[:, 1::2])
    return pe

class SpanMask(nn.Module):
    \"\"\"Feature-level regularizer (train-time only): mask contiguous spans of sequence tokens
    with a learnable embedding. Operates on abstract post-CNN features, not pixels -- unlike
    pixel-space augmentation, this can't shift the input distribution away from real images.\"\"\"
    def __init__(self, dim, ratio=0.4, span=8):
        super().__init__()
        self.ratio = ratio
        self.span = span
        self.mask_token = nn.Parameter(torch.randn(dim) * 0.02)
        self.enabled = True  # set False during the bootstrap warmup (see training loop)
    def forward(self, x):  # x: (B, T, D)
        if not self.training or not self.enabled:
            return x
        b, t, d = x.shape
        n_mask = int(t * self.ratio)
        out = x.clone()
        for bi in range(b):
            masked = 0
            tries = 0
            while masked < n_mask and tries < t:
                start = random.randint(0, max(t - 1, 0))
                length = min(self.span, t - start)
                out[bi, start:start + length] = self.mask_token
                masked += length
                tries += 1
        return out

class HTRVTModel(nn.Module):
    def __init__(self, num_classes, d_model=768, n_layers=4, n_heads=6, ffn_dim=3072,
                 mask_ratio=0.4, mask_span=8):
        super().__init__()
        self.backbone = ResNetBackbone()
        self.proj = None  # built lazily once we know backbone output height
        self.d_model = d_model
        self.span_mask = SpanMask(d_model, mask_ratio, mask_span)
        enc_layer = nn.TransformerEncoderLayer(d_model, n_heads, ffn_dim, dropout=0.1,
                                                activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        feat = self.backbone(x)              # (B, C, H', W')
        b, c, h, w = feat.shape
        feat = feat.permute(0, 3, 1, 2).reshape(b, w, c * h)  # (B, T=W', C*H')
        if self.proj is None or self.proj.in_features != c * h:
            self.proj = nn.Linear(c * h, self.d_model).to(feat.device)
        feat = self.proj(feat)
        feat = feat + sinusoidal_position_embedding(w, self.d_model, feat.device).unsqueeze(0)
        feat = self.span_mask(feat)
        feat = self.encoder(feat)
        logits = self.fc(feat)                # (B, T, num_classes)
        return logits.permute(1, 0, 2)         # (T, B, num_classes) for CTCLoss

model = HTRVTModel(num_classes=tok.num_classes, mask_ratio=MASK_RATIO, mask_span=MASK_SPAN).to(DEVICE)
# run one dummy batch so the lazily-built projection layer's params are registered before the optimizer is built
with torch.no_grad():
    dummy = torch.zeros(1, 1, TARGET_HEIGHT, 256, device=DEVICE)
    model(dummy)
print(sum(p.numel() for p in model.parameters()) / 1e6, "M params")
""")

md("## SAM optimizer (standard reference implementation: ascent step to a nearby worst-case point, then the real update from there)")

code("""
class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer_cls, rho=0.05, **kwargs):
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer_cls(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = torch.norm(torch.stack([
            p.grad.norm(2) for group in self.param_groups for p in group["params"] if p.grad is not None
        ]), 2)
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale
                p.add_(e_w)
                self.state[p]["e_w"] = e_w
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or p not in self.state or "e_w" not in self.state[p]:
                    continue
                p.sub_(self.state[p]["e_w"])
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

class PlainOptimizerWrapper:
    \"\"\"Same first_step/second_step/.base_optimizer interface as SAM, but first_step is a
    no-op and second_step just does a normal update -- lets the training loop stay unchanged
    while cleanly ablating SAM out. Used to test the hypothesis that SAM's adversarial
    perturbation, applied to a freshly-initialized network, is what's causing this
    architecture to collapse to a degenerate all-blank CTC output (three consecutive runs
    converged to the identical CER 0.983959, unaffected by two other independent fixes --
    span-masking warmup and LR warmup -- which rules both of those out and leaves SAM as the
    one remaining common factor).\"\"\"
    def __init__(self, params, base_optimizer_cls, **kwargs):
        self.base_optimizer = base_optimizer_cls(params, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
    def first_step(self, zero_grad=False):
        if zero_grad:
            self.zero_grad()
    def second_step(self, zero_grad=False):
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()
    def zero_grad(self):
        self.base_optimizer.zero_grad()
""")

md("## Timing guardrail (SAM = 2 forward-backward passes per step; measure real cost before committing hours)")

code("""
base_optimizer_kwargs = dict(lr=LR, weight_decay=WEIGHT_DECAY)
optimizer_cls = SAM if USE_SAM else PlainOptimizerWrapper
optimizer = optimizer_cls(model.parameters(), torch.optim.AdamW, rho=SAM_RHO, **base_optimizer_kwargs) \\
    if USE_SAM else optimizer_cls(model.parameters(), torch.optim.AdamW, **base_optimizer_kwargs)
print("optimizer:", "SAM" if USE_SAM else "plain AdamW (SAM ablation)")
ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

WARMUP_BATCHES = 15
MAX_PROJECTED_HOURS = 3.0

model.train()
t_warm = time.time()
done = 0
for imgs, flat_labels, label_lengths, ids in train_loader:
    if done >= WARMUP_BATCHES:
        break
    imgs = imgs.to(DEVICE); flat_labels = flat_labels.to(DEVICE)
    logits = model(imgs)
    input_lengths = torch.full((imgs.shape[0],), logits.shape[0], dtype=torch.long)
    loss = ctc_loss(torch.log_softmax(logits, dim=2), flat_labels, input_lengths, label_lengths)
    loss.backward()
    optimizer.first_step(zero_grad=True)
    logits2 = model(imgs)
    loss2 = ctc_loss(torch.log_softmax(logits2, dim=2), flat_labels, input_lengths, label_lengths)
    loss2.backward()
    optimizer.second_step(zero_grad=True)
    done += 1

sec_per_batch = (time.time() - t_warm) / max(done, 1)
projected_epoch_hours = sec_per_batch * len(train_loader) / 3600
projected_total_hours = projected_epoch_hours * EPOCHS
print(f"warmup: {done} batches, {sec_per_batch:.2f}s/batch")
print(f"projected: {projected_epoch_hours:.2f}h/epoch, {projected_total_hours:.2f}h for {EPOCHS} epochs")
if projected_total_hours > MAX_PROJECTED_HOURS:
    EPOCHS = max(5, int(MAX_PROJECTED_HOURS / max(projected_epoch_hours, 0.01)))
    print(f"WARNING: projected time exceeds {MAX_PROJECTED_HOURS}h cap -> reducing EPOCHS to {EPOCHS}")
""")

md("## Training loop")

code("""
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer.base_optimizer, T_max=max(EPOCHS, 1))
LR_WARMUP_STEPS = 1000  # matches the paper's recipe exactly ("warm-up-cosine schedule, 1000
                        # warmup iterations") -- the diagnostic run that had flat, non-decreasing
                        # loss for 6 straight epochs regardless of span-masking on/off had this
                        # missing: cosine DECAY was implemented, but not the warmup RAMP. Training
                        # a from-scratch Transformer at full LR from step 1, stacked with SAM's own
                        # perturbation step, is a well-documented recipe for exactly this failure.
global_step = 0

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

def decode_greedy(indices, blank_idx=0):
    out, prev = [], None
    for i in indices:
        if i != prev and i != blank_idx:
            out.append(vocab[i])
        prev = i
    return "".join(out)

def run_validation():
    model.eval()
    char_ed = char_len = word_ed = word_len = 0
    with torch.no_grad():
        for imgs, flat_labels, label_lengths, ids in val_loader:
            imgs = imgs.to(DEVICE)
            logits = model(imgs)
            preds = logits.argmax(2).permute(1, 0).cpu().tolist()
            offset = 0
            for i, _id in enumerate(ids):
                pred = decode_greedy(preds[i])
                ref = str(val_df.set_index("ID").loc[_id, "Target"])
                char_ed += edit_distance(list(pred), list(ref)); char_len += max(len(ref), 1)
                word_ed += edit_distance(pred.split(), ref.split()); word_len += max(len(ref.split()), 1)
    model.train()
    return char_ed / char_len, word_ed / word_len

best_cer = float("inf")
patience_left = PATIENCE
history = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    model.span_mask.enabled = epoch > MASK_WARMUP_EPOCHS
    if epoch == MASK_WARMUP_EPOCHS + 1:
        print(f"  [span masking now ENABLED from epoch {epoch}]")
    t0 = time.time()
    total_loss, n_batches = 0.0, 0
    for imgs, flat_labels, label_lengths, ids in train_loader:
        global_step += 1
        if global_step <= LR_WARMUP_STEPS:
            warm_lr = LR * global_step / LR_WARMUP_STEPS
            for g in optimizer.base_optimizer.param_groups:
                g["lr"] = warm_lr

        imgs = imgs.to(DEVICE); flat_labels = flat_labels.to(DEVICE)

        logits = model(imgs)
        input_lengths = torch.full((imgs.shape[0],), logits.shape[0], dtype=torch.long)
        loss = ctc_loss(torch.log_softmax(logits, dim=2), flat_labels, input_lengths, label_lengths)
        loss.backward()
        optimizer.first_step(zero_grad=True)

        logits2 = model(imgs)
        loss2 = ctc_loss(torch.log_softmax(logits2, dim=2), flat_labels, input_lengths, label_lengths)
        loss2.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.second_step(zero_grad=True)

        total_loss += loss.item(); n_batches += 1

    if global_step > LR_WARMUP_STEPS:
        scheduler.step()
    val_cer, val_wer = run_validation()
    final_score = 0.5 * val_cer + 0.5 * val_wer   # corrected metric
    dt = time.time() - t0
    cur_lr = optimizer.base_optimizer.param_groups[0]["lr"]
    print(f"epoch {epoch:02d}  lr {cur_lr:.2e}  train_loss {total_loss/n_batches:.4f}  "
          f"val_CER {val_cer:.4f}  val_WER {val_wer:.4f}  final {final_score:.4f}  ({dt:.0f}s)")
    history.append({"epoch": epoch, "train_loss": total_loss/n_batches,
                     "val_cer": val_cer, "val_wer": val_wer, "final": final_score})

    if val_cer < best_cer:
        best_cer = val_cer
        patience_left = PATIENCE
        torch.save(model.state_dict(), f"{OUT_DIR}/best_htrvt.pt")
        print(f"  -> new best, saved (CER {best_cer:.4f})")
    else:
        patience_left -= 1
        if patience_left <= 0:
            print("early stopping")
            break

pd.DataFrame(history).to_csv(f"{OUT_DIR}/htrvt_history.csv", index=False)
print(f"\\nbest val CER: {best_cer:.4f}  (compare to CRNN's ~0.058-0.065 pre-LM)")
""")

md("## Dump val+test logits (so LM beam-search decoding, already built, applies immediately)")

code("""
model.load_state_dict(torch.load(f"{OUT_DIR}/best_htrvt.pt", map_location=DEVICE))
model.eval()

test_df = pd.read_csv(f"{DATA_DIR}/Test.csv")
test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]

def dump_logits(ids, out_path):
    store = {}
    with torch.no_grad():
        for image_id in ids:
            img = load_and_enhance(f"{IMAGE_DIR}/{image_id}.jpg")
            img = resize_to_height(img, TARGET_HEIGHT, MAX_WIDTH).astype(np.float32) / 255.0
            x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
            logits = model(x)
            store[image_id] = logits[:, 0, :].cpu().numpy().astype(np.float16)
    np.savez_compressed(out_path, **store)
    print(f"wrote {out_path} ({len(store)} samples)")

dump_logits(val_df.ID.tolist(), f"{OUT_DIR}/val_logits.npz")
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

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "htrvt_crnn" / "htrvt_crnn.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
