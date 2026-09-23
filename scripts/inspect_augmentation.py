"""Render original vs current vs proposed augmentation so the effect can actually be seen,
not assumed. Writes a side-by-side PNG per sample.
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from preprocess import load_and_enhance, resize_to_height  # noqa: E402


def augment_current(img):
    """Exactly what the training notebook runs today."""
    h, w = img.shape[:2]
    angle = random.uniform(-2.5, 2.5)
    shear = random.uniform(-0.08, 0.08)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[0, 1] += shear
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    if random.random() < 0.5:
        img = np.clip(img.astype(np.float32) * random.uniform(0.8, 1.2)
                      + random.uniform(-15, 15), 0, 255).astype(np.uint8)
    if random.random() < 0.2:
        img = cv2.GaussianBlur(img, (random.choice([3, 5]),) * 2, 0)
    return img


def elastic(img, alpha, sigma, rng):
    """Local elastic warp -- the standard strong augmentation for handwriting."""
    h, w = img.shape[:2]
    dx = cv2.GaussianBlur((rng.random((h, w)) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur((rng.random((h, w)) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (xx + dx).astype(np.float32)
    map_y = (yy + dy).astype(np.float32)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def augment_fixed(img, rng=None):
    """Augmentations appropriate for very wide single-line crops.

    No rotation: at ~18:1 aspect ratio, rotating about the centre displaces the line ENDS by
    (W/2)*sin(theta), which clips text straight out of the frame. Slant is instead applied as
    shear, which preserves horizontal extent, and the canvas is padded before any warp so
    nothing can be pushed outside it.
    """
    rng = rng or np.random.default_rng()
    h, w = img.shape[:2]

    # Pad HORIZONTALLY only. Shear displaces x by shear*(y - h/2), i.e. at most shear*h/2
    # pixels sideways, so that is all the room needed. Deliberately no vertical padding:
    # padding vertically then resizing to a fixed 64px height would shrink the text and
    # cost effective resolution relative to the un-augmented val/test images.
    pad_h = int(abs(0.30) * h / 2) + 4
    img = cv2.copyMakeBorder(img, 0, 0, pad_h, pad_h, cv2.BORDER_CONSTANT, value=255)
    h, w = img.shape[:2]

    # slant (shear) -- mimics writer slant; vertical extent untouched
    shear = rng.uniform(-0.30, 0.30)
    M = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    # small vertical jitter + slight vertical scale (crop-position variation).
    # Kept small on purpose: these are the only transforms here that can push ink
    # out of frame, and ink loss is measured in the accompanying check.
    dy = rng.uniform(-0.03, 0.03) * h
    sy = rng.uniform(0.96, 1.04)
    M2 = np.float32([[1, 0, 0], [0, sy, dy + (1 - sy) * h / 2]])
    img = cv2.warpAffine(img, M2, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    # local elastic warp
    if rng.random() < 0.5:
        img = elastic(img, alpha=rng.uniform(1.0, 3.0), sigma=rng.uniform(4.0, 7.0), rng=rng)

    # stroke thickness: different pens / ink flow / pressure
    r = rng.random()
    if r < 0.25:
        img = cv2.erode(img, np.ones((2, 2), np.uint8))    # thicker strokes (dark on light)
    elif r < 0.5:
        img = cv2.dilate(img, np.ones((2, 2), np.uint8))   # thinner strokes

    # photometric: contrast/brightness/gamma
    img = np.clip(img.astype(np.float32) * rng.uniform(0.85, 1.15)
                  + rng.uniform(-12, 12), 0, 255)
    img = (np.power(img / 255.0, rng.uniform(0.8, 1.25)) * 255).astype(np.uint8)

    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if rng.random() < 0.25:
        noise = rng.normal(0, rng.uniform(2, 6), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


if __name__ == "__main__":
    random.seed(3)
    rng = np.random.default_rng(3)
    df = pd.read_csv(ROOT / "data/raw/Train.csv")
    ids = df.ID.sample(3, random_state=7).tolist()
    out_dir = ROOT / "notebooks/aug_inspect"
    out_dir.mkdir(parents=True, exist_ok=True)

    for n, image_id in enumerate(ids):
        raw = load_and_enhance(str(ROOT / f"data/kaggle_dataset/images/{image_id}.jpg"))
        base = resize_to_height(raw, 64, 2048)
        cur = resize_to_height(augment_current(raw), 64, 2048)
        fix = resize_to_height(augment_fixed(raw, rng), 64, 2048)
        width = max(base.shape[1], cur.shape[1], fix.shape[1])

        def pad(a):
            return cv2.copyMakeBorder(a, 0, 0, 0, width - a.shape[1],
                                       cv2.BORDER_CONSTANT, value=255)

        sep = np.full((6, width), 128, np.uint8)
        stack = np.vstack([pad(base), sep, pad(cur), sep, pad(fix)])
        path = out_dir / f"aug_{n}_{image_id}.png"
        cv2.imwrite(str(path), stack)
        print(f"wrote {path}   (rows: original / current-aug / fixed-aug)")
