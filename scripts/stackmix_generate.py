"""Generate synthetic training lines by stitching together real character crops (StackMix).

Target texts are sampled from real Train.csv labels (kept as-is, not invented), guaranteeing
the ground truth stays within the corpus's real linguistic distribution. Only the pixels are
novel recombinations of real ink from different source lines.
"""
import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

TARGET_HEIGHT = 96


TARGET_BG = 235.0  # reference paper-background brightness to normalize every crop toward


def _normalize_background(crop: np.ndarray) -> np.ndarray:
    """Rescale a crop so its background brightness matches TARGET_BG.

    Different source scans have different paper tone/contrast. Stitching crops as-is produces
    jarring vertical brightness stripes at every seam -- an artificial pattern a CNN can latch
    onto, unlike anything in real continuous handwriting. Estimate background as a high
    percentile of pixel intensity (ink is dark, background is the bright majority) and rescale.
    """
    bg = np.percentile(crop, 90)
    if bg < 1:
        return crop
    scaled = crop.astype(np.float32) * (TARGET_BG / bg)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def stitch_line(text: str, bank: dict, rng: np.random.Generator, feather: int = 3):
    """Returns a stitched (H, W) uint8 image for `text`, or None if any character is unavailable.

    Crops are background-normalized before stitching, and a short alpha-feathered blend is
    applied across each seam to soften the hard vertical cut between adjacent crops.
    """
    crops = []
    for ch in text:
        options = bank.get(ch)
        if not options:
            return None
        crops.append(_normalize_background(options[rng.integers(0, len(options))]))
    if not crops:
        return None

    total_w = sum(c.shape[1] for c in crops)
    out = np.full((TARGET_HEIGHT, total_w), TARGET_BG, dtype=np.float32)
    x = 0
    for c in crops:
        w = c.shape[1]
        cf = c.astype(np.float32)
        f = min(feather, w, x)
        if f > 0:
            alpha = np.linspace(0, 1, f, dtype=np.float32)[None, :]
            out[:, x - f:x] = out[:, x - f:x] * (1 - alpha) + cf[:, :f] * alpha
            out[:, x:x + w] = cf
        else:
            out[:, x:x + w] = cf
        x += w
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="number of synthetic lines to generate")
    ap.add_argument("--out-dir", default="data/stackmix_synth")
    ap.add_argument("--bank", default="data/stackmix_bank.pkl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(ROOT / args.bank, "rb") as f:
        bank = pickle.load(f)

    train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
    out_dir = ROOT / args.out_dir
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    texts = train_df.Target.astype(str).sample(n=min(args.n * 2, len(train_df) * 10),
                                                  replace=(args.n * 2 > len(train_df)),
                                                  random_state=args.seed).tolist()

    rows, n_fail, n_written = [], 0, 0
    for text in texts:
        if n_written >= args.n:
            break
        img = stitch_line(text, bank, rng)
        if img is None:
            n_fail += 1
            continue
        image_id = f"stackmix_{n_written:05d}"
        cv2.imwrite(str(out_dir / "images" / f"{image_id}.jpg"), img)
        rows.append({"ID": image_id, "Target": text})
        n_written += 1

    out_csv = out_dir / "stackmix_train.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"wrote {n_written} synthetic lines to {out_dir}/images/  (skipped {n_fail} due to missing chars)")
    print(f"labels: {out_csv}")


if __name__ == "__main__":
    main()
