"""Genere des lignes synthetiques StackMix a RESOLUTION NATIVE, a partir des banques
data/stackmix_bank_native_{small,large}.pkl (build_stackmix_bank_native.py).

Difference cle avec stackmix_generate.py (96px) : les crops natifs n'ont PAS tous la meme
hauteur, meme au sein d'un cluster (le cluster "small" couvre 34-199px de hauteur d'image
source). Impossible de coller cote a cote des crops de hauteurs differentes sans les harmoniser
-- mais contrairement au pipeline 96px (qui ecrase TOUT vers une hauteur fixe unique, jusqu'a
5.5x de reduction pour le lot "large"), on choisit ici une hauteur d'ANCRAGE PAR LIGNE (la
mediane des hauteurs des crops selectionnes pour cette ligne precise), qui reste dans la plage
native du cluster -- redimensionnement minimal, jamais un ecrasement global vers 96px.

Les deux clusters (small/large) ne sont JAMAIS melanges dans une meme ligne synthetique -- deux
lots de scan physiquement differents, cf. build_stackmix_bank_native.py.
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

from preprocess import resize_to_height  # noqa: E402

TARGET_BG = 235.0


def _normalize_background(crop: np.ndarray, target_std: float = 28.0) -> np.ndarray:
    """Egalise a la fois la LUMINOSITE (fond de page) et le CONTRASTE (ecart-type) de chaque
    crop vers une reference commune. A resolution native, deux scans differents n'ont pas
    seulement un fond plus ou moins clair -- ils ont aussi un grain/contraste different (papier
    plus ou moins jauni, encre plus ou moins dense), ce qui cree des coutures visibles en
    patchwork si on ne corrige QUE la luminosite (constate par inspection visuelle -- corrige
    ici avant tout entrainement, meme discipline que l'incident x-height)."""
    bg = np.percentile(crop, 90)
    if bg < 1:
        return crop
    c = crop.astype(np.float32)
    ink_mask = c < bg - 10  # pixels significativement plus sombres que le fond = encre probable
    std = c[ink_mask].std() if ink_mask.sum() > 10 else c.std()
    std = max(std, 1.0)
    c = (c - bg) * (target_std / std) + TARGET_BG
    return np.clip(c, 0, 255).astype(np.uint8)


def stitch_line_native(text: str, bank: dict, rng: np.random.Generator, feather_frac: float = 0.12):
    """Comme stitch_line (stackmix_generate.py), avec deux differences pour la resolution
    native : (1) hauteur d'ancrage PAR LIGNE (mediane des hauteurs natives des crops tires)
    plutot qu'une constante globale -- garde le redimensionnement dans la plage native reelle du
    cluster, jamais un ecrasement a 96px ; (2) fondu proportionnel a la largeur de chaque crop
    (feather_frac) plutot qu'une constante en pixels -- a resolution native les crops sont bien
    plus larges qu'a 96px, un fondu fixe de quelques pixels y est proportionnellement invisible
    et laisse des coutures nettes (constate par inspection visuelle)."""
    raw_crops = []
    for ch in text:
        options = bank.get(ch)
        if not options:
            return None
        raw_crops.append(options[rng.integers(0, len(options))])
    if not raw_crops:
        return None

    anchor_h = int(np.median([c.shape[0] for c in raw_crops]))
    anchor_h = max(anchor_h, 8)

    crops = []
    for c in raw_crops:
        if c.shape[0] != anchor_h:
            c = resize_to_height(c, anchor_h, max_width=max(c.shape[1] * 2, 64))
        crops.append(_normalize_background(c))

    total_w = sum(c.shape[1] for c in crops)
    out = np.full((anchor_h, total_w), TARGET_BG, dtype=np.float32)
    x = 0
    for c in crops:
        w = c.shape[1]
        cf = c.astype(np.float32)
        f = min(max(int(w * feather_frac), 2), w, x)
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
    ap.add_argument("--out-dir", default="data/stackmix_synth_native")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    banks = {}
    for cluster in ["small", "large"]:
        with open(ROOT / f"data/stackmix_bank_native_{cluster}.pkl", "rb") as f:
            banks[cluster] = pickle.load(f)

    train_df = pd.read_csv(ROOT / "data/raw/Train.csv")
    out_dir = ROOT / args.out_dir
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    # proportion reelle observee lors de la construction de la banque : 3067 small / 1031 large
    cluster_choices = rng.choice(["small", "large"], size=args.n * 3, p=[0.748, 0.252])
    texts = train_df.Target.astype(str).sample(n=min(args.n * 3, len(train_df) * 10),
                                                  replace=(args.n * 3 > len(train_df)),
                                                  random_state=args.seed).tolist()

    rows, n_fail, n_written = [], 0, 0
    for text, cluster in zip(texts, cluster_choices):
        if n_written >= args.n:
            break
        img = stitch_line_native(text, banks[cluster], rng)
        if img is None:
            n_fail += 1
            continue
        image_id = f"stackmixnative_{n_written:05d}"
        cv2.imwrite(str(out_dir / "images" / f"{image_id}.jpg"), img)
        rows.append({"ID": image_id, "Target": text, "cluster": cluster,
                      "height": img.shape[0], "width": img.shape[1]})
        n_written += 1

    out_csv = out_dir / "stackmix_train.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"wrote {n_written} synthetic lines to {out_dir}/images/  (skipped {n_fail} due to missing chars)")
    print(f"labels: {out_csv}")
    df = pd.DataFrame(rows)
    if len(df):
        print(f"repartition clusters : {df.cluster.value_counts().to_dict()}")
        print(f"hauteurs : min={df.height.min()} median={df.height.median():.0f} max={df.height.max()}")


if __name__ == "__main__":
    main()
