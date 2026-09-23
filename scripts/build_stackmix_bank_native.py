"""Construit une banque de crops par caractere a RESOLUTION NATIVE (pas 96px), pour StackMix
adapte a Qwen (qui traite les images a resolution native, contrairement au CRNN qui les
redimensionne toutes a 96px de hauteur avant tout traitement).

Reprend l'alignement force CTC deja utilise pour la banque 96px (build_stackmix_bank.py) --
memes logits CRNN (l'alignement caractere/temps ne depend pas de la resolution de sortie, juste
de la correspondance frame<->position), mais les LIMITES DE CROP sont ensuite remises a l'echelle
vers l'image ORIGINALE (avant tout redimensionnement) plutot que d'etre appliquees a l'image
96px. Le remappage est une simple mise a l'echelle lineaire (scale = largeur_originale /
largeur_redimensionnee) -- valide meme si le redimensionnement a plafonne la largeur a
MAX_WIDTH=3072 (le plafonnement est un resize supplementaire, la correspondance de position
reste lineaire).

Deux images sources ne sont PAS a la meme echelle physique : le jeu de donnees est BIMODAL en
hauteur (~75% a 34-120px, ~25% a 300-530px -- deux lots de scan differents, cf. STRATEGY.md).
Coller des crops des DEUX lots dans une meme ligne synthetique produirait des hauteurs de glyphe
incoherentes au sein d'une seule ligne. Donc DEUX banques separees (petit lot / grand lot,
seuil=200px), jamais melangees a la generation -- zero redimensionnement de crop, donc zero
perte de nettete introduite par cette etape (contrairement au remix generation en cours a 96px).
"""
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from preprocess import load_and_enhance, resize_to_height           # noqa: E402
from forced_align import ctc_forced_align, spans_to_pixel_boundaries  # noqa: E402

RESIZE_HEIGHT = 96      # doit matcher exactement la resolution utilisee pour produire train_logits
MAX_WIDTH = 3072        # idem -- doit matcher build_stackmix_bank.py / le dump de logits original
HEIGHT_SPLIT = 200      # seuil separant le lot "petit scan" du lot "grand scan" (cf. EDA, ~34-120 vs ~300-530)
MAX_PER_CHAR = 150      # plus bas que la banque 96px (150 vs 400) : crops natifs beaucoup plus lourds en memoire

_vocab_path = ROOT / "notebooks/train_logit_dump/kaggle_output/vocab.json"
if not _vocab_path.exists():
    _vocab_path = ROOT / "notebooks/kaggle_output_v9/vocab.json"
vocab = json.load(open(_vocab_path, encoding="utf-8"))
c2i = {c: i for i, c in enumerate(vocab)}

logits_store = np.load(ROOT / "notebooks/train_logit_dump/kaggle_output/train_logits.npz")
train_df = pd.read_csv(ROOT / "data/raw/Train.csv")

banks = {"small": defaultdict(list), "large": defaultdict(list)}
rng = np.random.default_rng(0)
n_ok = n_fail = n_skip_boundary = 0
cluster_counts = {"small": 0, "large": 0}
t0 = time.time()

for i, row in enumerate(train_df.itertuples()):
    if row.ID not in logits_store.files:
        continue
    logits = logits_store[row.ID].astype(np.float32)
    logp = logits - logits.max(axis=1, keepdims=True)
    logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))

    label = str(row.Target)
    label_ids = [c2i[c] for c in label]
    spans = ctc_forced_align(logp, label_ids)
    if spans is None:
        n_fail += 1
        continue

    native_img = load_and_enhance(str(ROOT / f"data/kaggle_dataset/images/{row.ID}.jpg"))
    native_h, native_w = native_img.shape[:2]

    # largeur qu'aurait eue l'image APRES le meme redimensionnement que celui utilise pour
    # produire train_logits -- necessaire pour interpreter les spans dans le bon repere avant
    # de les remettre a l'echelle native. On ne garde que la largeur (pas les pixels).
    resized_probe = resize_to_height(native_img, RESIZE_HEIGHT, MAX_WIDTH)
    w_resized = resized_probe.shape[1]

    T = logp.shape[0]
    bounds_resized = spans_to_pixel_boundaries(spans, T, w_resized)

    scale = native_w / w_resized
    cluster = "small" if native_h < HEIGHT_SPLIT else "large"
    cluster_counts[cluster] += 1

    for ch, (x0, x1) in zip(label, bounds_resized):
        x0_native = int(round(x0 * scale))
        x1_native = int(round(x1 * scale))
        x0_native = max(0, min(x0_native, native_w))
        x1_native = max(0, min(x1_native, native_w))
        if x1_native <= x0_native:
            n_skip_boundary += 1
            continue
        crop = native_img[:, x0_native:x1_native]
        lst = banks[cluster][ch]
        if len(lst) < MAX_PER_CHAR:
            lst.append(crop)
        elif rng.random() < MAX_PER_CHAR / (len(lst) + 1):
            lst[rng.integers(0, len(lst))] = crop
    n_ok += 1

    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(train_df)}  ok={n_ok} fail={n_fail}  ({time.time()-t0:.0f}s)")

print(f"\nDone: {n_ok} lines aligned, {n_fail} failed, {n_skip_boundary} zero-width boundaries skipped, "
      f"in {time.time()-t0:.0f}s")
print(f"Lignes par cluster : small(h<{HEIGHT_SPLIT})={cluster_counts['small']}  "
      f"large(h>={HEIGHT_SPLIT})={cluster_counts['large']}")

for cluster, bank in banks.items():
    n_crops = sum(len(v) for v in bank.values())
    n_bytes = sum(c.nbytes for v in bank.values() for c in v)
    print(f"\n[{cluster}] couvre {len(bank)} / {len(vocab)-1} caracteres du vocabulaire, "
          f"{n_crops} crops, {n_bytes/1e6:.1f} MB")
    counts = sorted(((c, len(v)) for c, v in bank.items()), key=lambda x: x[1])
    print(f"  caracteres les plus rares : {counts[:10]}")

    out_path = ROOT / f"data/stackmix_bank_native_{cluster}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(dict(bank), f)
    print(f"  ecrit {out_path}  ({out_path.stat().st_size/1e6:.1f} MB)")
