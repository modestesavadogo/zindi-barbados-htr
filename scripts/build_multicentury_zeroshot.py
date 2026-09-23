"""Zero-shot Kansallisarkisto/multicentury-htr-model (TrOCR fine-tune, Apache 2.0, line-level 192x1024) sur nos 475
lignes val. Deux pretraitements : gris->RGB brut, et CLAHE (comme nos autres modeles). Sortie : val_preds_raw.csv,
val_preds_clahe.csv + scores bruts (0.5*CER+0.5*WER micro, plus bas = mieux ; a comparer a 0.1128 = meilleur candidat).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from frozen_val_ids import FROZEN_VAL_IDS   # noqa: E402

CODE = r'''
import subprocess, sys, os, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.40"], check=False)
import cv2, torch, numpy as np, pandas as pd
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

FROZEN = @@FROZEN@@
BAD = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}
def find_dir_with(fn):
    for r, d, f in os.walk("/kaggle/input"):
        if fn in f: return r
    raise FileNotFoundError(fn)
DATA = find_dir_with("Train.csv")
df = pd.read_csv(f"{DATA}/Train.csv"); df.columns = [c.strip().lstrip("﻿") for c in df.columns]
val = df[df.ID.isin(FROZEN) & ~df.ID.isin(BAD)].reset_index(drop=True)
print("val :", len(val))
DEV = torch.device("cuda")
MID = "Kansallisarkisto/multicentury-htr-model"
proc = TrOCRProcessor.from_pretrained(MID)
model = VisionEncoderDecoderModel.from_pretrained(MID).to(DEV).eval()
print("modele charge ; image_size proc:", getattr(proc.image_processor, "size", None))

def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]

def load(i, clahe):
    g = cv2.imread(f"{DATA}/images/{i}.jpg", cv2.IMREAD_GRAYSCALE)
    if clahe: g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    return Image.fromarray(g).convert("RGB")

for name, clahe in (("raw", False), ("clahe", True)):
    t0, preds = time.time(), []
    ids = list(val.ID)
    for k in range(0, len(ids), 16):
        b = ids[k:k + 16]
        pv = proc(images=[load(i, clahe) for i in b], return_tensors="pt").pixel_values.to(DEV)
        with torch.no_grad():
            out = model.generate(pv, num_beams=4, max_new_tokens=160, interpolate_pos_encoding=True)
        preds += [t.strip() for t in proc.batch_decode(out, skip_special_tokens=True)]
    refs = list(val.Target.astype(str))
    ce = sum(ed(list(p), list(r)) for p, r in zip(preds, refs)); cl = sum(max(len(r), 1) for r in refs)
    we = sum(ed(p.split(), r.split()) for p, r in zip(preds, refs)); wl = sum(max(len(r.split()), 1) for r in refs)
    print(f"[{name}] CER {ce/cl:.4f} WER {we/wl:.4f} score brut {0.5*ce/cl + 0.5*we/wl:.4f}  ({time.time()-t0:.0f}s)")
    for i in range(3):
        print("   ref :", refs[i][:70]); print("   pred:", preds[i][:70])
    pd.DataFrame({"ID": ids, "Target": preds}).to_csv(f"/kaggle/working/val_preds_{name}.csv", index=False)
'''

def main():
    code = CODE.replace("@@FROZEN@@", repr(set(FROZEN_VAL_IDS)))
    compile(code, "nb", "exec")
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": code.strip("\n").splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
    d = ROOT / "notebooks" / "multicentury_zs"
    d.mkdir(parents=True, exist_ok=True)
    (d / "multicentury_zs.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": "modestesavadogomaths/barbados-multicentury-zs", "title": "Barbados Multicentury ZS",
        "code_file": "multicentury_zs.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["modestesavadogomaths/barbados-htr-data"], "competition_sources": [],
        "kernel_sources": []}, indent=2), encoding="utf-8")
    print("ok")

if __name__ == "__main__":
    main()
