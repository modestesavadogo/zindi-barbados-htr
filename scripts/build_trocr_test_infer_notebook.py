"""Inference TrOCR fine-tune (trocr_best, val final 0.1351) : val 475 (controle : doit retrouver ~0.1351 et les memes
predictions que trocr_val_preds.csv) puis test 1374 -> trocr_test_preds.csv. Aucun entrainement. Necessaire pour le
pipeline CONFORME (regle Zindi : licences commerciales)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from frozen_val_ids import FROZEN_VAL_IDS   # noqa: E402

CODE = r'''
import subprocess, sys, os, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49.0", "accelerate"], check=False)
import torch, pandas as pd
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
FROZEN = @@FROZEN@@
def find_dir_with(fn):
    for r, d, f in os.walk("/kaggle/input"):
        if fn in f: return r
    raise FileNotFoundError(fn)
DATA = find_dir_with("Train.csv"); CK = find_dir_with("model.safetensors")
DEV = torch.device("cuda")
proc = TrOCRProcessor.from_pretrained(CK)
model = VisionEncoderDecoderModel.from_pretrained(CK).to(DEV).eval()
model.config.decoder_start_token_id = proc.tokenizer.cls_token_id
model.config.pad_token_id = proc.tokenizer.pad_token_id
g = model.generation_config
g.max_length = 64; g.early_stopping = True; g.no_repeat_ngram_size = 3; g.num_beams = 4
print("checkpoint :", CK)

def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]

def decode(ids):
    out = []
    for k in range(0, len(ids), 16):
        b = ids[k:k + 16]
        imgs = [Image.open(f"{DATA}/images/{i}.jpg").convert("RGB") for i in b]
        pv = proc(images=imgs, return_tensors="pt").pixel_values.to(DEV)
        with torch.no_grad():
            o = model.generate(pv)
        out += [t.strip() for t in proc.batch_decode(o, skip_special_tokens=True)]
        if (k // 16) % 10 == 0: print(f"  {k + len(b)}/{len(ids)}", flush=True)
    return out

df = pd.read_csv(f"{DATA}/Train.csv"); df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
val = df[df.ID.isin(FROZEN) & ~df.ID.isin({"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"})].reset_index(drop=True)
t0 = time.time(); pv_ = decode(list(val.ID)); refs = list(val.Target.astype(str))
ce = sum(ed(list(p), list(r)) for p, r in zip(pv_, refs)); cl = sum(max(len(r), 1) for r in refs)
we = sum(ed(p.split(), r.split()) for p, r in zip(pv_, refs)); wl = sum(max(len(r.split()), 1) for r in refs)
print(f"VAL controle : CER {ce/cl:.4f} WER {we/wl:.4f} final {0.5*ce/cl+0.5*we/wl:.4f} (attendu ~0.1351)  {time.time()-t0:.0f}s")
pd.DataFrame({"ID": val.ID, "Target": pv_}).to_csv("/kaggle/working/trocr_val_check.csv", index=False)
test = pd.read_csv(f"{DATA}/Test.csv"); test.columns = [c.strip().lstrip("\ufeff") for c in test.columns]
tp = decode(list(test.ID))
pd.DataFrame({"ID": test.ID, "Target": tp}).to_csv("/kaggle/working/trocr_test_preds.csv", index=False)
print("test ecrit", len(tp), f"{time.time()-t0:.0f}s")
'''

code = CODE.replace("@@FROZEN@@", repr(set(FROZEN_VAL_IDS)))
compile(code, "nb", "exec")
nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": code.strip("\n").splitlines(keepends=True)}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
d = ROOT / "notebooks" / "trocr_test_infer"
d.mkdir(parents=True, exist_ok=True)
(d / "trocr_test_infer.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": "modestesavadogomaths/barbados-trocr-test-infer", "title": "Barbados TrOCR Test Infer",
    "code_file": "trocr_test_infer.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
    "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": ["modestesavadogomaths/barbados-htr-data", "modestesavadogomaths/barbados-trocr-best"],
    "competition_sources": [], "kernel_sources": []}, indent=2), encoding="utf-8")
print("ok")
