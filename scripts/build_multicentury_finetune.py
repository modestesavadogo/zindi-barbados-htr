"""Fine-tuning de Kansallisarkisto/multicentury-htr-model (TrOCR, Apache 2.0, ligne 192x1024) sur nos 3621 lignes d'entrainement,
val 475 tenu a l'ecart. Image brute (pas de CLAHE : meilleur en zero-shot), interpolation des positions (config 384 -> 192x1024),
fp32 + gradient checkpointing, un cosinus, meilleure epoch par quick-val (150 lignes, glouton), patience 3, grille de decodage (length_penalty / no_repeat_ngram_size) sur val[150:350], inference val + test.
Sorties : mc2_val_preds.csv, mc2_test_preds.csv. RUN 2 (seed 11, 10 epochs) : succes = score brut val <= 0.110 (run 1 seed 7, 8 epochs : 0.1133)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from frozen_val_ids import FROZEN_VAL_IDS   # noqa: E402

CODE = r'''
import subprocess, sys, os, time, math, random, copy
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.40"], check=False)
import cv2, torch, numpy as np, pandas as pd
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
SEED = 11; EPOCHS = 10; PATIENCE = 3; MAX_TRAIN_H = 8.3; BS = 4; ACC = 2; LR = 3e-5; MAXLEN = 96   # run 2 : autre graine, 10 epochs (0.80 h/epoch mesure)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
FROZEN = @@FROZEN@@
BAD = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}
def find_dir_with(fn):
    for r, d, f in os.walk("/kaggle/input"):
        if fn in f: return r
    raise FileNotFoundError(fn)
DATA = find_dir_with("Train.csv")
df = pd.read_csv(f"{DATA}/Train.csv"); df.columns = [c.strip().lstrip("﻿") for c in df.columns]
df = df[~df.ID.isin(BAD)]
val = df[df.ID.isin(FROZEN)].reset_index(drop=True); train = df[~df.ID.isin(FROZEN)].reset_index(drop=True)
assert len(val) == 475, len(val)
print("train", len(train), "val", len(val))
DEV = torch.device("cuda")
MID = "Kansallisarkisto/multicentury-htr-model"
proc = TrOCRProcessor.from_pretrained(MID)
model = VisionEncoderDecoderModel.from_pretrained(MID).to(DEV)
tok = proc.tokenizer
if model.config.decoder_start_token_id is None:
    model.config.decoder_start_token_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
model.config.pad_token_id = tok.pad_token_id
model.config.eos_token_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M | start", model.config.decoder_start_token_id,
      "pad", model.config.pad_token_id, "eos", model.config.eos_token_id, "vocab", len(tok))
try:
    model.gradient_checkpointing_enable(); print("gradient checkpointing ON")
except Exception as e:
    print("checkpointing indisponible:", e)

def load(i):
    g = cv2.imread(f"{DATA}/images/{i}.jpg", cv2.IMREAD_GRAYSCALE)
    return Image.fromarray(g).convert("RGB")
class DS(torch.utils.data.Dataset):
    def __init__(self, d): self.d = d
    def __len__(self): return len(self.d)
    def __getitem__(self, k):
        r = self.d.iloc[k]
        pv = proc(images=load(r.ID), return_tensors="pt").pixel_values[0]
        lab = tok(str(r.Target), padding="max_length", truncation=True, max_length=MAXLEN).input_ids
        lab = [x if x != tok.pad_token_id else -100 for x in lab]
        return pv, torch.tensor(lab)
dl = torch.utils.data.DataLoader(DS(train), batch_size=BS, shuffle=True, num_workers=2, drop_last=True)
steps_per_epoch = len(dl) // ACC; total = steps_per_epoch * EPOCHS; WARM = 60
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / WARM if s < WARM else 0.5 * (1 + math.cos(math.pi * (s - WARM) / max(total - WARM, 1))))

def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]
@torch.no_grad()
def decode(ids, beams, lp=2.0, nr=3):
    # lp / nr : length_penalty et no_repeat_ngram_size, EXPLICITES (generation_config du modele : 2.0 et 3 ; 71/4098 de nos cibles
    # repetent un triplet de jetons, que nr=3 interdit) -> tranches sur val ci-dessous
    model.eval(); out = []
    for k in range(0, len(ids), 16):
        b = ids[k:k + 16]
        pv = proc(images=[load(i) for i in b], return_tensors="pt").pixel_values.to(DEV)
        o = model.generate(pv, num_beams=beams, max_new_tokens=100, length_penalty=lp, no_repeat_ngram_size=nr, early_stopping=True,
                           interpolate_pos_encoding=True)
        out += [t.strip() for t in proc.batch_decode(o, skip_special_tokens=True)]
    return out
def cer_of(preds, refs):
    return sum(ed(list(p), list(r)) for p, r in zip(preds, refs)) / sum(max(len(r), 1) for r in refs)

# smoke : 2 lots, perte finie, memoire
model.train()
for n, (pv, lab) in enumerate(dl):
    if n == 2: break
    loss = model(pixel_values=pv.to(DEV), labels=lab.to(DEV), interpolate_pos_encoding=True).loss
    assert torch.isfinite(loss), "perte non finie"
    loss.backward(); print("smoke loss", float(loss), "| mem max Go", torch.cuda.max_memory_allocated() / 1e9)
opt.zero_grad(set_to_none=True)

qv_ids = list(val.ID[:150]); qv_ref = list(val.Target.astype(str)[:150])
best, best_ep, bad, t_start = 9.0, 0, 0, time.time(); best_state = None
for ep in range(1, EPOCHS + 1):
    model.train(); t0 = time.time(); tot = 0.0; n = 0
    opt.zero_grad(set_to_none=True)   # 905 lots impairs avec ACC=2 : ne pas reporter le gradient du dernier lot sur l'epoch suivante
    for k, (pv, lab) in enumerate(dl):
        loss = model(pixel_values=pv.to(DEV), labels=lab.to(DEV), interpolate_pos_encoding=True).loss
        (loss / ACC).backward(); tot += float(loss); n += 1
        if (k + 1) % ACC == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (k + 1) % 200 == 0: print(f"  ep {ep} [{k+1}/{len(dl)}] loss {tot/n:.4f} lr {sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)", flush=True)
    q = cer_of(decode(qv_ids, 1), qv_ref)
    print(f"epoch {ep} loss {tot/n:.4f} | quick-val CER {q:.4f} (meilleur {best:.4f}) | {(time.time()-t_start)/3600:.2f} h", flush=True)
    if q < best:
        best, best_ep, bad = q, ep, 0; best_state = {k2: v.detach().cpu().clone() for k2, v in model.state_dict().items()}
        torch.save({k2: v.half() for k2, v in best_state.items()}, "/kaggle/working/mc2_best_fp16.pt")   # poids fournis (regle Zindi : reproductibilite)
    else:
        bad += 1
    if bad >= PATIENCE or (time.time() - t_start) / 3600 > MAX_TRAIN_H: print("arret (patience ou duree)"); break
print("meilleure epoch", best_ep, best)
model.load_state_dict(best_state); model.to(DEV)
LP, NR = 2.0, 3
if (time.time() - t_start) / 3600 < 8.8:      # garde-fou de duree : la grille est sautee si l'entrainement a deja trop dure
    gid = list(val.ID[150:350]); gref = list(val.Target.astype(str)[150:350]); res = {}
    for lp_, nr_ in [(2.0, 3), (1.0, 3), (2.0, 0), (1.0, 0)]:
        res[(lp_, nr_)] = cer_of(decode(gid, 4, lp_, nr_), gref); print(f"grille decodage lp={lp_} nr={nr_} : CER {res[(lp_, nr_)]:.4f}", flush=True)
    LP, NR = min(res, key=lambda k3: (res[k3], k3 != (2.0, 3)))    # ecart au defaut seulement si strictement meilleur
    print("decodage retenu : length_penalty", LP, "no_repeat_ngram_size", NR)
refs = list(val.Target.astype(str)); vp = decode(list(val.ID), 4, LP, NR)
c = cer_of(vp, refs); w = sum(ed(p.split(), r.split()) for p, r in zip(vp, refs)) / sum(max(len(r.split()), 1) for r in refs)
print(f"VAL (475, non contamine) : CER {c:.4f} WER {w:.4f} final {0.5*c+0.5*w:.4f}", flush=True)
pd.DataFrame({"ID": val.ID, "Target": vp}).to_csv("/kaggle/working/mc2_val_preds.csv", index=False)
test = pd.read_csv(f"{DATA}/Test.csv"); test.columns = [c2.strip().lstrip("﻿") for c2 in test.columns]
tp = decode(list(test.ID), 4, LP, NR)
pd.DataFrame({"ID": test.ID, "Target": tp}).to_csv("/kaggle/working/mc2_test_preds.csv", index=False)
print("test ecrit", len(tp))
'''


def main():
    code = CODE.replace("@@FROZEN@@", repr(set(FROZEN_VAL_IDS)))
    compile(code, "nb", "exec")
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": code.strip("\n").splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
    d = ROOT / "notebooks" / "multicentury_ft2"
    d.mkdir(parents=True, exist_ok=True)
    (d / "multicentury_ft2.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": "daniokodan/barbados-multicentury-ft2", "title": "Barbados Multicentury FT2",
        "code_file": "multicentury_ft2.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["modestesavadogomaths/barbados-htr-data"], "competition_sources": [], "kernel_sources": []}, indent=2), encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()
