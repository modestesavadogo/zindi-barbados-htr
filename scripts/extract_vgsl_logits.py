"""Frame log-probabilities of a legacy kraken VGSL recognition model (e.g. McCATMuS, CC-BY 4.0) restricted to OUR 82-class layout
(col 0 = blank, col j = label of vocab[j]); characters the model cannot emit as a single label get a very low log-prob (-30).
Preprocessing found by testing: grayscale, height from the model spec, NO horizontal padding (pad 16 breaks kraken-4 models), no inversion.
Run with the kraken venv: C:/kv/Scripts/python.exe scripts/extract_vgsl_logits.py <model.mlmodel> <out_dir> [val|test|both]"""
import csv, io, json, shutil, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from kraken.models import load_models
from kraken.lib.dataset.utils import ImageInputTransforms

model_path, out_dir = sys.argv[1], Path(sys.argv[2]); which = sys.argv[3] if len(sys.argv) > 3 else "both"
out_dir.mkdir(parents=True, exist_ok=True); torch.set_num_threads(4)
mm = load_models(model_path)[0]; mm.eval()
H = int(mm.input[2]); mode = mm.one_channel_mode or "L"
vocab = json.load(open("notebooks/kaggle_output_v13/vocab.json", encoding="utf-8")); assert vocab[0] == "<blank>" and len(vocab) == 82
cols, missing = [0], []
for ch in vocab[1:]:
    lab = np.atleast_1d(mm.codec.encode(ch)).tolist() if True else []
    if len(lab) == 1: cols.append(int(lab[0]))
    else: cols.append(-1); missing.append(ch)
print(f"alphabet coverage: {81 - len(missing)}/81 characters map to a single label; missing: {missing}", flush=True)
shutil.copy("notebooks/kaggle_output_v13/vocab.json", out_dir / "vocab.json")
tf = ImageInputTransforms(1, H, 0, 1 if mode == "L" else 3, 0, valid_norm=False, force_binarization=False)
zf = zipfile.ZipFile("data/raw/images.zip")
idx = np.array([c if c >= 0 else 0 for c in cols]); bad = np.array([c < 0 for c in cols])


def run(ids, name):
    store = {}; t0 = time.time()
    for k, i in enumerate(ids):
        im = Image.open(io.BytesIO(zf.read(f"images/{i}.jpg"))).convert(mode); x = tf(im).unsqueeze(0)
        with torch.inference_mode():
            out, _ = mm.nn(x, torch.tensor([x.shape[3]]))
        lp = torch.log_softmax(out[0, :, 0, :].float(), 0)              # (classes, frames)
        z = lp[idx, :].T.numpy(); z[:, bad] = -30.0
        store[i] = z.astype(np.float16)
        if (k + 1) % 100 == 0: print(f"{name}: {k + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(out_dir / f"{name}_logits.npz", **store); print(f"wrote {out_dir / (name + '_logits.npz')} ({len(store)} lines)", flush=True)


if which in ("val", "both"):
    ids = [r[0] for r in csv.reader(open("data/clean_eval_ids.csv", encoding="utf-8"))]; run([i for i in ids if i != "ID"], "val")
if which in ("test", "both"):
    run([r["ID"] for r in csv.DictReader(open("data/raw/Test.csv", encoding="utf-8-sig"))], "test")
print("DONE", flush=True)
