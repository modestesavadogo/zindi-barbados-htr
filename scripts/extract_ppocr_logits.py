"""Frame log-probabilities of a PP-OCRv6 model (kraken 7.1) restricted to OUR 82-class layout (col 0 = blank, col j = label of vocab[j]),
so they plug into the existing rerankers exactly like the CRNN val_logits.npz / test_logits.npz (rerank_lib10.lsm re-normalises).
Run with the kraken venv:  C:/kv/Scripts/python.exe scripts/extract_ppocr_logits.py <model.safetensors> <out_dir> [val|test|both]
Val lines = the 292 clean lines (data/clean_eval_ids.csv); test = all lines of Test.csv."""
import csv, io, json, shutil, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from kraken.models import load_models
from kraken.lib.dataset.utils import ImageInputTransforms

model_path, out_dir = sys.argv[1], Path(sys.argv[2]); which = sys.argv[3] if len(sys.argv) > 3 else "both"
H = int(sys.argv[4]) if len(sys.argv) > 4 else 96      # input line height (multi-view voices: 112, 80, ...)
out_dir.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(8)
mm = load_models(model_path)[0]; mm.eval()
vocab = json.load(open("notebooks/kaggle_output_v13/vocab.json", encoding="utf-8"))
assert vocab[0] == "<blank>" and len(vocab) == 82
cols = [0] + [int(mm.codec.encode(ch)[0]) if hasattr(mm.codec.encode(ch), "__getitem__") else int(mm.codec.encode(ch)) for ch in vocab[1:]]
assert len(set(cols)) == 82, "label collision"
shutil.copy("notebooks/kaggle_output_v13/vocab.json", out_dir / "vocab.json")
tf = ImageInputTransforms(1, H, 0, 3, 0, valid_norm=False, force_binarization=False)
zf = zipfile.ZipFile("data/raw/images.zip")


def run(ids, name):
    store = {}; t0 = time.time()
    for k, i in enumerate(ids):
        im = Image.open(io.BytesIO(zf.read(f"images/{i}.jpg"))).convert("RGB")
        x = tf(im).unsqueeze(0)
        with torch.inference_mode():
            logits, _ = mm.nn(x, torch.tensor([x.shape[3]]))
        lp = torch.log_softmax(logits[0, :, 0, :], 0)            # (classes, frames), full model space
        store[i] = lp[cols, :].T.numpy().astype(np.float16)       # (frames, 82)
        if (k + 1) % 100 == 0:
            print(f"{name}: {k + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(out_dir / f"{name}_logits.npz", **store)
    print(f"wrote {out_dir / (name + '_logits.npz')} ({len(store)} lines)", flush=True)


if which in ("val", "both"):
    ids = [r[0] for r in csv.reader(open("data/clean_eval_ids.csv", encoding="utf-8"))]; ids = [i for i in ids if i != "ID"]
    run(ids, "val")
if which in ("test", "both"):
    rows = list(csv.DictReader(open("data/raw/Test.csv", encoding="utf-8-sig")))
    run([r["ID"] for r in rows], "test")
print("DONE", flush=True)
