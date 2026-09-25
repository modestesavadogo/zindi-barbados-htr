"""Label-error scan: read every TRAIN line with the zero-shot PP-OCRv6 medium (independent of our labels) and score its greedy reading against the label.
Run with the kraken venv: C:/kv/Scripts/python.exe scripts/scan_train_labels_zeroshot.py <medium.safetensors> [out.csv]   (saves every 200 lines)"""
import csv, io, sys, time, zipfile
import numpy as np, torch
from PIL import Image
from kraken.models import load_models
from kraken.lib.dataset.utils import ImageInputTransforms
from kraken.lib.ctc_decoder import greedy_decoder
torch.set_num_threads(4)
out = sys.argv[2] if len(sys.argv) > 2 else "data/label_scan_zeroshot.csv"
mm = load_models(sys.argv[1])[0]; mm.eval(); tf = ImageInputTransforms(1, 96, 0, 3, 0, valid_norm=False, force_binarization=False)
def lev(a, b):
    dp = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(b) + 1):
            cur = dp[j]; dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j - 1], dp[j]); prev = cur
    return dp[-1]
def save():
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["ID", "label", "zs_pred", "cer", "cer_nocase", "w", "h"]); w.writerows(res)
rows = list(csv.DictReader(open("data/raw/Train.csv", encoding="utf-8-sig"))); zf = zipfile.ZipFile("data/raw/images.zip"); res = []; t0 = time.time()
for k, r in enumerate(rows):
    im = Image.open(io.BytesIO(zf.read(f"images/{r['ID']}.jpg"))).convert("RGB"); x = tf(im).unsqueeze(0)
    with torch.inference_mode(): lg, _ = mm.nn(x, torch.tensor([x.shape[3]]))
    pred = "".join(c for c, *_ in mm.codec.decode(greedy_decoder(torch.softmax(lg[0, :, 0, :], 0).numpy())[0])); lab = r["Target"]
    res.append((r["ID"], lab, pred, lev(pred, lab) / max(len(lab), 1), lev(pred.lower(), lab.lower()) / max(len(lab), 1), im.size[0], im.size[1]))
    if (k + 1) % 200 == 0:
        save(); print(f"{k+1}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
save(); print("DONE", flush=True)
