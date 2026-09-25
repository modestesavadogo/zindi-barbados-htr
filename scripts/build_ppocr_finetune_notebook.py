"""Kaggle notebook: fine-tune the pretrained PP-OCRv6 recognizer (kraken 7.1, Apache-2.0 weights from Zenodo) on the 3621 real
train lines, validate on the FROZEN 475-line val, then dump greedy predictions and frame log-probabilities (our 82-class layout,
col 0 = blank) for val and test, in the same format as the CRNN val_logits.npz / test_logits.npz.

Verified before writing (see CHECKLIST_AVANT_LANCEMENT.md): frozen val split (build_notebook.py convention), BAD_IDS excluded, weights
sha256, precision probe (16-mixed on T4 with automatic 32-true fallback), TORCHDYNAMO_DISABLE=1 (no C++ compiler assumption),
hard time limit with best-checkpoint conversion, GPU presence assertion. Smoke mode (BARBADOS_SMOKE=1) = local CPU dry run only.
Output: notebooks/ppocr_ft/ppocr_ft.ipynb + kernel-metadata.json (id set at push time).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from frozen_val_ids import FROZEN_VAL_IDS  # noqa: E402

VARIANT = "medium"
WEIGHTS_URL = "https://zenodo.org/records/21788410/files/medium.safetensors?download=1"
WEIGHTS_SIZE = 63779644
WEIGHTS_SHA256 = "15313b51ace64cbfa81f8f6ef25ad64f04e5a6fb7f7823e67b107527bc081ac9"
EPOCHS, LR, BATCH, WARMUP, MAX_TRAIN_H = 15, 2e-4, 16, 100, 2.5

CELLS = []


def code(src):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


def md(src):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


md("""
# PP-OCRv6 (kraken) fine-tuning on the Barbados train lines
Pretrained `medium` recognizer (Apache-2.0, Zenodo 21788410) -> fine-tune on 3621 real lines, validate on the frozen 475 lines.
Attach the dataset `barbados-htr-data`. Internet must be ON (pip install kraken, download weights).
""")

code(f"""
import os, sys, subprocess, json, time, shutil, hashlib, re, csv, io, math, random, urllib.request
from pathlib import Path
SMOKE = bool(os.environ.get("BARBADOS_SMOKE"))          # local CPU dry run only; never set on Kaggle
VARIANT, EPOCHS, LR, BATCH, WARMUP, MAX_TRAIN_H = "{VARIANT}", {EPOCHS}, {LR}, {BATCH}, {WARMUP}, {MAX_TRAIN_H}
if SMOKE:
    VARIANT, EPOCHS, BATCH = "small", 1, 4
PRECISION = "32-true" if SMOKE else "16-mixed"            # T4: fp16, never bf16 (no hardware support)
OUT = Path("/kaggle/working"); OUT.mkdir(parents=True, exist_ok=True)
os.environ["TORCHDYNAMO_DISABLE"] = "1"                   # no torch.compile: does not depend on a C++ compiler being present
print("SMOKE" if SMOKE else "KAGGLE RUN", "| variant", VARIANT, "| epochs", EPOCHS, "| lr", LR, "| batch", BATCH, "| precision", PRECISION, flush=True)

if not SMOKE:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip(), "NO GPU visible -- refusing to run"
    print("GPU:", r.stdout.strip(), flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kraken>=7.1.0"], check=True)
    chk = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"], capture_output=True, text=True)
    print("torch after install:", chk.stdout.strip(), chk.stderr.strip()[-200:], flush=True)
    if not chk.stdout.strip().endswith("True"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", "torch", "torchvision",
                        "--index-url", "https://download.pytorch.org/whl/cu121"], check=True)
        chk = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"], capture_output=True, text=True)
        print("torch after cu121 reinstall:", chk.stdout.strip(), flush=True)
        assert chk.stdout.strip().endswith("True"), "torch cannot see the GPU -- stopping before any training"
KETOS = shutil.which("ketos") or str(Path(sys.executable).parent / ("ketos.exe" if os.name == "nt" else "ketos"))
print("ketos:", KETOS, flush=True)
""")

md("## Data: frozen split, one folder of image + .gt.txt pairs per split")

code(f"""
FROZEN_VAL_IDS = set(@@FROZEN@@)
BAD_IDS = {{"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}}
DATA_DIR = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "Train.csv" in files:
        DATA_DIR = root; break
assert DATA_DIR, "Train.csv not found under /kaggle/input"
IMAGE_DIR = f"{{DATA_DIR}}/images"
rows = list(csv.DictReader(open(f"{{DATA_DIR}}/Train.csv", encoding="utf-8-sig")))
rows = [(r["ID"], r["Target"]) for r in rows]
chars = sorted({{c for _, t in rows for c in t}})
VOCAB = ["<blank>"] + chars
assert len(VOCAB) == 82, f"unexpected alphabet size {{len(VOCAB)}}"
train_rows = [(i, t) for i, t in rows if i not in BAD_IDS and i not in FROZEN_VAL_IDS]
val_rows = [(i, t) for i, t in rows if i not in BAD_IDS and i in FROZEN_VAL_IDS]
print("train", len(train_rows), "| val", len(val_rows), flush=True)
if not SMOKE:
    assert len(train_rows) == 3621 and len(val_rows) == 475, (len(train_rows), len(val_rows))
assert not ({{i for i, _ in train_rows}} & {{i for i, _ in val_rows}})
assert all(t.strip() and "\\n" not in t for _, t in train_rows + val_rows), "empty or multi-line target"
if SMOKE:
    train_rows, val_rows = train_rows[:16], val_rows[:8]
DATA = OUT / "ftdata"; shutil.rmtree(DATA, ignore_errors=True)
def dump(rs, sub):
    (DATA / sub).mkdir(parents=True, exist_ok=True); paths = []
    for i, t in rs:
        src = f"{{IMAGE_DIR}}/{{i}}.jpg"; assert os.path.exists(src), src
        shutil.copyfile(src, DATA / sub / f"{{i}}.jpg"); (DATA / sub / f"{{i}}.gt.txt").write_text(t, encoding="utf-8")
        paths.append(str((DATA / sub / f"{{i}}.jpg").resolve()).replace(chr(92), "/"))
    return paths
train_paths, val_paths = dump(train_rows, "train"), dump(val_rows, "val")
(DATA / "train.txt").write_text("\\n".join(train_paths), encoding="utf-8"); (DATA / "eval.txt").write_text("\\n".join(val_paths), encoding="utf-8")
print("wrote", len(train_paths), "train and", len(val_paths), "val pairs to", DATA, flush=True)
""".replace("@@FROZEN@@", repr(sorted(FROZEN_VAL_IDS))))

md("## Pretrained weights (checksum verified)")

code(f"""
WEIGHTS = Path(os.environ["PP_WEIGHTS"]) if SMOKE else OUT / "{VARIANT}.safetensors"
if not SMOKE:
    for attempt in range(3):
        try:
            urllib.request.urlretrieve("{WEIGHTS_URL}", WEIGHTS); break
        except Exception as e:
            print("download attempt", attempt, "failed:", e, flush=True); time.sleep(5)
    assert WEIGHTS.exists() and WEIGHTS.stat().st_size == {WEIGHTS_SIZE}, f"bad weights size {{WEIGHTS.stat().st_size if WEIGHTS.exists() else None}}"
    h = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(); assert h == "{WEIGHTS_SHA256}", f"bad weights sha256 {{h}}"
print("weights ok:", WEIGHTS, flush=True)
""")

md("## Precision / speed probe on 128 lines (falls back to 32-bit if the 16-bit run errors or gives NaN)")

code("""
def ketos_cmd(precision, out, epochs, train_list, eval_list, extra=()):
    dev = "cpu" if SMOKE else "cuda:0"
    return [KETOS, "-d", dev, "--precision", precision, "--workers", "0" if SMOKE else "2", "--threads", "4", "-s", "42",
            "train", "--arch", "ppocrv6", "--variant", VARIANT, "-i", str(WEIGHTS), "-f", "path", "-B", str(BATCH), "-N", str(epochs), "-q", "fixed",
            "--resize", "union", "-r", str(LR), "--optimizer", "AdamW", "-w", "0.01", "--max-width", "3072",
            "-e", str(eval_list), "-t", str(train_list), "-o", str(out), *extra]

def run_logged(cmd, log_path, timeout_s):
    t0 = time.time(); tail = []
    with open(log_path, "w", encoding="utf-8") as lg:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=os.environ.copy())
        for line in p.stdout:
            lg.write(line); tail.append(line)
            if len(tail) > 60: tail.pop(0)
            if time.time() - t0 > timeout_s:
                p.kill(); print("TIME LIMIT reached -- process killed", flush=True); return -9, "".join(tail), time.time() - t0
        p.wait()
    return p.returncode, "".join(tail), time.time() - t0

probe_dir = DATA / "probe"; probe_dir.mkdir(exist_ok=True)
(probe_dir / "train.txt").write_text("\\n".join(train_paths[:128]), encoding="utf-8"); (probe_dir / "eval.txt").write_text("\\n".join(val_paths[:64]), encoding="utf-8")
for prec in ([PRECISION] if SMOKE else ["16-mixed", "32-true"]):
    rc, tail, dt = run_logged(ketos_cmd(prec, OUT / f"probe_{prec}", 1, probe_dir / "train.txt", probe_dir / "eval.txt", ("--augment",)), OUT / f"probe_{prec}.log", 1500)
    bad = rc != 0 or re.search(r"\\bnan\\b|\\binf\\b", tail, re.I)
    print(f"probe {prec}: exit {rc}, {dt:.0f}s, {'FAILED' if bad else 'ok'}", flush=True)
    if not bad:
        PRECISION = prec; PROBE_S = dt; break
else:
    raise SystemExit("both precisions failed the probe -- stopping before the real run\\n" + tail[-1500:])
print("PRECISION =", PRECISION, "| probe wall time", round(PROBE_S), "s for 128 lines incl. startup", flush=True)
""")

md("## Training (hard time limit; best checkpoint by validation accuracy)")

code("""
RUN = OUT / "ft"; shutil.rmtree(RUN, ignore_errors=True)
extra = ("--augment", "--schedule", "cosine", "--cos-max", str(EPOCHS), "--cos-min-lr", "1e-6", "--warmup", str(WARMUP))
cmd = ketos_cmd(PRECISION, RUN, EPOCHS, DATA / "train.txt", DATA / "eval.txt", extra)
print("TRAIN:", " ".join(cmd), flush=True)
rc, tail, dt = run_logged(cmd, OUT / "train.log", MAX_TRAIN_H * 3600)
print(f"training finished: exit {rc}, {dt/60:.1f} min", flush=True); print(tail[-1800:], flush=True)
best = sorted(RUN.glob("best_*.safetensors"), key=lambda p: float(p.stem.split("_")[1]))
if not best:                                            # killed or crashed before the final conversion: convert the best checkpoint
    ck = sorted(RUN.glob("checkpoint_*.ckpt"), key=lambda p: float(p.stem.rsplit("-", 1)[1]))
    assert ck, "no checkpoint produced -- nothing to salvage"
    subprocess.run([KETOS, "convert", "-o", str(RUN / "best_salvaged.safetensors"), str(ck[-1])], check=True)
    best = [RUN / "best_salvaged.safetensors"]
BEST = best[-1]; shutil.copyfile(BEST, OUT / "ppocr_ft_best.safetensors")
print("best weights:", BEST.name, "->", OUT / "ppocr_ft_best.safetensors", flush=True)
""")

md("## Predictions and frame log-probabilities (our 82-class layout) for val and test")

code("""
import numpy as np, torch
from PIL import Image
from kraken.models import load_models
from kraken.lib.dataset.utils import ImageInputTransforms
from kraken.lib.ctc_decoder import greedy_decoder
dev = torch.device("cuda" if torch.cuda.is_available() and not SMOKE else "cpu")
mm = load_models(str(OUT / "ppocr_ft_best.safetensors"))[0]; mm.eval(); mm.nn.to(dev)
cols = [0] + [int(np.atleast_1d(mm.codec.encode(ch))[0]) for ch in VOCAB[1:]]
assert len(set(cols)) == 82 and all(len(np.atleast_1d(mm.codec.encode(ch))) == 1 for ch in VOCAB[1:]), "codec does not map our alphabet 1:1"
json.dump(VOCAB, open(OUT / "vocab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
tf = ImageInputTransforms(1, 96, 0, 3, 16, valid_norm=False, force_binarization=False)   # pad 16 = training default

def lev(a, b):
    dp = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(b) + 1):
            cur = dp[j]; dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j - 1], dp[j]); prev = cur
    return dp[-1]

def infer(ids, name, refs=None):
    store, preds = {}, {}; t0 = time.time()
    for k, i in enumerate(ids):
        im = Image.open(f"{IMAGE_DIR}/{i}.jpg").convert("RGB"); x = tf(im).unsqueeze(0).to(dev)
        with torch.inference_mode():
            logits, _ = mm.nn(x, torch.tensor([x.shape[3]]).to(dev))
        lp = torch.log_softmax(logits[0, :, 0, :].float(), 0)
        store[i] = lp[cols, :].T.cpu().numpy().astype(np.float16)
        dec = mm.codec.decode(greedy_decoder(lp.exp().cpu().numpy())[0]); preds[i] = "".join(c for c, *_ in dec)
        if (k + 1) % 200 == 0: print(f"{name}: {k+1}/{len(ids)} ({time.time()-t0:.0f}s)", flush=True)
    np.savez_compressed(OUT / f"{name}_logits.npz", **store)
    with open(OUT / f"{name}_preds.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["ID", "Target"]); [w.writerow([i, preds[i]]) for i in ids]
    if refs:
        ce = sum(lev(list(preds[i]), list(refs[i])) for i in ids) / sum(len(refs[i]) for i in ids)
        we = sum(lev(preds[i].split(), refs[i].split()) for i in ids) / sum(len(refs[i].split()) for i in ids)
        print(f"{name}: greedy CER {ce:.4f}  WER {we:.4f}  ({len(ids)} lines)", flush=True)
    return preds

val_ids = [i for i, _ in val_rows]
infer(val_ids, "val", dict(val_rows))
test_rows = list(csv.DictReader(open(f"{DATA_DIR}/Test.csv", encoding="utf-8-sig")))
test_ids = [r["ID"] for r in test_rows]
if SMOKE: test_ids = test_ids[:8]
infer(test_ids, "test")
print("DONE", flush=True)
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
d = ROOT / "notebooks" / "ppocr_ft"; d.mkdir(parents=True, exist_ok=True)
for c in CELLS:
    if c["cell_type"] == "code":
        compile("".join(c["source"]), "cell", "exec")            # syntax check every cell
(d / "ppocr_ft.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": "ACCOUNT/barbados-ppocr-ft", "title": "Barbados PP-OCRv6 fine-tune", "code_file": "ppocr_ft.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": ["modestesavadogomaths/barbados-htr-data"], "competition_sources": [], "kernel_sources": []}, indent=2), encoding="utf-8")
print("wrote", d)
