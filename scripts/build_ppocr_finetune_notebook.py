"""Kaggle notebook: fine-tune the pretrained PP-OCRv6 `medium` recognizer (kraken 7.1, Apache-2.0 weights, Zenodo 21788410) on the 3621 real train
lines, validating on the FROZEN 475-line val, RESUMABLE, with a hard 3.5 h GPU budget.

Design decisions (each verified against the kraken 7.1.1 source, see STRATEGY.md 2026-09-25):
  * AdamW (not the default AdamW+Muon): with AdamW the cosine schedule length is `--cos-max` (epochs), independent of `-N`. Run 1 trains
    8 epochs on a 16-epoch schedule; run 2 (`--resume`) continues epochs 9-16 with the identical LR curve = as if never stopped.
    (The Muon path derives its schedule from max_epochs, so a resume would make the LR jump.)
  * max_width 3072: kraken pads EVERY batch to max_width and DROPS longer lines; 3072 drops 3/3621 lines (default 2560 would drop 68).
  * batch 16 (kraken default 64 would give only 57 steps/epoch); lr 2e-4 peak, 200 warmup steps, cosine to 1e-6 at epoch 16, wd 0.01, clip 1.0.
  * kraken's historical-line augmentation (p=0.5, <=3 mild ops); 16-bit mixed precision with automatic 32-bit fallback (probe); fixed seed 42.
  * Time: watchdog hard-exit at 3.40 h, training must end by 3.05 h, inference latest start 3.20 h (all measured from the first cell).
  * State: state/resume.ckpt (last epoch: weights+optimizer+scheduler+scaler), state/best.ckpt, state/run_config.json (all hyperparameters,
    command, versions, per-epoch val metrics, exact resume instructions).
Smoke mode (BARBADOS_SMOKE=1) = local CPU dry run only (small model, tiny data).
Outputs: notebooks/ppocr_ft/ (run 1) and notebooks/ppocr_ft_r2/ (run 2, kernel_sources = run 1).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from frozen_val_ids import FROZEN_VAL_IDS  # noqa: E402

CONST = {"@@VARIANT@@": "medium", "@@SCHED@@": "16", "@@FIRST@@": "8", "@@RESUMET@@": "16", "@@LR@@": "2e-4", "@@WD@@": "0.01",
         "@@BATCH@@": "16", "@@WARMUP@@": "200", "@@MAXW@@": "3072",
         "@@URL@@": "https://zenodo.org/records/21788410/files/medium.safetensors?download=1", "@@WSIZE@@": "63779644",
         "@@WSHA@@": "15313b51ace64cbfa81f8f6ef25ad64f04e5a6fb7f7823e67b107527bc081ac9", "@@FROZEN@@": repr(sorted(FROZEN_VAL_IDS))}
CELLS = []


def code(src):
    for k, v in CONST.items():
        src = src.replace(k, v)
    assert "@@" not in src, "unreplaced placeholder"
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


def md(src):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


md("""
# PP-OCRv6 (kraken) fine-tuning on the Barbados train lines -- resumable, 3.5 h GPU budget
Run 1: 8 epochs of a 16-epoch cosine schedule. Run 2 (attach run 1's output as a kernel source): resumes and finishes epochs 9-16.
Attach dataset `barbados-htr-data`; internet ON (pip install kraken, download weights).
""")

code(r"""
import os, sys, subprocess, json, time, shutil, hashlib, re, csv, io, math, random, threading, urllib.request
from pathlib import Path
T_START = time.time()
def elapsed_h(): return (time.time() - T_START) / 3600
SMOKE = bool(os.environ.get("BARBADOS_SMOKE"))          # local CPU dry run only; never set on Kaggle
VARIANT, SCHEDULE_EPOCHS, FIRST_TARGET, RESUME_TARGET = "@@VARIANT@@", @@SCHED@@, @@FIRST@@, @@RESUMET@@
LR, WD, BATCH, ACCUM, WARMUP, MAX_WIDTH = @@LR@@, @@WD@@, @@BATCH@@, 1, @@WARMUP@@, @@MAXW@@
BUDGET_H, HARD_EXIT_H, TRAIN_END_H, INFER_LATEST_H = 3.5, 3.40, 3.05, 3.20     # hours since the first cell
if SMOKE:
    VARIANT, SCHEDULE_EPOCHS, FIRST_TARGET, RESUME_TARGET, BATCH, WARMUP = "small", 2, 1, 2, 4, 2
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working")); OUT.mkdir(parents=True, exist_ok=True)      # saved as kernel output
TMP = Path(os.environ.get("TMP_DIR", "/kaggle/temp")); TMP.mkdir(parents=True, exist_ok=True)         # scratch, NOT saved
os.environ["TORCHDYNAMO_DISABLE"] = "1"                 # no torch.compile: does not depend on a C++ compiler being present
def _watchdog():
    while True:
        time.sleep(20)
        if elapsed_h() > HARD_EXIT_H and not SMOKE:
            print(f"WATCHDOG: {elapsed_h():.2f} h -- hard limit reached, exiting to protect the {BUDGET_H} h GPU budget", flush=True); os._exit(0)
threading.Thread(target=_watchdog, daemon=True).start()
print("SMOKE" if SMOKE else "KAGGLE RUN", "| variant", VARIANT, "| schedule epochs", SCHEDULE_EPOCHS, "| lr", LR, "| batch", BATCH, flush=True)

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
from importlib.metadata import version as _v
VERSIONS = {"kraken": _v("kraken"), "python": sys.version.split()[0]}
print("ketos:", KETOS, VERSIONS, f"| elapsed {elapsed_h():.2f} h", flush=True)
""")

md("## Data: frozen split, image + .gt.txt pairs (scratch folder)")

code(r"""
FROZEN_VAL_IDS = set(@@FROZEN@@)
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}
DATA_DIR = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "Train.csv" in files:
        DATA_DIR = root; break
assert DATA_DIR, "Train.csv not found under /kaggle/input"
IMAGE_DIR = f"{DATA_DIR}/images"
rows = [(r["ID"], r["Target"]) for r in csv.DictReader(open(f"{DATA_DIR}/Train.csv", encoding="utf-8-sig"))]
VOCAB = ["<blank>"] + sorted({c for _, t in rows for c in t})
assert len(VOCAB) == 82, f"unexpected alphabet size {len(VOCAB)}"
train_rows = [(i, t) for i, t in rows if i not in BAD_IDS and i not in FROZEN_VAL_IDS]
val_rows = [(i, t) for i, t in rows if i not in BAD_IDS and i in FROZEN_VAL_IDS]
print("train", len(train_rows), "| val", len(val_rows), flush=True)
if not SMOKE:
    assert len(train_rows) == 3621 and len(val_rows) == 475, (len(train_rows), len(val_rows))
assert not ({i for i, _ in train_rows} & {i for i, _ in val_rows})
assert all(t.strip() and "\n" not in t for _, t in train_rows + val_rows), "empty or multi-line target"
if SMOKE:
    train_rows, val_rows = train_rows[:16], val_rows[:8]
DATA = TMP / "ftdata"; shutil.rmtree(DATA, ignore_errors=True)
def dump(rs, sub):
    (DATA / sub).mkdir(parents=True, exist_ok=True); paths = []
    for i, t in rs:
        src = f"{IMAGE_DIR}/{i}.jpg"; assert os.path.exists(src), src
        shutil.copyfile(src, DATA / sub / f"{i}.jpg"); (DATA / sub / f"{i}.gt.txt").write_text(t, encoding="utf-8")
        paths.append(str((DATA / sub / f"{i}.jpg").resolve()).replace(chr(92), "/"))
    return paths
train_paths, val_paths = dump(train_rows, "train"), dump(val_rows, "val")
(DATA / "train.txt").write_text("\n".join(train_paths), encoding="utf-8"); (DATA / "eval.txt").write_text("\n".join(val_paths), encoding="utf-8")
print("wrote", len(train_paths), "train and", len(val_paths), "val pairs to", DATA, f"| elapsed {elapsed_h():.2f} h", flush=True)

# ---- resume detection: a previous run's state (kernel source / dataset), or none for a fresh start ----
cands = [Path(os.environ["RESUME_DIR"])] if os.environ.get("RESUME_DIR") else [Path(r) for r, d, f in os.walk("/kaggle/input") if "resume.ckpt" in f and "run_config.json" in f]
RESUME_SRC = cands[0] if cands else None
RESUME = RESUME_SRC is not None
if RESUME:
    prev = json.load(open(RESUME_SRC / "run_config.json"))
    assert prev["schedule_epochs"] == SCHEDULE_EPOCHS and prev["variant"] == VARIANT, "checkpoint comes from a different configuration"
    EPOCHS_DONE, TARGET = prev["epochs_done"], RESUME_TARGET
    PRECISION, BATCH, ACCUM = prev["precision"], prev["batch"], prev["accum"]
    assert TARGET > EPOCHS_DONE, f"nothing to do: {EPOCHS_DONE} epochs already done, target {TARGET}"
    print(f"RESUME from {RESUME_SRC}: {EPOCHS_DONE} epochs done -> training up to epoch {TARGET} (precision {PRECISION}, batch {BATCH}x{ACCUM})", flush=True)
else:
    EPOCHS_DONE, TARGET, PRECISION = 0, FIRST_TARGET, ("32-true" if SMOKE else "16-mixed")
    print(f"FRESH start: training {TARGET} epochs of a {SCHEDULE_EPOCHS}-epoch schedule", flush=True)
""")

md("## Pretrained weights (fresh start only; checksum verified)")

code(r"""
WEIGHTS = Path(os.environ["PP_WEIGHTS"]) if SMOKE else OUT / "@@VARIANT@@.safetensors"
if not RESUME and not SMOKE:
    for attempt in range(3):
        try:
            urllib.request.urlretrieve("@@URL@@", WEIGHTS); break
        except Exception as e:
            print("download attempt", attempt, "failed:", e, flush=True); time.sleep(5)
    assert WEIGHTS.exists() and WEIGHTS.stat().st_size == @@WSIZE@@, f"bad weights size {WEIGHTS.stat().st_size if WEIGHTS.exists() else None}"
    h = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(); assert h == "@@WSHA@@", f"bad weights sha256 {h}"
print("weights:", WEIGHTS if not RESUME else "(resume: taken from the checkpoint)", flush=True)
""")

md("## kraken command, logged runner with a hard time limit")

code(r"""
def ketos_cmd(precision, batch, accum, out, epochs, train_list, eval_list, weights=None, resume=None, augment=True):
    dev = "cpu" if SMOKE else "cuda:0"
    cmd = [KETOS, "-d", dev, "--precision", precision, "--workers", "0" if SMOKE else "3", "--threads", "4" if SMOKE else "2", "-s", "42",
           "train", "--arch", "ppocrv6", "--variant", VARIANT]
    cmd += ["--resume", str(resume)] if resume else ["-i", str(weights)]
    cmd += ["-f", "path", "-B", str(batch), "--accumulate-grad-batches", str(accum), "-N", str(epochs), "-q", "fixed", "--resize", "union",
            "-r", str(LR), "--optimizer", "AdamW", "-w", str(WD), "--gradient-clip-val", "1.0", "--max-width", str(MAX_WIDTH),
            "--schedule", "cosine", "--cos-max", str(SCHEDULE_EPOCHS), "--cos-min-lr", "1e-6", "--warmup", str(WARMUP),
            "-e", str(eval_list), "-t", str(train_list), "-o", str(out)]
    if augment: cmd.append("--augment")
    return cmd

def run_logged(cmd, log_path, timeout_s):
    t0 = time.time(); tail = []
    with open(log_path, "w", encoding="utf-8") as lg:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=os.environ.copy())
        for line in p.stdout:
            lg.write(line); tail.append(line)
            if len(tail) > 80: tail.pop(0)
            if time.time() - t0 > timeout_s:
                p.kill(); print("TIME LIMIT reached -- training process killed", flush=True); return -9, "".join(tail), time.time() - t0
        p.wait()
    return p.returncode, "".join(tail), time.time() - t0
""")

md("## Precision / batch / speed probe (fresh start only). Two runs of different size give the true seconds per line.")

code(r"""
PER_LINE_S = None
if not RESUME:
    pd_ = TMP / "probe"; pd_.mkdir(exist_ok=True)
    nA, nB = (8, 16) if SMOKE else (64, 192)
    def probe(prec, b, a, n, tag):
        (pd_ / f"train_{n}.txt").write_text("\n".join(train_paths[:n]), encoding="utf-8"); (pd_ / "eval.txt").write_text("\n".join(val_paths[:16]), encoding="utf-8")
        rc, tail, dt = run_logged(ketos_cmd(prec, b, a, TMP / f"probe_{tag}", 1, pd_ / f"train_{n}.txt", pd_ / "eval.txt", weights=WEIGHTS), TMP / f"probe_{tag}.log", 1500)
        bad = rc != 0 or re.search(r"\bnan\b|\binf\b", tail, re.I)
        print(f"probe {tag} ({prec}, batch {b}x{a}, {n} lines): exit {rc}, {dt:.0f}s, {'FAILED' if bad else 'ok'}", flush=True)
        return (not bad), dt, tail
    attempts = [(PRECISION, BATCH, 1)] if SMOKE else [("16-mixed", 16, 1), ("16-mixed", 8, 2), ("32-true", 8, 2)]
    for prec, b, a in attempts:
        ok, tA, tail = probe(prec, b, a, nA, f"A_{prec}_{b}")
        if ok:
            PRECISION, BATCH, ACCUM = prec, b, a
            ok2, tB, tail = probe(prec, b, a, nB, f"B_{prec}_{b}")
            assert ok2, "the larger probe failed"
            PER_LINE_S = max((tB - tA) / (nB - nA), 1e-3); break
    else:
        raise SystemExit("all probe configurations failed -- stopping before the real run\n" + tail[-1500:])
    est_epoch = PER_LINE_S * (len(train_paths) + 0.35 * len(val_paths))
    avail = max(TRAIN_END_H - elapsed_h(), 0) * 3600
    print(f"CHOSEN: precision {PRECISION}, batch {BATCH}x{ACCUM} | {PER_LINE_S:.3f} s/line -> ~{est_epoch/60:.1f} min/epoch -> {TARGET} epochs ~{est_epoch*TARGET/3600:.2f} h "
          f"(available for training: {avail/3600:.2f} h) | elapsed {elapsed_h():.2f} h", flush=True)
    if est_epoch * TARGET > avail:
        print("WARNING: projected training time exceeds the budget; the time limit will stop it after the last completed epoch", flush=True)
""")

md("## Training (hard time limit, checkpoint every epoch)")

code(r"""
RUN = TMP / "ft"; shutil.rmtree(RUN, ignore_errors=True); RUN.mkdir(parents=True)
resume_path = None
if RESUME:                                             # put the previous checkpoints back under their ORIGINAL names (kraken's top-k bookkeeping points at them)
    shutil.copyfile(RESUME_SRC / "resume.ckpt", RUN / prev["last_ckpt_name"])
    if prev["best_ckpt_name"] != prev["last_ckpt_name"]:
        shutil.copyfile(RESUME_SRC / "best.ckpt", RUN / prev["best_ckpt_name"])
    resume_path = RUN / prev["last_ckpt_name"]
cmd = ketos_cmd(PRECISION, BATCH, ACCUM, RUN, TARGET, DATA / "train.txt", DATA / "eval.txt", weights=WEIGHTS, resume=resume_path)
limit_s = (TRAIN_END_H - elapsed_h()) * 3600
assert limit_s > 300, f"less than 5 minutes of training budget left ({limit_s:.0f}s)"
print("TRAIN:", " ".join(cmd), f"\ntime limit for training: {limit_s/60:.0f} min (elapsed {elapsed_h():.2f} h)", flush=True)
rc, tail, dt = run_logged(cmd, OUT / "train.log", limit_s)
print(f"training process ended: exit {rc}, {dt/60:.1f} min | elapsed {elapsed_h():.2f} h", flush=True); print(tail[-1500:], flush=True)
""")

md("## Save the full state (weights + optimizer + scheduler + hyperparameters) so training can be resumed exactly")

code(r"""
def ckpts():
    out = []
    for p in RUN.glob("checkpoint_*.ckpt"):
        m = re.match(r"checkpoint_(\d+)-([0-9.]+)\.ckpt$", p.name)
        if m: out.append((int(m.group(1)), float(m.group(2)), p))
    return out
cks = ckpts(); assert cks, "no checkpoint was produced -- nothing to save"
last = max(cks, key=lambda c: c[0]); best = max(cks, key=lambda c: c[1])
STATE = OUT / "state"; shutil.rmtree(STATE, ignore_errors=True); STATE.mkdir(parents=True)
shutil.copyfile(last[2], STATE / "resume.ckpt")
if best[2] != last[2]: shutil.copyfile(best[2], STATE / "best.ckpt")
else: shutil.copyfile(last[2], STATE / "best.ckpt")
history = sorted([(e + 1, m) for e, m, _ in cks])
RUN_CONFIG = {"variant": VARIANT, "schedule_epochs": SCHEDULE_EPOCHS, "epochs_done": last[0] + 1, "target_this_run": TARGET, "precision": PRECISION,
              "batch": BATCH, "accum": ACCUM, "lr": LR, "weight_decay": WD, "warmup_steps": WARMUP, "cos_min_lr": 1e-6, "max_width": MAX_WIDTH,
              "optimizer": "AdamW", "augment": "kraken DefaultAugmenter (p=0.5, max 3 ops)", "seed": 42, "grad_clip": 1.0, "resize": "union",
              "last_ckpt_name": last[2].name, "best_ckpt_name": best[2].name, "best_epoch": best[0] + 1, "best_val_metric": best[1],
              "val_metric_by_epoch": history, "versions": VERSIONS, "train_lines": len(train_paths), "val_lines": len(val_paths),
              "per_line_seconds": PER_LINE_S, "elapsed_h_at_save": round(elapsed_h(), 3), "command": cmd,
              "resume_instructions": "attach this kernel's output as a kernel source of a new kernel running the same notebook: it auto-detects state/resume.ckpt and continues to RESUME_TARGET epochs"}
json.dump(RUN_CONFIG, open(STATE / "run_config.json", "w"), indent=1)
print(f"state saved: epochs done {RUN_CONFIG['epochs_done']}, last {last[2].name}, best {best[2].name} (epoch {best[0]+1}, val metric {best[1]:.4f})", flush=True)
print("val metric by epoch:", history, flush=True)
# weights of the BEST epoch (converted here, not relying on kraken's final conversion)
BEST_W = OUT / "ppocr_ft_best.safetensors"
subprocess.run([KETOS, "convert", "-o", str(BEST_W), str(best[2])], check=True)
print("best weights:", BEST_W, f"| elapsed {elapsed_h():.2f} h", flush=True)
""")

md("## Predictions and frame log-probabilities (our 82-class layout) for val and test, from the best epoch")

code(r"""
assert elapsed_h() < INFER_LATEST_H or SMOKE, f"too late ({elapsed_h():.2f} h) to start inference safely; state and weights are already saved"
import numpy as np, torch
from PIL import Image
from kraken.models import load_models
from kraken.lib.dataset.utils import ImageInputTransforms
from kraken.lib.ctc_decoder import greedy_decoder
dev = torch.device("cuda" if torch.cuda.is_available() and not SMOKE else "cpu")
mm = load_models(str(BEST_W))[0]; mm.eval(); mm.nn.to(dev)
cols = [0] + [int(np.atleast_1d(mm.codec.encode(ch))[0]) for ch in VOCAB[1:]]
assert len(set(cols)) == 82 and all(len(np.atleast_1d(mm.codec.encode(ch))) == 1 for ch in VOCAB[1:]), "codec does not map our alphabet 1:1"
json.dump(VOCAB, open(OUT / "vocab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
tf = ImageInputTransforms(1, 96, 0, 3, 16, valid_norm=False, force_binarization=False)   # pad 16 = training default

def lev(a, b):
    dp = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev_, dp[0] = dp[0], i
        for j in range(1, len(b) + 1):
            cur = dp[j]; dp[j] = prev_ if a[i - 1] == b[j - 1] else 1 + min(prev_, dp[j - 1], dp[j]); prev_ = cur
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
        if (k + 1) % 200 == 0: print(f"{name}: {k+1}/{len(ids)} ({time.time()-t0:.0f}s) elapsed {elapsed_h():.2f} h", flush=True)
    np.savez_compressed(OUT / f"{name}_logits.npz", **store)
    with open(OUT / f"{name}_preds.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["ID", "Target"]); [w.writerow([i, preds[i]]) for i in ids]
    if refs:
        ce = sum(lev(list(preds[i]), list(refs[i])) for i in ids) / sum(len(refs[i]) for i in ids)
        we = sum(lev(preds[i].split(), refs[i].split()) for i in ids) / sum(len(refs[i].split()) for i in ids)
        print(f"{name}: greedy CER {ce:.4f}  WER {we:.4f}  ({len(ids)} lines)", flush=True)
    return preds

infer([i for i, _ in val_rows], "val", dict(val_rows))
test_ids = [r["ID"] for r in csv.DictReader(open(f"{DATA_DIR}/Test.csv", encoding="utf-8-sig"))]
if SMOKE: test_ids = test_ids[:8]
infer(test_ids, "test")
print(f"DONE | epochs done {RUN_CONFIG['epochs_done']}/{SCHEDULE_EPOCHS} | total elapsed {elapsed_h():.2f} h (budget {BUDGET_H} h)", flush=True)
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
for c in CELLS:
    if c["cell_type"] == "code":
        compile("".join(c["source"]), "cell", "exec")            # syntax check every cell
# NOTE: Kaggle derives the kernel slug from the TITLE (slugified), not from `id`: title "Barbados PP-OCRv6 fine-tune run 1" -> barbados-pp-ocrv6-fine-tune-run-1
for slug, folder, sources in (("barbados-pp-ocrv6-fine-tune-run-1", "ppocr_ft", []), ("barbados-pp-ocrv6-fine-tune-run-2", "ppocr_ft_r2", ["arthurawi/barbados-pp-ocrv6-fine-tune-run-1"])):
    d = ROOT / "notebooks" / folder; d.mkdir(parents=True, exist_ok=True)
    (d / f"{folder}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"arthurawi/{slug}", "title": f"Barbados PP-OCRv6 fine-tune {'run 1' if not sources else 'run 2'}", "code_file": f"{folder}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["modestesavadogomaths/barbados-htr-data"], "competition_sources": [], "kernel_sources": sources}, indent=2), encoding="utf-8")
    print("wrote", d)
