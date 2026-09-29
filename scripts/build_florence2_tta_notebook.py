"""Kaggle notebook(s): INFERENCE-ONLY decode of an already-trained Florence-2 adapter, with a DIFFERENT line-folding jitter than training used,
to produce a genuinely decorrelated additional Florence-2 candidate FAST (no training, no waiting for a GPU training budget). Same mechanism that
made F13 the best submission so far (giving the line reranker multiple independent, strong Florence-2 opinions, STRATEGY.md 2026-09-27/28/29):
a differently-folded decode of an ALREADY-TRAINED adapter is a cheap way to get another one -- but F14 showed this does not extend unconditionally
to just any 4th source: it specifically needs an adapter with HONEST (non-proxied) val predictions of its own, which run 1 and run 2 have and
run 3 (TRAIN_ON_VAL) does not. So the second TTA variant here targets run 2's adapter, not run 3's.

No training loop at all: load an adapter (attached as a kernel_source, same resume-detection as build_florence2_finetune_notebook.py), decode
val (475) + test (1374) at beam 3 with a fixed alternate fold jitter (different rng seed per variant). Smoke mode (BARBADOS_SMOKE=1) = tiny CPU dry run.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from frozen_val_ids import FROZEN_VAL_IDS  # noqa: E402

FOLD_SRC = (ROOT / "scripts" / "florence_fold.py").read_text(encoding="utf-8")

TTA_VARIANTS = [
    dict(folder="florence2_tta", slug="barbados-florence-2-tta-altfold", title="Barbados Florence-2 tta altfold",
         source="modestesavadogomaths/barbados-florence-2-lora-line-fold", jitter="0.06", seed="7"),
    # second TTA variant: run 2's adapter (also has honest val preds, unlike run 3/TRAIN_ON_VAL -- see STRATEGY.md 2026-09-29 F14 result)
    # + a different jitter/seed, for genuine decorrelation from florence2/florence2b/florence2c rather than repeating run 1 again
    dict(folder="florence2_tta2", slug="barbados-florence-2-tta2-altfold", title="Barbados Florence-2 tta2 altfold",
         source="modestesavadogomaths/barbados-florence-2-lora-line-fold-run-2", jitter="0.10", seed="13"),
    # third TTA variant: run 1's adapter again, but a THIRD distinct jitter/seed (0.06/seed7 already used for variant 1) -- for a 6th candidate
    dict(folder="florence2_tta3", slug="barbados-florence-2-tta3-altfold", title="Barbados Florence-2 tta3 altfold",
         source="modestesavadogomaths/barbados-florence-2-lora-line-fold", jitter="0.08", seed="23"),
]


def build_variant(v):
    CONST = {"@@FROZEN@@": repr(sorted(FROZEN_VAL_IDS)), "@@FOLD@@": FOLD_SRC, "@@SEED@@": v["seed"], "@@JITTER@@": v["jitter"]}
    CELLS = []

    def code(src):
        for k, val in CONST.items():
            src = src.replace(k, val)
        assert "@@" not in src, "unreplaced placeholder"
        CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})

    def md(src):
        CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})

    md(f"""
# Florence-2 -- alternate-fold TTA decode (inference only, no training) -- fast, ~30 min budget
Adapter source: `{v['source']}`. Attach dataset `barbados-htr-data` AND that kernel_source. Internet ON.
""")

    code(r"""
import os, sys, subprocess, json, time, shutil, csv, io, math, random, threading, zipfile
from pathlib import Path
T_START = time.time()
def elapsed_h(): return (time.time() - T_START) / 3600
SMOKE = bool(os.environ.get("BARBADOS_SMOKE"))
BUDGET_H, HARD_EXIT_H = 0.5, 0.45
LORA_R, LORA_ALPHA = 32, 64
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working")); OUT.mkdir(parents=True, exist_ok=True)
def _watchdog():
    while True:
        time.sleep(15)
        if elapsed_h() > HARD_EXIT_H and not SMOKE:
            print(f"WATCHDOG: {elapsed_h():.2f} h -- hard limit, exiting", flush=True); os._exit(0)
threading.Thread(target=_watchdog, daemon=True).start()
print("SMOKE (CPU)" if SMOKE else "KAGGLE RUN", flush=True)
if not SMOKE:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip(), "NO GPU visible -- refusing to run"
    print("GPU:", r.stdout.strip(), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.17.0", "peft==0.20.0", "accelerate"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
import torch, numpy as np
from PIL import Image
import transformers, peft
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, "| peft", peft.__version__, flush=True)
if not SMOKE:
    assert torch.cuda.is_available(), "torch cannot see the GPU -- stopping before any inference"
from transformers import Florence2ForConditionalGeneration, AutoProcessor
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"
random.seed(@@SEED@@); np.random.seed(@@SEED@@); torch.manual_seed(@@SEED@@)   # DIFFERENT seed than training (42) -- part of the decorrelation
""")

    md("## Line folding (alternate jitter: fixed but different from training's per-sample jitter)")

    code(r"""
@@FOLD@@
ALT_JITTER = @@JITTER@@     # training used jitter=0.02 (small, per-sample-random); this decode uses a larger FIXED jitter with a different rng seed
""")

    md("## Data + adapter (attached as a kernel_source, resume-style detection)")

    code(r"""
FROZEN_VAL_IDS = set(@@FROZEN@@)
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}
DATA_DIR = next(root for root, dirs, files in os.walk(os.environ.get("DATA_ROOT", "/kaggle/input")) if "Train.csv" in files)
IMAGE_DIR = f"{DATA_DIR}/images"
rows = [(r["ID"], r["Target"]) for r in csv.DictReader(open(f"{DATA_DIR}/Train.csv", encoding="utf-8-sig"))]
val_rows = sorted([(i, t) for i, t in rows if i not in BAD_IDS and i in FROZEN_VAL_IDS])
test_ids = [r["ID"] for r in csv.DictReader(open(f"{DATA_DIR}/Test.csv", encoding="utf-8-sig"))]
if not SMOKE: assert len(val_rows) == 475
if SMOKE: val_rows, test_ids = val_rows[:8], test_ids[:4]
print("val:", len(val_rows), "| test:", len(test_ids), flush=True)

if os.environ.get("RESUME_DIR"):
    ADAPTER_DIR = Path(os.environ["RESUME_DIR"])
else:
    _cands = [Path(r) for r, d, f in os.walk(os.environ.get("DATA_ROOT", "/kaggle/input")) if "adapter_model.safetensors" in f]
    _cands.sort(key=lambda p: p.name != "adapter_best")
    ADAPTER_DIR = _cands[0] if _cands else None
assert ADAPTER_DIR is not None or SMOKE, "no adapter found under /kaggle/input -- attach the right kernel_source"
print("adapter:", ADAPTER_DIR, flush=True)
MODEL_ID = "florence-community/Florence-2-large" if not SMOKE else "florence-community/Florence-2-base"
""")

    md("## Model + decode helpers (same as the training notebook)")

    code(r"""
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
def score_public(preds, refs):
    w = np.mean([lev(preds[i].split(), refs[i].split()) for i in refs]); c = np.mean([lev(list(preds[i]), list(refs[i])) for i in refs])
    return 0.5 * (1 - w / 12) + 0.5 * (1 - c / 55)
def cer(preds, refs): return sum(lev(list(preds[i]), list(refs[i])) for i in refs) / sum(len(refs[i]) for i in refs)

class Lines(torch.utils.data.Dataset):
    def __init__(self, ids): self.ids = ids
    def __len__(self): return len(self.ids)
    def __getitem__(self, k):
        i = self.ids[k]
        im = Image.open(f"{IMAGE_DIR}/{i}.jpg").convert("RGB")
        rng = np.random.default_rng(hash(i) % (2**32))    # deterministic per-line alternate jitter, decorrelated from training's per-EPOCH randomness
        canvas, K = fold_line(im, jitter=ALT_JITTER, rng=rng)
        px = proc.image_processor(images=canvas, return_tensors="pt").pixel_values[0]
        return i, px

def make_loader(ids, bs): return torch.utils.data.DataLoader(Lines(ids), batch_size=bs, shuffle=False,
                                                              collate_fn=lambda b: ([x[0] for x in b], torch.stack([x[1] for x in b])), num_workers=0 if SMOKE else 3)

proc = AutoProcessor.from_pretrained(MODEL_ID)
model = Florence2ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.float32)
names = sorted({n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in
                {"qkv", "proj", "fc1", "fc2", "q_proj", "k_proj", "v_proj", "out_proj"}})
model = peft.get_peft_model(model, peft.LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, target_modules=names, bias="none"))
if not SMOKE or ADAPTER_DIR is not None:
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    sd = load_file(str(ADAPTER_DIR / "adapter_model.safetensors"))
    print("loaded adapter:", set_peft_model_state_dict(model, sd).unexpected_keys[:3], flush=True)
model.to(DEV); model.eval()
dummy = Image.new("RGB", (768, 768), (255, 255, 255)); enc = proc(text=["<OCR>"], images=[dummy], return_tensors="pt")
PROMPT = (enc["input_ids"][0], enc["attention_mask"][0])

@torch.no_grad()
def decode(ids, beams, bs=16, tag=None, out_csv=None):
    preds = {}; t0 = time.time()
    for n, (bids, px) in enumerate(make_loader(ids, bs)):
        inp = PROMPT[0].unsqueeze(0).repeat(len(bids), 1).to(DEV); att = PROMPT[1].unsqueeze(0).repeat(len(bids), 1).to(DEV)
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            gen = model.generate(input_ids=inp, attention_mask=att, pixel_values=px.to(DEV), num_beams=beams, max_new_tokens=200, do_sample=False)
        for i, s in zip(bids, proc.tokenizer.batch_decode(gen, skip_special_tokens=True)): preds[i] = " ".join(s.split())
        if tag and (n + 1) % 10 == 0:
            print(f"  {tag}: {len(preds)}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
            if out_csv: pd_write(out_csv, preds)
    if out_csv: pd_write(out_csv, preds)
    return preds
def pd_write(path, preds):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["ID", "Target"]); [w.writerow([i, s]) for i, s in preds.items()]
""")

    md("## Decode: val (475) then test (1374), beam 3, alternate fold")

    code(r"""
refs = dict(val_rows)
vp = decode([i for i, _ in val_rows], 3, tag="val", out_csv=OUT / "val_preds.csv")
print(f"VAL beam3 (alt fold jitter={ALT_JITTER}): CER {cer(vp, refs):.4f} | public-form score {score_public(vp, refs):.5f} ({len(vp)} lines) | {elapsed_h():.2f} h", flush=True)
json.dump({"adapter": str(ADAPTER_DIR), "alt_jitter": ALT_JITTER, "val_cer_beam3": cer(vp, refs), "val_score_beam3": score_public(vp, refs), "smoke": SMOKE},
          open(OUT / "run_config.json", "w"), indent=1)
tp = decode(test_ids, 3, tag="test", out_csv=OUT / "test_preds.csv")
assert len(tp) == len(test_ids) and all(i in tp for i in test_ids)
print(f"DONE | test lines {len(tp)} | total elapsed {elapsed_h():.2f} h (budget {BUDGET_H} h)", flush=True)
""")

    nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
    for c in CELLS:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "cell", "exec")
    return nb


for v in TTA_VARIANTS:
    nb = build_variant(v)
    d = ROOT / "notebooks" / v["folder"]; d.mkdir(parents=True, exist_ok=True)
    (d / f"{v['folder']}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {"id": f"modestesavadogomaths/{v['slug']}", "title": v["title"], "code_file": f"{v['folder']}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": ["modestesavadogomaths/barbados-htr-data"],
            "competition_sources": [], "kernel_sources": [v["source"]], "machine_shape": "NvidiaTeslaT4"}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", d)

# CPU smoke variant reuses variant 0's cells (jitter/seed don't matter for a code-path smoke test) with SMOKE=1 injected
smoke_nb = json.loads(json.dumps(build_variant(TTA_VARIANTS[0])))
smoke_nb["cells"].insert(0, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": ['import os\n', 'os.environ["BARBADOS_SMOKE"] = "1"\n']})
d = ROOT / "notebooks" / "florence2_tta_smoke"; d.mkdir(parents=True, exist_ok=True)
(d / "florence2_tta_smoke.ipynb").write_text(json.dumps(smoke_nb, indent=1), encoding="utf-8")
meta = {"id": "modestesavadogomaths/barbados-florence-2-tta-smoke-cpu", "title": "Barbados Florence-2 tta smoke cpu", "code_file": "florence2_tta_smoke.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": True,
        "dataset_sources": ["modestesavadogomaths/barbados-htr-data"], "competition_sources": [], "kernel_sources": []}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", d)
