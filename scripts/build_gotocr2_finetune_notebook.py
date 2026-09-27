"""Kaggle notebook: LoRA fine-tune of GOT-OCR2.0 (Apache-2.0, stepfun-ai/GOT-OCR-2.0-hf, native `transformers` support) as a SECOND independent
autoregressive line reader, alongside the Florence-2 fine-tune (see scripts/build_florence2_finetune_notebook.py). Same line-folding trick
(scripts/florence_fold.py) at 1024x1024 (this model's native square resolution, vs Florence-2's 768x768) since GOT-OCR2.0 is also square-input.

Architecture: `GotOcr2ForConditionalGeneration` = a vision tower (~97M) + a Qwen2 language model backbone (~464M, chat-template SFT
"<|im_start|>system ... <|im_start|>user <img>...</img> OCR: <|im_end|><|im_start|>assistant TARGET<|im_end|>"), LoRA on q/k/v/o_proj,
gate/up/down_proj (LM) and qkv/proj/lin1/lin2 (vision tower); labels mask everything except the assistant's completion.

Design decisions mirror the Florence-2 notebook (STRATEGY.md 2026-09-27): epoch count from measured throughput, epoch-1 gate at quick-val CER <= 0.30,
time guards (train end 2.75h, hard exit 3.40h, budget 3.5h), fp32 weights + fp16 autocast (T4 has no bf16 hardware), adaptive micro-batch on OOM,
`pip uninstall torchao` before peft import (see build_florence2_finetune_notebook.py comment; same Kaggle-image issue applies to any peft LoRA run).
Smoke mode (BARBADOS_SMOKE=1) = CPU dry run of the full code path with tiny data.
Outputs: val_preds.csv (475 val lines), test_preds.csv (1374), best/last adapters, run_config.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from frozen_val_ids import FROZEN_VAL_IDS  # noqa: E402

FOLD_SRC = (ROOT / "scripts" / "florence_fold.py").read_text(encoding="utf-8")
CONST = {"@@FROZEN@@": repr(sorted(FROZEN_VAL_IDS)), "@@FOLD@@": FOLD_SRC}
CELLS = []


def code(src):
    for k, v in CONST.items():
        src = src.replace(k, v)
    assert "@@" not in src, "unreplaced placeholder"
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


def md(src):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


md("""
# GOT-OCR2.0 LoRA fine-tune (line folding, 1024x1024) -- 3.5 h GPU budget, epoch-1 gate
Second independent reader alongside Florence-2 (florence2_ft). Attach dataset `barbados-htr-data`; internet ON.
""")

code(r"""
import os, sys, subprocess, json, time, shutil, csv, io, math, random, threading, zipfile
from pathlib import Path
T_START = time.time()
def elapsed_h(): return (time.time() - T_START) / 3600
SMOKE = bool(os.environ.get("BARBADOS_SMOKE"))
BUDGET_H, HARD_EXIT_H, TRAIN_END_H, INFER_LATEST_H = 3.5, 3.40, 2.75, 3.05
GATE_CER, GATE_LINES = 0.30, 120
LR, WD, WARMUP, EFF_BATCH, LORA_R, LORA_ALPHA = 2e-4, 0.01, 15, 16, 32, 64
FOLD_SIZE = 1024      # GOT-OCR2.0's native square input (Florence-2 uses 768)
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working")); OUT.mkdir(parents=True, exist_ok=True)
def _watchdog():
    while True:
        time.sleep(20)
        if elapsed_h() > HARD_EXIT_H and not SMOKE:
            print(f"WATCHDOG: {elapsed_h():.2f} h -- hard limit, exiting to protect the {BUDGET_H} h GPU budget", flush=True); os._exit(0)
threading.Thread(target=_watchdog, daemon=True).start()
print("SMOKE (CPU)" if SMOKE else "KAGGLE RUN", flush=True)
if not SMOKE:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip(), "NO GPU visible -- refusing to run"
    print("GPU:", r.stdout.strip(), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.17.0", "peft==0.20.0", "accelerate"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)   # same Kaggle-image issue as the Florence-2
# notebook: peft 0.20's LoRA dispatch raises ImportError just checking torchao's version -- affects the Kaggle CPU smoke kernel too, not just GPU
import torch, numpy as np
from PIL import Image
import transformers, peft
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, "| peft", peft.__version__, flush=True)
if not SMOKE:
    assert torch.cuda.is_available(), "torch cannot see the GPU -- stopping before any training"
from transformers import GotOcr2ForConditionalGeneration, AutoProcessor
DEV = "cuda" if torch.cuda.is_available() else "cpu"      # SMOKE only shrinks data/epochs -- if a GPU is available (e.g. a GPU smoke kernel), use it
AMP = DEV == "cuda"
random.seed(42); np.random.seed(42); torch.manual_seed(42)
MODEL_ID = "stepfun-ai/GOT-OCR-2.0-hf"
""")

md("## Line folding (scripts/florence_fold.py, embedded verbatim; used here at 1024x1024)")

code(r"""
@@FOLD@@
""")

md("## Data: frozen split")

code(r"""
FROZEN_VAL_IDS = set(@@FROZEN@@)
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}
DATA_DIR = next(root for root, dirs, files in os.walk(os.environ.get("DATA_ROOT", "/kaggle/input")) if "Train.csv" in files)
IMAGE_DIR = f"{DATA_DIR}/images"
rows = [(r["ID"], r["Target"]) for r in csv.DictReader(open(f"{DATA_DIR}/Train.csv", encoding="utf-8-sig"))]
train_rows = [(i, t) for i, t in rows if i not in BAD_IDS and i not in FROZEN_VAL_IDS]
val_rows = [(i, t) for i, t in rows if i not in BAD_IDS and i in FROZEN_VAL_IDS]
print("train", len(train_rows), "| val", len(val_rows), flush=True)
if not SMOKE:
    assert len(train_rows) == 3621 and len(val_rows) == 475, (len(train_rows), len(val_rows))
assert not ({i for i, _ in train_rows} & {i for i, _ in val_rows})
assert all(t.strip() and "\n" not in t for _, t in train_rows + val_rows)
test_ids = [r["ID"] for r in csv.DictReader(open(f"{DATA_DIR}/Test.csv", encoding="utf-8-sig"))]
val_rows = sorted(val_rows)
QUICK = val_rows[:GATE_LINES]
if SMOKE:
    train_rows, val_rows, QUICK, test_ids = train_rows[:16], val_rows[:8], val_rows[:8], test_ids[:4]
print("quick-val lines:", len(QUICK), "| test lines:", len(test_ids), flush=True)
""")

md("## Model, dataset, training / decoding helpers (chat-template label masking)")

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

IM_END_ID = None      # set once in build(); this checkpoint has NO jinja chat_template, only its processor's own hardcoded prompt convention

class Lines(torch.utils.data.Dataset):
    def __init__(self, ids_texts, proc, train):
        self.items, self.proc, self.train = ids_texts, proc, train
    def __len__(self): return len(self.items)
    def __getitem__(self, k):
        i, t = self.items[k]
        rng = np.random.default_rng() if self.train else None
        im = Image.open(f"{IMAGE_DIR}/{i}.jpg").convert("RGB")
        if self.train:
            from PIL import ImageEnhance
            im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.8, 1.25)); im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.85, 1.15))
        canvas, K = fold_line(im, size=FOLD_SIZE, jitter=0.02 if self.train else 0.0, rng=rng)
        # let the processor build its OWN default prompt (system + <img>...pad tokens...</img> + " OCR: " + assistant-turn opener) -- this is the
        # convention this checkpoint actually uses (no jinja chat_template registered), and it guarantees the <imgpad> count matches pixel_values.
        enc = self.proc(images=[canvas], return_tensors="pt")
        px = enc.pixel_values[0]; prompt_ids = enc.input_ids[0].tolist()
        if t is None:
            return i, px, prompt_ids, None
        target_ids = self.proc.tokenizer(t, add_special_tokens=False).input_ids + [IM_END_ID]
        full_ids = (prompt_ids + target_ids)[:len(prompt_ids) + 96]
        return i, px, full_ids, len(prompt_ids)

def make_loader(items, proc, train, bs, shuffle):
    def collate(batch):
        ids = [b[0] for b in batch]; px = torch.stack([b[1] for b in batch])
        L = max(len(b[2]) for b in batch)
        inp = torch.full((len(batch), L), proc.tokenizer.pad_token_id or 0, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        for r, b in enumerate(batch):
            ids_, n_prompt = b[2], b[3]; inp[r, :len(ids_)] = torch.tensor(ids_); att[r, :len(ids_)] = 1
            if n_prompt is not None: lab[r, n_prompt:len(ids_)] = torch.tensor(ids_[n_prompt:])
        return ids, px, inp, att, lab
    return torch.utils.data.DataLoader(Lines(items, proc, train), batch_size=bs, shuffle=shuffle, drop_last=train, collate_fn=collate,
                                       num_workers=0 if SMOKE else 3, persistent_workers=False)

def build(model_id):
    global IM_END_ID
    proc = AutoProcessor.from_pretrained(model_id)
    IM_END_ID = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
    model = GotOcr2ForConditionalGeneration.from_pretrained(model_id, dtype=torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    names = sorted({n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in
                    {"qkv", "proj", "lin1", "lin2", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
                    and "lm_head" not in n})
    assert len(names) > 50, f"LoRA target search found only {len(names)} linears"
    model = peft.get_peft_model(model, peft.LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, target_modules=names, bias="none"))
    model.to(DEV); model.print_trainable_parameters()
    return proc, model

_decode_mb = [4]      # adaptive micro-batch for generate(): GOT-OCR2.0's SAM-style windowed attention at 1024x1024 is memory-hungry
                      # (observed: 8 lines x beam1 wanted 6.4GB on CPU) -- shrinks on OOM and stays shrunk for the rest of the run.
@torch.no_grad()
def decode(model, proc, items, beams, bs=16, tag=None, out_csv=None):
    model.eval(); preds = {}; t0 = time.time()
    for n, (ids, px, inp, att, _) in enumerate(make_loader([(i, None) for i in items], proc, False, bs, False)):
        a = 0
        while a < len(ids):
            mb = min(_decode_mb[0], len(ids) - a)
            try:
                with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                    gen = model.generate(input_ids=inp[a:a + mb].to(DEV), attention_mask=att[a:a + mb].to(DEV), pixel_values=px[a:a + mb].to(DEV),
                                          num_beams=beams, max_new_tokens=200, do_sample=False)
            except RuntimeError as e:      # torch.cuda.OutOfMemoryError IS a RuntimeError; CPU's "not enough memory" is a plain one too
                if _decode_mb[0] <= 1 or "memory" not in str(e).lower(): raise
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                _decode_mb[0] = max(1, _decode_mb[0] // 2); print(f"  decode OOM -> micro-batch {_decode_mb[0]}", flush=True); continue
            new_tokens = gen[:, inp[a:a + mb].shape[1]:]
            for i, s in zip(ids[a:a + mb], proc.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)): preds[i] = " ".join(s.split())
            a += mb
        if tag and (n + 1) % 10 == 0:
            print(f"  {tag}: {len(preds)}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
            if out_csv: pd_write(out_csv, preds)
    if out_csv: pd_write(out_csv, preds)
    return preds
def pd_write(path, preds):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["ID", "Target"]); [w.writerow([i, s]) for i, s in preds.items()]
""")

md("## Training (epoch count from measured throughput; epoch-1 gate)")

code(r"""
RUN = {"lr": LR, "wd": WD, "warmup": WARMUP, "eff_batch": EFF_BATCH, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "gate_cer": GATE_CER, "epochs": [],
       "budget_h": BUDGET_H, "train_end_h": TRAIN_END_H, "smoke": SMOKE, "model": MODEL_ID, "fold_size": FOLD_SIZE,
       "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}}
def save_run(): json.dump(RUN, open(OUT / "run_config.json", "w"), indent=1)

proc, model = build(MODEL_ID)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD); scaler = torch.amp.GradScaler("cuda", enabled=AMP)
train_items = list(train_rows); spe = len(train_items) // EFF_BATCH; mb = 8 if not SMOKE else int(os.environ.get("SMOKE_MB", 4))
total_steps = None; E = None; step = 0; t_mark = None; best = 9.9; stop = False
if SMOKE: E = int(os.environ.get("SMOKE_EPOCHS", 2)); total_steps = E * spe
lr_at = lambda s: LR * (s + 1) / WARMUP if s < WARMUP else LR * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - WARMUP) / max(1, total_steps - WARMUP))))
ep = 0
while not stop and (E is None or ep < E):
    ep += 1; model.train(); run_loss = []; t_ep = time.time()
    for ids, px, inp, att, lab in make_loader(train_items, proc, True, EFF_BATCH, True):
        if elapsed_h() > TRAIN_END_H: print("train window over -- stopping", flush=True); stop = True; break
        for g in opt.param_groups: g["lr"] = lr_at(step)
        while True:
            try:
                opt.zero_grad(set_to_none=True); tot = 0.0
                for a in range(0, len(ids), mb):
                    n = px[a:a + mb].shape[0]
                    with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                        loss = model(input_ids=inp[a:a + mb].to(DEV), attention_mask=att[a:a + mb].to(DEV), pixel_values=px[a:a + mb].to(DEV),
                                     labels=lab[a:a + mb].to(DEV)).loss * (n / len(ids))
                    scaler.scale(loss).backward(); tot += float(loss)
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); assert mb > 1, "OOM even at micro-batch 1"; mb //= 2; print("OOM -> micro-batch", mb, flush=True)
        assert math.isfinite(tot), f"non-finite loss at step {step}: {tot}"
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); run_loss.append(tot); step += 1
        if step % 20 == 0 or step == 1: print(f"ep {ep} step {step} loss {np.mean(run_loss[-20:]):.4f} lr {lr_at(step):.2e} mb {mb} | {elapsed_h():.2f} h", flush=True)
        if step == 5: t_mark = time.time()
        if step == WARMUP and E is None:
            sps = (time.time() - t_mark) / (WARMUP - 5); epoch_t = spe * sps + (60 if not SMOKE else 0) + 60
            E = int((TRAIN_END_H - elapsed_h()) * 3600 // epoch_t); print(f"measured {sps:.2f} s/step -> ~{epoch_t / 60:.1f} min/epoch -> {E} epochs fit", flush=True)
            E = max(1, min(E, 15)); total_steps = E * spe; RUN.update(epochs_planned=E, sec_per_step=sps, steps_per_epoch=spe)
    preds = decode(model, proc, [i for i, _ in QUICK], 1); refs = dict(QUICK); c = cer(preds, refs)
    RUN["epochs"].append({"epoch": ep, "train_loss": float(np.mean(run_loss)) if run_loss else None, "quick_val_cer": c, "elapsed_h": elapsed_h(), "min": (time.time() - t_ep) / 60})
    print(f"=== epoch {ep}: train loss {np.mean(run_loss):.4f} | quick-val greedy CER {c:.4f} ({len(QUICK)} lines) | {(time.time() - t_ep) / 60:.1f} min | total {elapsed_h():.2f} h", flush=True)
    for i in list(preds)[:3]: print("   ", repr(preds[i]), "<-", repr(refs[i]), flush=True)
    model.save_pretrained(OUT / "adapter_last")
    if c < best: best = c; model.save_pretrained(OUT / "adapter_best"); RUN["best_epoch"], RUN["best_quick_cer"] = ep, c
    save_run()
    if ep == 1 and not SMOKE and (E or 0) > 1 and c > GATE_CER:
        RUN["gate"] = f"FAILED: epoch-1 CER {c:.3f} > {GATE_CER}"; save_run(); print("GATE FAILED -- stopping before inference:", RUN["gate"], flush=True); result = None; break
    if ep == 1: RUN["gate"] = f"passed (CER {c:.3f})" if not SMOKE else f"smoke (CER {c:.3f}, not enforced)"
else:
    result = (proc, model)
if "result" not in dir(): result = (proc, model)
""")

md("## Inference: best adapter, beam 3, frozen val (475) then test (1374)")

code(r"""
if result is None:
    print("no inference: gate failed. Total elapsed %.2f h" % elapsed_h())
else:
    proc, model = result
    assert elapsed_h() < INFER_LATEST_H or SMOKE, "no time left for inference"
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    sd = load_file(str(OUT / "adapter_best" / "adapter_model.safetensors")); print("load best adapter:", set_peft_model_state_dict(model, sd).unexpected_keys[:3], flush=True)
    refs = dict(val_rows)
    vp = decode(model, proc, [i for i, _ in val_rows], 3, tag="val", out_csv=OUT / "val_preds.csv")
    print(f"VAL beam3: CER {cer(vp, refs):.4f} | public-form score {score_public(vp, refs):.5f} ({len(vp)} lines) | {elapsed_h():.2f} h", flush=True)
    RUN["val_cer_beam3"], RUN["val_score_beam3"] = cer(vp, refs), score_public(vp, refs); save_run()
    tp = decode(model, proc, test_ids, 3, tag="test", out_csv=OUT / "test_preds.csv")
    assert len(tp) == len(test_ids) and all(i in tp for i in test_ids)
    RUN["done"] = True; RUN["total_h"] = elapsed_h(); save_run()
    print(f"DONE | test lines {len(tp)} | total elapsed {elapsed_h():.2f} h (budget {BUDGET_H} h)", flush=True)
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
for c in CELLS:
    if c["cell_type"] == "code":
        compile("".join(c["source"]), "cell", "exec")
smoke_nb = json.loads(json.dumps(nb))
smoke_nb["cells"].insert(0, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": ['import os\n', 'os.environ["BARBADOS_SMOKE"] = "1"\n']})
for slug, folder, n, gpu, title in (("barbados-gotocr2-lora-line-fold", "gotocr2_ft", nb, True, "Barbados Gotocr2 LoRA line fold"),
                                    ("barbados-gotocr2-smoke-cpu", "gotocr2_smoke", smoke_nb, False, "Barbados Gotocr2 smoke cpu"),
                                    ("barbados-gotocr2-smoke-gpu", "gotocr2_smoke_gpu", smoke_nb, True, "Barbados Gotocr2 smoke gpu")):
    d = ROOT / "notebooks" / folder; d.mkdir(parents=True, exist_ok=True)
    (d / f"{folder}.ipynb").write_text(json.dumps(n, indent=1), encoding="utf-8")
    meta = {"id": f"modestesavadogomaths/{slug}", "title": title, "code_file": f"{folder}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": gpu, "enable_internet": True, "dataset_sources": ["modestesavadogomaths/barbados-htr-data"], "competition_sources": [], "kernel_sources": []}
    if gpu: meta["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", d)
