"""Kaggle notebook: LoRA fine-tune of InternVL3.5-2B (OpenGVLab, Apache-2.0) as another INDEPENDENT autoregressive line reader for the reranker.
Zero-shot probe (STRATEGY.md 2026-10-01) found it the BEST of all VLM candidates probed this project: mean normalized char distance 0.3996 over
10 lines (0.337 excluding one degenerate-decode outlier), clearly ahead of Phi-3.5-vision (0.5027) and Moondream2 (0.5538). Also the first candidate
loaded through NATIVE `transformers` integration (`InternVLForConditionalGeneration` / `AutoModelForImageTextToText`, the "-HF" checkpoints) rather
than `trust_remote_code` custom modeling code -- this directly avoids the entire fragility class that caused repeated Phi-3.5-vision crashes this
session (DynamicCache incompatibility, CUDA asserts from modified logits processors).

Design (closely follows the proven Florence-2 recipe, scripts/build_florence2_finetune_notebook.py):
  * Input: line-folded 1024x1024 canvas (scripts/florence_fold.py), default InternVL dynamic tiling (no extra kwargs -- matches what the zero-shot
    probe already validated).
  * Prompt: chat template `<|im_start|>user\n<IMG_CONTEXT>\n{instruction}<|im_end|>\n<|im_start|>assistant\n`, target = the raw line text. Labels
    built the two-stage way (processor tokenizes prompt+image to get the correctly-expanded `<IMG_CONTEXT>` placeholder tokens, matching the
    actual tile count for that image, then target tokens from a plain tokenizer call are appended and only those are unmasked).
  * LoRA r=32 (alpha 64) on every attention/MLP/projector Linear (confirmed via a safe meta-device inspection: down_proj/fc1/fc2/gate_proj/k_proj/
    linear_1/linear_2/o_proj/projection_layer/q_proj/up_proj/v_proj; lm_head excluded), 2037M total params.
  * Base weights fp32 + fp16 autocast + GradScaler (Florence-2's robust recipe, NOT the fp16-base compromise Phi-3.5-vision needed -- this model
    is small enough, 2B vs 4.1B, that fp32 weights (8.1GB) fit comfortably in 16GB alongside gradients/activations/optimizer state).
  * Effective batch 16 (adaptive micro-batch on OOM, starting at 4), lr 2e-4 (15 warmup steps, cosine to 1% at the last step), wd 0.01, clip 1.0,
    gradient checkpointing.
  * No large/base model switch -- InternVL3.5-2B-HF is the only size targeted; epoch count is chosen from measured throughput, same as Florence-2.
  * GATE: after epoch 1 the greedy CER on a 120-line quick-val must be <= 0.30, otherwise the run stops BEFORE spending GPU time on inference.
  * Degenerate-decode safety (lesson from Phi-3.5-vision, STRATEGY.md 2026-10-01): do NOT add no_repeat_ngram_size or repetition_penalty to
    generate() -- untested on this model's custom generation path and a known crash risk on a different VLM this session. Any rare degenerate
    repeated-token output is instead sanitized POST-HOC, locally, no GPU needed (scripts/sanitize_degenerate_preds.py), AFTER this notebook runs.
  * Time: watchdog hard exit 3.40 h, training must end by 2.75 h, inference latest start 3.05 h (measured from the first cell). Budget 3.5 h.
  * Outputs: val_preds.csv (frozen 475 val lines), test_preds.csv (1374), best/last adapters, run_config.json (all hyper-parameters, per-epoch metrics).
Smoke mode (first cell sets BARBADOS_SMOKE=1; tiny data, real GPU) = dry run of every code path on Kaggle GPU before the full budget run.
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
# InternVL3.5-2B LoRA fine-tune (line folding) -- 3.5 h GPU budget, epoch-1 gate
Attach dataset `barbados-htr-data`; internet ON (pip, Hugging Face download of the Apache-2.0-licensed weights). Zero-shot: 0.3996 mean normalized
char distance (0.337 excluding one degenerate-decode outlier), BEST of all VLM candidates probed this project (STRATEGY.md 2026-10-01).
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
MODEL_ID = "OpenGVLab/InternVL3_5-2B-HF"
PROMPT_TEXT = "Transcribe the handwritten text in this image exactly as written, in reading order. Only output the transcription, nothing else."
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working")); OUT.mkdir(parents=True, exist_ok=True)
def _watchdog():
    while True:
        time.sleep(20)
        if elapsed_h() > HARD_EXIT_H and not SMOKE:
            print(f"WATCHDOG: {elapsed_h():.2f} h -- hard limit, exiting to protect the {BUDGET_H} h GPU budget", flush=True); os._exit(0)
threading.Thread(target=_watchdog, daemon=True).start()
print("SMOKE" if SMOKE else "KAGGLE RUN", flush=True)
r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
assert r.returncode == 0 and r.stdout.strip(), "NO GPU visible -- refusing to run"
print("GPU:", r.stdout.strip(), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "accelerate"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)   # same Kaggle-image guard as the Florence-2 notebook
import torch, numpy as np
from PIL import Image
import transformers, peft
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, "| peft", peft.__version__, flush=True)
assert torch.cuda.is_available(), "torch cannot see the GPU -- stopping before any training"
from transformers import AutoModelForImageTextToText, AutoProcessor
DEV = "cuda"
AMP = True
random.seed(42); np.random.seed(42); torch.manual_seed(42)
""")

md("## Line folding (scripts/florence_fold.py, embedded verbatim)")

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

TRAIN_ON_VAL = bool(os.environ.get("TRAIN_ON_VAL"))
HOLDOUT_N = 60
if TRAIN_ON_VAL:
    _rng = random.Random(42); _shuf = list(val_rows); _rng.shuffle(_shuf)
    HOLDOUT, FOLD_IN = _shuf[:HOLDOUT_N], _shuf[HOLDOUT_N:]
    train_rows = train_rows + FOLD_IN
    QUICK = HOLDOUT
    print(f"TRAIN_ON_VAL: folded {len(FOLD_IN)} val lines into training ({len(train_rows)} total) | fresh holdout for monitoring only: {len(HOLDOUT)}", flush=True)
if SMOKE:
    train_rows, val_rows, QUICK, test_ids = train_rows[:16], val_rows[:8], val_rows[:8], test_ids[:4]
print("quick-val lines:", len(QUICK), "| test lines:", len(test_ids), flush=True)

# ---- resume detection: a previous run's adapter (attached as a Kaggle dataset or kernel_source), or none for a fresh start ----
if os.environ.get("RESUME_DIR"):
    _cands = [Path(os.environ["RESUME_DIR"])]
else:
    _cands = [Path(r) for r, d, f in os.walk(os.environ.get("DATA_ROOT", "/kaggle/input"))
              if "adapter_model.safetensors" in f and (Path(r).parent / "run_config.json").exists()]
    _cands.sort(key=lambda p: p.name != "adapter_best")   # prefer adapter_best over adapter_last if both attached
RESUME_DIR = _cands[0] if _cands else None
if RESUME_DIR:
    _prev_cfg = json.load(open(RESUME_DIR.parent / "run_config.json"))
    EPOCHS_DONE_PRIOR = _prev_cfg.get("epochs_done", len(_prev_cfg.get("epochs", [])))
    print(f"RESUME: found adapter at {RESUME_DIR} ({EPOCHS_DONE_PRIOR} epochs done) -- continuing training", flush=True)
else:
    EPOCHS_DONE_PRIOR = 0
    print("FRESH start: no previous adapter found under", os.environ.get("DATA_ROOT", "/kaggle/input"), flush=True)
""")

md("## Model, dataset, training / decoding helpers")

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

MSGS = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT_TEXT}]}]

class Lines(torch.utils.data.Dataset):
    def __init__(self, ids_texts, proc, train):
        self.items, self.proc, self.train = ids_texts, proc, train
        self.prompt_text = proc.apply_chat_template(MSGS, tokenize=False, add_generation_prompt=True)
    def __len__(self): return len(self.items)
    def __getitem__(self, k):
        i, t = self.items[k]
        rng = np.random.default_rng() if self.train else None
        im = Image.open(f"{IMAGE_DIR}/{i}.jpg").convert("RGB")
        if self.train:
            from PIL import ImageEnhance
            im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.8, 1.25)); im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.85, 1.15))
        # TRAIN uses a SMALL canvas (448 -> InternVL's dynamic tiling picks exactly 1 tile, 268 prompt tokens) purely for speed: at 1024 (10 tiles,
        # 2572 tokens) training measured 100.82 s/step -> ~380 min/epoch, "0 epochs fit" even in the 3.5h budget, with forced micro-batch=1 from
        # OOM. VAL/TEST decode keeps the full 1024 canvas (validated quality in the zero-shot probe; decode has no backward pass / gradient
        # checkpointing overhead, so the larger canvas is affordable there even though it is not for training).
        canvas, K = fold_line(im, size=448 if self.train else 1024, jitter=0.02 if self.train else 0.0, rng=rng)
        enc = self.proc(text=self.prompt_text, images=[canvas], return_tensors="pt")
        prompt_ids = enc["input_ids"][0]
        px = enc["pixel_values"]   # (num_tiles, C, H, W) -- InternVL's dynamic tiling, NOT [0]-indexed (that silently drops all but one tile,
        # the exact bug that crashed the smoke test: "Image features and image tokens do not match, tokens: 5120, features: 512" -- the text
        # placeholder count correctly reflected all 10 tiles, but only 1 tile's pixels were kept)
        if t is None:
            return i, prompt_ids, px, None
        tgt_ids = self.proc.tokenizer(t + self.proc.tokenizer.eos_token, add_special_tokens=False).input_ids[:256]
        input_ids = torch.cat([prompt_ids, torch.tensor(tgt_ids, dtype=torch.long)])
        labels = torch.cat([torch.full_like(prompt_ids, -100), torch.tensor(tgt_ids, dtype=torch.long)])
        return i, input_ids, px, labels

def make_loader(items, proc, train, bs, shuffle):
    def collate(batch):
        ids = [b[0] for b in batch]
        px = torch.cat([b[2] for b in batch], dim=0)   # CONCAT across the batch (not stack): each sample may contribute a different number of
        # tiles, so pixel_values must be a single flat (total_tiles_in_batch, C, H, W) tensor -- matches each row's own placeholder count in
        # input_ids, which is how the model's get_placeholder_mask splits the flat tiles back out per sample
        if batch[0][3] is None:      # inference: left-pad the prompt so generation starts aligned
            L = max(b[1].shape[0] for b in batch)
            inp = torch.full((len(batch), L), proc.tokenizer.pad_token_id, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
            for r, b in enumerate(batch):
                n = b[1].shape[0]; inp[r, L - n:] = b[1]; att[r, L - n:] = 1
            return ids, inp, att, px, None
        L = max(b[1].shape[0] for b in batch)
        inp = torch.full((len(batch), L), proc.tokenizer.pad_token_id, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        for r, b in enumerate(batch):
            n = b[1].shape[0]; inp[r, :n] = b[1]; att[r, :n] = 1; lab[r, :n] = b[3]
        return ids, inp, att, px, lab
    return torch.utils.data.DataLoader(Lines(items, proc, train), batch_size=bs, shuffle=shuffle, drop_last=train, collate_fn=collate,
                                       num_workers=0 if SMOKE else 2, persistent_workers=False)

def build(resume_adapter_dir=None):
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    if proc.tokenizer.pad_token_id is None: proc.tokenizer.pad_token = proc.tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.float16)   # fp16 weights, NOT fp32+autocast: 10 tiles/line
    # (1024x1024 folded canvas) means a long sequence (2572+ tokens) whose logits/loss computation OOM'd even at micro-batch 1 with fp32 weights
    # on a 16GB T4 (confirmed live) -- fp16 base weights (Phi-3.5-vision's approach) halves static memory and freed enough headroom
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    names = sorted({n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in
                    {"down_proj", "fc1", "fc2", "gate_proj", "k_proj", "linear_1", "linear_2", "o_proj", "projection_layer", "q_proj", "up_proj", "v_proj"}})
    assert len(names) > 50, f"LoRA target search found only {len(names)} linears"
    model = peft.get_peft_model(model, peft.LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, target_modules=names, bias="none"))
    if resume_adapter_dir is not None:
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        sd = load_file(str(Path(resume_adapter_dir) / "adapter_model.safetensors"))
        print("resume: loading adapter from", resume_adapter_dir, "->", set_peft_model_state_dict(model, sd).unexpected_keys[:3], flush=True)
    model.to(DEV); model.print_trainable_parameters()
    return proc, model

@torch.no_grad()
def decode(model, proc, items, bs=4, tag=None, out_csv=None):
    model.eval(); preds = {}; t0 = time.time()
    for n, (ids, inp, att, px, _) in enumerate(make_loader([(i, None) for i in items], proc, False, bs, False)):
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            gen = model.generate(input_ids=inp.to(DEV), attention_mask=att.to(DEV), pixel_values=px.to(DEV),
                                  max_new_tokens=200, do_sample=False)
            # NOTE: no no_repeat_ngram_size / repetition_penalty -- untested on this model, crash risk seen on a different VLM this session.
            # Rare degenerate repeated-token outputs are sanitized POST-HOC instead (scripts/sanitize_degenerate_preds.py), no GPU needed.
        gen = gen[:, inp.shape[1]:]
        for i, s in zip(ids, proc.batch_decode(gen, skip_special_tokens=True)): preds[i] = " ".join(s.split())
        if tag and (n + 1) % 20 == 0:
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
RUN = {"model": MODEL_ID, "lr": LR, "wd": WD, "warmup": WARMUP, "eff_batch": EFF_BATCH, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
       "gate_cer": GATE_CER, "epochs": [], "budget_h": BUDGET_H, "train_end_h": TRAIN_END_H, "smoke": SMOKE, "train_on_val": TRAIN_ON_VAL,
       "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}}
def save_run(): json.dump(RUN, open(OUT / "run_config.json", "w"), indent=1)

def train(resume_dir=None, epochs_done_prior=0):
    proc, model = build(resume_adapter_dir=resume_dir)
    run_lr = (LR / 4 if TRAIN_ON_VAL else LR / 2) if resume_dir else LR
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=run_lr, weight_decay=WD); scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    train_items = list(train_rows); spe = len(train_items) // EFF_BATCH; mb = 8 if not SMOKE else int(os.environ.get("SMOKE_MB", 1)); total_steps = None; E = None
    RUN.update(steps_per_epoch=spe, resumed_from=str(resume_dir) if resume_dir else None, epochs_done_prior=epochs_done_prior)
    step = 0; t_mark = None; best = 9.9; stop = False
    if SMOKE: E = int(os.environ.get("SMOKE_EPOCHS", 2)); total_steps = max(1, E * spe)
    lr_at = lambda s: run_lr * (s + 1) / WARMUP if s < WARMUP else run_lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - WARMUP) / max(1, total_steps - WARMUP))))
    ep = 0
    while not stop and (E is None or ep < E):
        ep += 1; model.train(); run_loss = []; t_ep = time.time()
        for ids, inp, att, px, lab in make_loader(train_items, proc, True, EFF_BATCH, True):
            if elapsed_h() > TRAIN_END_H: print("train window over -- stopping", flush=True); stop = True; break
            for g in opt.param_groups: g["lr"] = lr_at(step)
            # px is CONCATENATED across the batch (total_tiles, C, H, W), not one row per sample -- every line uses the SAME 1024x1024 folded
            # canvas, so InternVL's dynamic tiling gives every sample the SAME tile count; slice px in matching tile-sized chunks, not by row
            assert px.shape[0] % len(ids) == 0, f"uneven tile count across batch: {px.shape[0]} tiles / {len(ids)} samples"
            tiles_per_sample = px.shape[0] // len(ids)
            while True:
                try:
                    opt.zero_grad(set_to_none=True); tot = 0.0
                    for a in range(0, len(ids), mb):
                        n = inp[a:a + mb].shape[0]
                        px_slice = px[a * tiles_per_sample:(a + mb) * tiles_per_sample]
                        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                            loss = model(input_ids=inp[a:a + mb].to(DEV), attention_mask=att[a:a + mb].to(DEV), pixel_values=px_slice.to(DEV),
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
                sps = (time.time() - t_mark) / (WARMUP - 5); epoch_t = spe * sps + 60
                E = int((TRAIN_END_H - elapsed_h()) * 3600 // epoch_t); print(f"measured {sps:.2f} s/step -> ~{epoch_t / 60:.1f} min/epoch -> {E} epochs fit", flush=True)
                E = max(1, min(E, 2 if TRAIN_ON_VAL else 15)); total_steps = E * spe; RUN.update(epochs_planned=E, sec_per_step=sps)
        preds = decode(model, proc, [i for i, _ in QUICK], tag="quickval"); refs = dict(QUICK); c = cer(preds, refs)
        RUN["epochs"].append({"epoch": epochs_done_prior + ep, "train_loss": float(np.mean(run_loss)) if run_loss else None, "quick_val_cer": c, "elapsed_h": elapsed_h(), "min": (time.time() - t_ep) / 60})
        print(f"=== epoch {epochs_done_prior + ep} (run epoch {ep}): train loss {np.mean(run_loss):.4f} | quick-val greedy CER {c:.4f} ({len(QUICK)} lines) | {(time.time() - t_ep) / 60:.1f} min | total {elapsed_h():.2f} h", flush=True)
        for i in list(preds)[:3]: print("   ", repr(preds[i]), "<-", repr(refs[i]), flush=True)
        model.save_pretrained(OUT / "adapter_last")
        if c < best: best = c; model.save_pretrained(OUT / "adapter_best"); RUN["best_epoch"], RUN["best_quick_cer"] = epochs_done_prior + ep, c
        RUN["epochs_done"] = epochs_done_prior + ep; save_run()
        if ep == 1 and not SMOKE and not resume_dir and (E or 0) > 1 and c > GATE_CER:
            RUN["gate"] = f"FAILED: epoch-1 CER {c:.3f} > {GATE_CER}"; save_run(); print("GATE FAILED -- stopping before inference:", RUN["gate"], flush=True); return None
        if ep == 1: RUN["gate"] = (f"passed (CER {c:.3f})" if not SMOKE else f"smoke (CER {c:.3f}, not enforced)") if not resume_dir else f"n/a (resumed run, CER {c:.3f})"
    return proc, model

result = train(resume_dir=RESUME_DIR, epochs_done_prior=EPOCHS_DONE_PRIOR)
""")

md("## Inference: best adapter, frozen val (475) then test (1374)")

code(r"""
if result is None:
    print("no inference: gate failed. Total elapsed %.2f h" % elapsed_h())
else:
    proc, model = result
    assert elapsed_h() < INFER_LATEST_H or SMOKE, "no time left for inference"
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    sd = load_file(str(OUT / "adapter_best" / "adapter_model.safetensors")); print("load best adapter:", set_peft_model_state_dict(model, sd).unexpected_keys[:3], flush=True)
    if TRAIN_ON_VAL:
        refs = dict(HOLDOUT)
        hp = decode(model, proc, [i for i, _ in HOLDOUT], tag="holdout", out_csv=OUT / "held_out_preds.csv")
        print(f"FRESH HOLDOUT ({len(HOLDOUT)} lines, NEVER trained on): CER {cer(hp, refs):.4f} | public-form score {score_public(hp, refs):.5f} | {elapsed_h():.2f} h", flush=True)
        RUN["holdout_cer"], RUN["holdout_score"] = cer(hp, refs), score_public(hp, refs)
        RUN["val_preds_leaked"] = "TRAIN_ON_VAL run: val_preds.csv intentionally NOT written (would be leaked). Reuse an earlier honest run's val_preds.csv for reranker training."
        save_run()
    else:
        refs = dict(val_rows)
        vp = decode(model, proc, [i for i, _ in val_rows], tag="val", out_csv=OUT / "val_preds.csv")
        print(f"VAL: CER {cer(vp, refs):.4f} | public-form score {score_public(vp, refs):.5f} ({len(vp)} lines) | {elapsed_h():.2f} h", flush=True)
        RUN["val_cer"], RUN["val_score"] = cer(vp, refs), score_public(vp, refs); save_run()
    tp = decode(model, proc, test_ids, tag="test", out_csv=OUT / "test_preds.csv")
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
for slug, folder, n, sources in (
        ("barbados-internvl35-lora-line-fold", "internvl35_ft", nb, []),
        ("barbados-internvl35-smoke-gpu", "internvl35_smoke", smoke_nb, []),
        ("barbados-internvl35-lora-line-fold-run-2", "internvl35_ft_r2", nb, ["modestesavadogomaths/barbados-internvl35-lora-line-fold"])):
    d = ROOT / "notebooks" / folder; d.mkdir(parents=True, exist_ok=True)
    (d / f"{folder}.ipynb").write_text(json.dumps(n, indent=1), encoding="utf-8")
    meta = {"id": f"modestesavadogomaths/{slug}", "title": slug.replace("-", " ").title(), "code_file": f"{folder}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": ["modestesavadogomaths/barbados-htr-data"], "competition_sources": [], "kernel_sources": sources, "machine_shape": "NvidiaTeslaT4"}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", d)
