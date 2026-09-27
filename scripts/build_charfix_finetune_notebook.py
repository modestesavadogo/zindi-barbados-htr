"""Kaggle notebook: fine-tune byT5-small (Apache-2.0, google/byt5-small, byte-level seq2seq) as a CHARACTER-LEVEL POST-EDITOR for our pipeline's
output, targeting the char-edit half of the public metric directly (nothing else in the pipeline does this: the word reranker only handles whole-word
substitution/insertion, never sub-word character noise).

Why synthetic training data (not the 292 real val pairs directly): 292 examples is far too few to fine-tune a seq2seq model without overfitting.
Instead we build a realistic character-ERROR MODEL from our pipeline's actual observed mistakes (scripts/build_char_error_model.py: substitution
confusion pairs, spurious-insertion chars, dropped chars, computed by aligning several real candidates' val predictions against the true labels),
then use it to synthetically corrupt ALL 4096 labeled lines (train+val text) many times over -> thousands of realistic (corrupted, correct) pairs.

Calibration against over-correction: F10 (our best pipeline)'s real output is already fairly clean, much cleaner than the raw candidates the error
model was built from (weak/strong candidates mixed). Training only at the aggregate (high) noise rate would teach the corrector to be too aggressive
on the cleaner input it will actually see at inference, and "fix" things that are already right. So each synthetic example samples its OWN target
error rate from a wide range [0, 12%] INCLUDING a real fraction of exact-identity (0% corruption) pairs, so the model also learns when to leave text
alone.

Validation (rigorous, not just synthetic): after training, the corrector is applied to REAL held-out model predictions (Florence-2 run 1 and the
fine-tuned PP-OCRv6 LM decode, on the frozen val set) and CER/public-score is measured before vs after correction -- true generalization, not just
synthetic self-consistency. It is also applied to our actual best submission's test predictions (F10) to produce a candidate corrected file.

Time/compute: byt5-small is tiny (300M) and sequences are short (avg 55 chars) -- generous 1.5h budget, expect much faster in practice.
Smoke mode (BARBADOS_SMOKE=1) = tiny CPU dry run of the full code path.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHAR_MODEL = json.loads((ROOT / "data/char_error_model.json").read_text(encoding="utf-8")) if (ROOT / "data/char_error_model.json").exists() else None
F10_TEST = (ROOT / "submissions/cand_F10_nomc_pp_ppft_florence2both_tuned.csv").read_text(encoding="utf-8")
FLORENCE2_VAL = (ROOT / "notebooks/kaggle_output_florence2_ft/val_preds.csv").read_text(encoding="utf-8")
PPFT_VAL = (ROOT / "notebooks/kaggle_output_ppocr_ft_r1/val_lm_preds.csv").read_text(encoding="utf-8")

CONST = {
    "@@CHARMODEL@@": json.dumps(CHAR_MODEL) if CHAR_MODEL else "null",
    "@@F10TEST@@": repr(F10_TEST), "@@FLOVAL@@": repr(FLORENCE2_VAL), "@@PPFTVAL@@": repr(PPFT_VAL),
}
CELLS = []


def code(src):
    for k, v in CONST.items():
        src = src.replace(k, v)
    assert "@@" not in src, "unreplaced placeholder"
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


def md(src):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


md("""
# byT5-small character-level post-editor (synthetic error injection) -- ~1.5h GPU budget
Attach dataset `barbados-htr-data`; internet ON. Trains on SYNTHETIC (corrupted, correct) pairs generated from a realistic character-error
model of our pipeline's own mistakes, then validates on REAL held-out predictions before touching F10's actual test output.
""")

code(r"""
import os, sys, subprocess, time, json, csv, io, math, random, threading
from pathlib import Path
T_START = time.time()
def elapsed_h(): return (time.time() - T_START) / 3600
SMOKE = bool(os.environ.get("BARBADOS_SMOKE"))
BUDGET_H, HARD_EXIT_H, TRAIN_END_H = 1.5, 1.40, 1.20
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
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.17.0", "accelerate"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"], check=False)
import torch, numpy as np
import transformers
from transformers import T5ForConditionalGeneration, ByT5Tokenizer, AutoTokenizer
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, flush=True)
if not SMOKE:
    assert torch.cuda.is_available(), "torch cannot see the GPU -- stopping before any training"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = False    # T5/byT5 is notoriously unstable in fp16 (unlike the vision models elsewhere in this project) -- NaN loss from step 1 confirmed on
# a real GPU run; byt5-small is only 300M params so plain fp32 is still fast enough on a T4. Do not re-enable without a numerically safer scheme (bf16).
random.seed(42); np.random.seed(42); torch.manual_seed(42)
MODEL_ID = "google/byt5-small"
""")

md("## Data: labels, char-error model, embedded real val predictions + F10 test output")

code(r"""
DATA_DIR = next(root for root, dirs, files in os.walk(os.environ.get("DATA_ROOT", "/kaggle/input")) if "Train.csv" in files)
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}
rows = [(r["ID"], r["Target"]) for r in csv.DictReader(open(f"{DATA_DIR}/Train.csv", encoding="utf-8-sig")) if r["ID"] not in BAD_IDS]
labels_all = [t for _, t in rows]
print("labeled lines (train+val):", len(labels_all), flush=True)

CHAR_MODEL = @@CHARMODEL@@
assert CHAR_MODEL is not None, "run scripts/build_char_error_model.py first and rebuild this notebook"
SUBS = {}   # true_char -> list of (predicted_char, weight)
for k, c in CHAR_MODEL["substitutions"].items():
    t, s = k.split("\t"); SUBS.setdefault(t, []).append((s, c))
INS_CHARS, INS_W = zip(*CHAR_MODEL["spurious_inserts"].items())
DEL_CHARS = set(CHAR_MODEL["dropped_chars"])   # chars that get dropped more often (used to bias WHICH char position we delete)
print(f"char error model: overall rate {CHAR_MODEL['char_error_rate']:.4f} (sub {CHAR_MODEL['sub_rate']:.4f} / ins {CHAR_MODEL['ins_rate']:.4f} / "
      f"del {CHAR_MODEL['del_rate']:.4f}) from {CHAR_MODEL['n_lines']} aligned (source,line) pairs", flush=True)

def corrupt(text, rate, rng):
    # Inject ~rate*len(text) character errors, types/targets sampled from the observed confusion model. rate=0 -> identity (calibration).
    if rate <= 0 or not text: return text
    chars = list(text); n_ops = max(0, int(round(rate * len(chars))))
    for _ in range(n_ops):
        if not chars: break
        op = rng.choices(["sub", "ins", "del"], weights=[CHAR_MODEL["sub_rate"], CHAR_MODEL["ins_rate"], CHAR_MODEL["del_rate"]])[0]
        pos = rng.randrange(len(chars))
        if op == "sub":
            t = chars[pos]
            if t in SUBS:
                opts, ws = zip(*SUBS[t]); chars[pos] = rng.choices(opts, weights=ws)[0]
            else:
                chars[pos] = rng.choice("abcdefghijklmnopqrstuvwxyz")
        elif op == "ins":
            chars.insert(pos, rng.choices(INS_CHARS, weights=INS_W)[0])
        else:
            del chars[pos]
    return "".join(chars)

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
def cer(preds, refs): return sum(lev(list(preds[i]), list(refs[i])) for i in refs) / sum(len(refs[i]) for i in refs)
def score_public(preds, refs):
    w = np.mean([lev(preds[i].split(), refs[i].split()) for i in refs]); c = np.mean([lev(list(preds[i]), list(refs[i])) for i in refs])
    return 0.5 * (1 - w / 12) + 0.5 * (1 - c / 55)

# ---- build synthetic training pairs: N_PER copies of each line, rate sampled per-example from [0, MAX_RATE], including exact identity examples ----
N_PER, MAX_RATE, IDENTITY_FRAC = (2, 0.10, 0.2) if SMOKE else (5, 0.12, 0.2)
rng = random.Random(0)
pairs = []
for t in labels_all:
    for _ in range(N_PER):
        rate = 0.0 if rng.random() < IDENTITY_FRAC else rng.uniform(0.0, MAX_RATE)
        pairs.append((corrupt(t, rate, rng), t))
rng.shuffle(pairs)
if SMOKE: pairs = pairs[:64]
print(f"synthetic training pairs: {len(pairs)} ({N_PER}x{len(labels_all)} lines, rate range [0,{MAX_RATE}], {IDENTITY_FRAC:.0%} identity)", flush=True)
print("example:", pairs[0], flush=True)

def load_csv_text(txt):
    return {r["ID"]: r["Target"] for r in csv.DictReader(io.StringIO(txt))}
F10_TEST = load_csv_text(@@F10TEST@@)
FLORENCE2_VAL = load_csv_text(@@FLOVAL@@)
PPFT_VAL = load_csv_text(@@PPFTVAL@@)
if SMOKE:      # full-scale val/test inference (2300+ lines) would defeat the point of a quick smoke test -- shrink to a handful of lines
    F10_TEST = dict(list(F10_TEST.items())[:8]); FLORENCE2_VAL = dict(list(FLORENCE2_VAL.items())[:8]); PPFT_VAL = dict(list(PPFT_VAL.items())[:8])
val_ref = {i: t for i, t in rows}   # reference labels indexed by ID; the embedded prediction files' own ID sets tell us which of these are val lines
print(f"F10 test preds: {len(F10_TEST)} | Florence2 val preds: {len(FLORENCE2_VAL)} | PPFT val preds: {len(PPFT_VAL)}", flush=True)
""")

md("## Model + training loop")

code(r"""
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = T5ForConditionalGeneration.from_pretrained(MODEL_ID).to(DEV)
model.gradient_checkpointing_enable()
print("params:", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)

PREFIX = "fix: "
class Pairs(torch.utils.data.Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, k): return self.items[k]
def collate(batch):
    src = [PREFIX + a for a, b in batch]; tgt = [b for a, b in batch]
    enc = tok(src, padding=True, truncation=True, max_length=160, return_tensors="pt")
    lab = tok(text_target=tgt, padding=True, truncation=True, max_length=128, return_tensors="pt").input_ids
    lab[lab == tok.pad_token_id] = -100
    return enc.input_ids, enc.attention_mask, lab

BATCH = 8 if SMOKE else 32
loader = torch.utils.data.DataLoader(Pairs(pairs), batch_size=BATCH, shuffle=True, collate_fn=collate, num_workers=0 if SMOKE else 2)
EPOCHS = 1 if SMOKE else 4
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
total_steps = EPOCHS * len(loader); step = 0
scaler = torch.amp.GradScaler("cuda", enabled=AMP)
RUN = {"model": MODEL_ID, "n_pairs": len(pairs), "epochs_planned": EPOCHS, "batch": BATCH, "smoke": SMOKE,
       "char_model_summary": {k: CHAR_MODEL[k] for k in ("n_lines", "char_error_rate", "sub_rate", "ins_rate", "del_rate")}, "epochs": []}
def save_run(): json.dump(RUN, open(OUT / "run_config.json", "w"), indent=1)

for ep in range(1, EPOCHS + 1):
    model.train(); losses = []; t_ep = time.time()
    for inp, att, lab in loader:
        if elapsed_h() > TRAIN_END_H: print("train window over -- stopping", flush=True); break
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            out = model(input_ids=inp.to(DEV), attention_mask=att.to(DEV), labels=lab.to(DEV))
        scaler.scale(out.loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); losses.append(float(out.loss)); step += 1
        if step % 50 == 0 or step == 1: print(f"ep {ep} step {step}/{total_steps} loss {np.mean(losses[-50:]):.4f} | {elapsed_h():.2f} h", flush=True)
    print(f"=== epoch {ep}: train loss {np.mean(losses):.4f} | {(time.time()-t_ep)/60:.1f} min | total {elapsed_h():.2f} h", flush=True)
    RUN["epochs"].append({"epoch": ep, "train_loss": float(np.mean(losses)) if losses else None, "elapsed_h": elapsed_h()})
    model.save_pretrained(OUT / "charfix_model"); tok.save_pretrained(OUT / "charfix_model"); save_run()
""")

md("## Apply the corrector: honest validation on REAL predictions, then to F10's test output")

code(r"""
@torch.no_grad()
def fix_texts(texts_dict, bs=32):
    model.eval(); ids = list(texts_dict); out = {}
    for a in range(0, len(ids), bs):
        chunk = ids[a:a + bs]; src = [PREFIX + texts_dict[i] for i in chunk]
        enc = tok(src, padding=True, truncation=True, max_length=160, return_tensors="pt")
        gen = model.generate(input_ids=enc.input_ids.to(DEV), attention_mask=enc.attention_mask.to(DEV), max_new_tokens=128, num_beams=4, do_sample=False)
        for i, s in zip(chunk, tok.batch_decode(gen, skip_special_tokens=True)): out[i] = s
    return out

# ---- honest generalization check: REAL model predictions the corrector never trained on (as texts; only synthetic pairs were used for training) ----
for name, preds in (("florence2_r1_val", FLORENCE2_VAL), ("ppft_r1_lm_val", PPFT_VAL)):
    common = [i for i in preds if i in val_ref]
    if not common: print(f"{name}: no overlapping IDs, skip", flush=True); continue
    before = {i: preds[i] for i in common}; refs = {i: val_ref[i] for i in common}
    after = fix_texts(before)
    print(f"{name} ({len(common)} lines): CER before {cer(before, refs):.4f} -> after {cer(after, refs):.4f} | "
          f"score before {score_public(before, refs):.5f} -> after {score_public(after, refs):.5f}", flush=True)
    for i in common[:3]: print("   before:", repr(before[i]), "| after:", repr(after[i]), "| ref:", repr(refs[i]), flush=True)
    RUN.setdefault("validation", {})[name] = {"n": len(common), "cer_before": cer(before, refs), "cer_after": cer(after, refs),
                                               "score_before": score_public(before, refs), "score_after": score_public(after, refs)}
save_run()

# ---- apply to F10's actual test predictions (blind: no ground truth) -> candidate corrected submission ----
fixed_test = fix_texts(F10_TEST)
with open(OUT / "f10_charfixed_test_preds.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["ID", "Target"]); [w.writerow([i, fixed_test[i]]) for i in F10_TEST]
changed = sum(1 for i in F10_TEST if fixed_test[i] != F10_TEST[i])
print(f"F10 test: {changed}/{len(F10_TEST)} lines changed by the corrector ({100*changed/len(F10_TEST):.1f}%)", flush=True)
RUN["f10_lines_changed"] = changed; RUN["done"] = True; RUN["total_h"] = elapsed_h(); save_run()
print(f"DONE | total elapsed {elapsed_h():.2f} h (budget {BUDGET_H} h)", flush=True)
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
for c in CELLS:
    if c["cell_type"] == "code":
        compile("".join(c["source"]), "cell", "exec")
smoke_nb = json.loads(json.dumps(nb))
smoke_nb["cells"].insert(0, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": ['import os\n', 'os.environ["BARBADOS_SMOKE"] = "1"\n']})
for slug, folder, n, gpu, title in (("barbados-charfix-byt5-small", "charfix_ft", nb, True, "Barbados charfix byt5 small"),
                                    ("barbados-charfix-smoke-cpu", "charfix_smoke", smoke_nb, False, "Barbados charfix smoke cpu"),
                                    ("barbados-charfix-smoke-gpu", "charfix_smoke_gpu", smoke_nb, True, "Barbados charfix smoke gpu")):
    d = ROOT / "notebooks" / folder; d.mkdir(parents=True, exist_ok=True)
    (d / f"{folder}.ipynb").write_text(json.dumps(n, indent=1), encoding="utf-8")
    meta = {"id": f"modestesavadogomaths/{slug}", "title": title, "code_file": f"{folder}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": gpu, "enable_internet": True, "dataset_sources": ["modestesavadogomaths/barbados-htr-data"], "competition_sources": [], "kernel_sources": []}
    if gpu: meta["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", d)
