"""Le Qwen 7B comme JUGE (pas comme candidat de plus).

Constat (scripts/analyze_candidate_oracle.py, val 475 lignes, 8 candidats non contamines) : un selecteur parfait
ferait passer 0.1128 (meilleur candidat seul) a 0.0726, et les candidats d'architecture differente (TRIDIS, TrOCR)
contiennent le plus de lignes uniques justes -- mais notre arbitre (candidat le plus proche du consensus CRNN) ne
capte pas cette valeur (TRIDIS: +0.0042 d'oracle, 0 au leaderboard). Il faut un signal de selection INDEPENDANT des
CRNN. Le 7B fine-tune sur cette ecriture en fournit un : -log P(texte | image), teacher-forced, avec exactement la
mise en forme d'entrainement (prompt, gabarit de chat, jeton de fin inclus). Aucun entrainement, aucune generation :
une passe avant par (ligne, texte candidat distinct).

Ce script (1) fabrique data/judge_inputs/cand_texts.csv (textes distincts par ligne : val = 8 candidats non
contamines + la reference en diagnostic ; test = les 13 candidats connus) et (2) genere le notebook du juge.
Sortie du notebook : judge_val.csv (sauvegarde intermediaire) et judge_test.csv, colonnes
split, ID, text, nll_all, nll_end, ntok (nll_end = NLL des 2 derniers jetons : fin de tour + saut de ligne).
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

VAL = {
    "production":  "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv",
    "pseudolabel": "notebooks/kaggle_output_qwen_pseudolabel/qwen_val_preds.csv",
    "grpo":        "notebooks/kaggle_output_grpo_eval_r2/qwen_val_preds.csv",
    "qwen_old":    "notebooks/kaggle_output_qwen/qwen_val_preds.csv",
    "qwen7b_r1":   "notebooks/kaggle_output_qwen7b_finetune/qwen7b_val_preds.csv",
    "qwen7b_r2":   "notebooks/kaggle_output_qwen7b_round2/qwen7b_val_preds.csv",
    "tridis":      "notebooks/kaggle_output_tridis_recover/tridis_val_preds.csv",
    "trocr":       "notebooks/kaggle_output_trocr_final/trocr_val_preds.csv",
}
TEST = {
    "record":      "notebooks/kaggle_output_qwen_fulldata_ibrahim/qwen_fulldata_test_preds.csv",
    "stackmix_v1": "notebooks/kaggle_output_qwen_stackmix_native/submission.csv",
    "soup":        "notebooks/kaggle_output_qwen_soup_infer/submission.csv",
    "stackmix_v2": "notebooks/kaggle_output_qwen_stackmix_native_v2/submission.csv",
    "round2":      "notebooks/kaggle_output_qwen_fulldata_round2/qwen_fulldata_r2_test_preds.csv",
    "smooth":      "notebooks/kaggle_output_qwen_fulldata_smooth/submission.csv",
    "production":  "notebooks/kaggle_output_qwen_infer/submission.csv",
    "qwen7b":      "notebooks/kaggle_output_qwen7b_finetune/qwen7b_test_preds.csv",
    "pseudolabel": "notebooks/kaggle_output_qwen_pseudolabel/submission.csv",
    "qwen_old":    "notebooks/kaggle_output_qwen/submission.csv",
    "grpo":        "submissions/qwen_grpo_round2_v12.csv",
    "tridis":      "notebooks/kaggle_output_tridis_test/tridis_test_preds.csv",
    "qwen7b_r2":   "notebooks/kaggle_output_qwen7b_round2/qwen7b_r2_test_preds.csv",
}


def load(p):
    df = pd.read_csv(ROOT / p); df.columns = [c.strip() for c in df.columns]
    return dict(zip(df.ID, df.Target.fillna("").astype(str)))


def build_inputs():
    _, va = None, pd.read_csv(ROOT / "data/raw/Train.csv")
    va.columns = [c.strip().lstrip("﻿") for c in va.columns]
    frozen = set(pd.read_csv(ROOT / "data/frozen_val_ids.csv").iloc[:, 0])
    ref = dict(zip(va.ID, va.Target.astype(str)))
    rows = {}
    for split, cands in (("val", VAL), ("test", TEST)):
        data = {k: load(p) for k, p in cands.items()}
        ids = sorted(set.intersection(*[set(d) for d in data.values()]))
        if split == "val":
            ids = [i for i in ids if i in frozen]
        for i in ids:
            for k, d in data.items():
                rows.setdefault((split, i, d[i]), []).append(k)
            if split == "val":
                rows.setdefault((split, i, ref[i]), []).append("REF")
    out = pd.DataFrame([{"split": s, "ID": i, "text": t, "sources": "|".join(v)} for (s, i, t), v in rows.items()])
    out = out.sort_values(["split", "ID"]).reset_index(drop=True)
    d = ROOT / "data" / "judge_inputs"
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / "cand_texts.csv", index=False)
    (d / "dataset-metadata.json").write_text(json.dumps({
        "title": "Barbados Candidate Texts", "id": "modestesavadogomaths/barbados-candidate-texts",
        "licenses": [{"name": "CC0-1.0"}]}, indent=2), encoding="utf-8")
    for s in ("val", "test"):
        o = out[out.split == s]
        print(f"{s}: {o.ID.nunique()} lignes, {len(o)} textes distincts ({len(o)/o.ID.nunique():.1f} par ligne)")
    return out


SETUP = '''
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49.0", "accelerate", "peft",
                "bitsandbytes>=0.43.0", "qwen-vl-utils[decord]"], check=True)
'''

IMPORTS = '''
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import time, json
import numpy as np
import pandas as pd
import torch
from PIL import Image

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(filename)

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
CAND_DIR = find_dir_with("cand_texts.csv")
OUT_DIR = "/kaggle/working"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MAX_PIXELS = 1024 * 768
MIN_PIXELS = 256 * 28
MAX_HOURS = 9.0
assert torch.cuda.is_available(), "GPU requis"
print("GPU:", torch.cuda.get_device_name(), "| torch", torch.__version__)
'''

MODEL = '''
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel

CKPT_DIR = find_dir_with("adapter_config.json")
print("adaptateur juge (7B round 1) :", CKPT_DIR)
processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa")
model.config.use_cache = False
model = PeftModel.from_pretrained(model, CKPT_DIR, is_trainable=False)
model.eval()
print(f"VRAM : {torch.cuda.memory_allocated()/1e9:.2f} Go")
'''

SCORE = '''
from qwen_vl_utils import process_vision_info
import cv2

PROMPT = ("Transcribe this handwritten historical document line exactly as written, preserving "
          "original spelling and any markup symbols (^ _ | ~). Output only the transcription, "
          "nothing else.")

def load_rgb(image_id):
    img = cv2.imread(f"{IMAGE_DIR}/{image_id}.jpg", cv2.IMREAD_GRAYSCALE)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return Image.fromarray(img).convert("RGB")

def messages(image, text=None):
    u = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}
    return [u] if text is None else [u, {"role": "assistant", "content": text}]

@torch.no_grad()
def score_line(image_id, texts):
    """NLL teacher-forced de chaque texte, meme gabarit que l'entrainement (prompt masque, jeton de fin inclus)."""
    image = load_rgb(image_id)
    pm = messages(image)
    prompt_text = processor.apply_chat_template(pm, tokenize=False, add_generation_prompt=True)
    img_in, _ = process_vision_info(pm)
    n_prompt = processor(text=[prompt_text], images=img_in, return_tensors="pt")["input_ids"].shape[1]
    res = []
    for t in texts:
        fm = messages(image, t)
        full_text = processor.apply_chat_template(fm, tokenize=False, add_generation_prompt=False)
        img_f, _ = process_vision_info(fm)
        enc = processor(text=[full_text], images=img_f, return_tensors="pt").to("cuda")
        ids = enc["input_ids"][0]
        logits = model(**enc).logits[0, n_prompt - 1: -1].float()
        tgt = ids[n_prompt:]
        lp = torch.log_softmax(logits, dim=-1).gather(-1, tgt[:, None]).squeeze(-1)
        res.append((float(-lp.sum()), float(-lp[-2:].sum()), int(tgt.numel())))
    return res
'''

RUN = '''
cand = pd.read_csv(f"{CAND_DIR}/cand_texts.csv").fillna("")
print("textes a noter :", len(cand), "| val:", int((cand.split == "val").sum()), "| test:", int((cand.split == "test").sum()))

# smoke-test : sur 3 lignes val, la REFERENCE doit avoir une NLL plausible (bien plus basse qu'un texte au hasard)
v = cand[cand.split == "val"]
for i in v.ID.unique()[:3]:
    g = v[v.ID == i]
    r = score_line(i, list(g.text)[:4])
    for (t, (nll, end, n)) in zip(list(g.text)[:4], r):
        print(f"  {i} nll/tok={nll/n:.3f} n={n:3d} | {t[:60]!r}")
print("smoke-test OK")

t0 = time.time(); done = 0; out = {"val": [], "test": []}
for split in ("val", "test"):
    sub = cand[cand.split == split]
    for i, g in sub.groupby("ID", sort=False):
        if (time.time() - t0) / 3600 > MAX_HOURS:
            print("MAX_HOURS atteint -- arret propre"); break
        texts = list(g.text)
        for t, (nll, end, n) in zip(texts, score_line(i, texts)):
            out[split].append((split, i, t, nll, end, n))
        done += len(texts)
        if done % 500 < len(texts):
            print(f"  {split} {done} textes notes, {(time.time()-t0)/60:.1f} min", flush=True)
    pd.DataFrame(out[split], columns=["split", "ID", "text", "nll_all", "nll_end", "ntok"]).to_csv(
        f"{OUT_DIR}/judge_{split}.csv", index=False)
    print(f"judge_{split}.csv ecrit ({len(out[split])} lignes)")
'''


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def build_notebook():
    cells = [cell("markdown", "# Qwen 7B (round 1) comme juge : -log P(texte | image) pour chaque candidat"),
             cell("code", SETUP), cell("code", IMPORTS), cell("code", MODEL), cell("code", SCORE), cell("code", RUN)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
          "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
    d = ROOT / "notebooks" / "qwen7b_judge"
    d.mkdir(parents=True, exist_ok=True)
    (d / "qwen7b_judge.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": "modestesavadogomaths/barbados-qwen7b-judge", "title": "Barbados Qwen7B Judge",
        "code_file": "qwen7b_judge.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["modestesavadogomaths/barbados-htr-data",
                            "modestesavadogomaths/barbados-qwen7b-round1-checkpoint",
                            "modestesavadogomaths/barbados-candidate-texts"],
        "competition_sources": [], "kernel_sources": []}, indent=2), encoding="utf-8")
    compile("\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code"), "nb", "exec")
    print("notebook ecrit, syntaxe OK")


if __name__ == "__main__":
    build_inputs()
    build_notebook()
