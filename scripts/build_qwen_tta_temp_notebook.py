"""Generates notebooks/qwen_tta_temp/qwen_tta_temp.ipynb : mesure de cout et de qualite du
TTA Qwen par echantillonnage a temperature (piste identifiee comme un vrai manque : le CRNN est
deterministe -- ses variantes ne different que par l'entrainement -- alors que Qwen, generatif,
peut produire plusieurs hypotheses diverses a partir d'un SEUL modele via `do_sample=True`).

Objectif de CE notebook (phase 0 + debut phase 1, PAS encore la soumission) :
1. Mesurer le cout reel (s/ligne) du sampling a k hypotheses vs le beam search de production,
   au lieu de deviner. Deux bornes avaient ete evoquees (8h40 si k passes separees, 3h15-4h20 si
   partage de l'encodage vision) -- on tranche par la mesure, pas par hypothese.
2. Verifier empiriquement (pas seulement par analogie) que l'expansion interne de generate()
   traite correctement pixel_values/image_grid_thw sous num_return_sequences>1 pour CETTE
   architecture (Qwen2.5-VL a des pixel_values "patches aplatis", pas un batch image standard).
   Argument de coherence : le meme mecanisme d'expansion HF (`_expand_inputs_for_generation`,
   expand_size = num_beams * num_return_sequences) est deja exerce par le beam=4 de production,
   qui donne des resultats corrects (CER val 0.0546) -- donc l'expansion fonctionne deja pour
   cette structure de donnees. Le micro-benchmark ci-dessous verifie cet argument par la mesure
   plutot que de s'y fier seul.
3. Calculer, en local sur les hypotheses recuperees (donc gratuitement, sans re-solliciter le
   GPU), si le vote positionnel Qwen-seul (beam + k echantillons) bat le beam seul -- avant de
   decider d'etendre a val+test puis a une soumission.

Reutilise VERBATIM le code deja valide en production (scripts/build_qwen_lora_notebook.py) pour
le setup GPU, le chargement modele+checkpoint et generate_text (beam) -- seule la partie
"echantillonnage + analyse" est nouvelle.
"""
import json
from pathlib import Path

from frozen_val_ids import FROZEN_VAL_IDS

CELLS = []


def code(src: str):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                   "outputs": [], "source": src.strip("\n").splitlines(keepends=True)})


def md(src: str):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


md("""
# TTA Qwen par echantillonnage a temperature -- mesure de cout + qualite (phase 0/1)

Kernel de DIAGNOSTIC, pas de soumission. Attache `barbados-htr-data` et
`barbados-htr-qwen-lora-checkpoint-mirror` (copie du checkpoint round 6 -- 4 epochs,
best_cer 0.0526 -- republiee sous ce compte car le dataset original appartient a un autre
compte de l'equipe et n'etait pas accessible en lecture depuis celui-ci : 403 Forbidden
verifie avant de lancer quoi que ce soit).
""")

md("""
## GPU compat fix (identique a la production -- meme raison : ce compte peut recevoir un
Pascal P100, sm_60, sans kernels dans le build PyTorch par defaut de l'image Kaggle)
""")

code("""
import subprocess, sys
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "torch==2.4.1", "torchvision==0.19.1", "--index-url", "https://download.pytorch.org/whl/cu118"],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "torch==2.4.1", "torchvision==0.19.1", "transformers>=4.49.0", "accelerate", "peft",
                "qwen-vl-utils[decord]"], check=True)
""")

code("""
import os, json, time, random
import numpy as np
import pandas as pd
import torch
from PIL import Image

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
SEED = 42
MAX_PIXELS = 1024 * 768   # meme plafond qu'a l'entrainement -- controle le cout vision dominant
MIN_PIXELS = 256 * 28
NUM_BEAMS = 4             # config de production (decode_test_vote4.py)
LENGTH_PENALTY = 0.8
MAX_NEW_TOKENS = 160

# --- config de l'experience de sampling -----------------------------------------------------
K = 4                     # nombre d'hypotheses echantillonnees par ligne
TEMPERATURE = 0.7         # point de depart raisonnable, PAS encore regle finement : le but de
                          # cette phase 0/1 est de borner le cout et donner un premier signal de
                          # qualite sur un nombre limite d'echantillons, pas un grid search (qui
                          # multiplierait encore le cout GPU).
TOP_P = 0.9               # nucleus sampling : evite le bruit des tokens de tres faible proba
N_SAMPLES = 150           # meme convention que QUICK_VAL_N en production (moins bruite que 60-100)
TIME_CAP_MINUTES = 70     # garde-fou : arret propre + sauvegarde partielle si depasse, plutot
                          # que de bruler tout le budget de session sur une hypothese de cout
                          # fausse (lecon du round 7 Qwen : ne jamais laisser une projection
                          # aberrante tourner sans plafond)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

print("torch:", torch.__version__, " arch list:", torch.cuda.get_arch_list())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    sm = f"sm_{cc[0]}{cc[1]}"
    print(f"GPU: {torch.cuda.get_device_name()}  compute capability: {cc} ({sm})")
    assert sm in torch.cuda.get_arch_list(), (
        f"Installed PyTorch build has no compiled kernels for {sm} "
        f"(only {torch.cuda.get_arch_list()}) -- failing fast instead of burning the run."
    )
    _t = torch.randn(4, 4, device=DEVICE, dtype=torch.float16)
    _ = (_t @ _t).sum().item()
    print("CUDA kernel smoke test OK")
import torchvision
print("torchvision:", torchvision.__version__, "import OK")
import importlib.util
assert importlib.util.find_spec("torchao") is None, "torchao is still installed -- uninstall step failed"
print("device:", DEVICE)
""")

md("## Charger le checkpoint LoRA (inference seule : is_trainable=False, use_cache actif)")

code("""
# find_dir_with() renvoie deja le DOSSIER qui contient le fichier -- un `os.path.dirname()`
# supplementaire ici remontait d'un niveau de trop et a fait echouer le run precedent
# (ValueError: Can't find 'adapter_config.json' at '/kaggle/input/datasets/modestesavadogomaths',
# le mirroir uploade ayant une structure PLATE, sans sous-dossier qwen_lora_last).
CKPT_DIR = find_dir_with("adapter_config.json")
last_sibling = os.path.join(os.path.dirname(CKPT_DIR), "qwen_lora_last")
if os.path.isdir(last_sibling):
    CKPT_DIR = last_sibling
print("checkpoint :", CKPT_DIR)
_meta_path = os.path.join(CKPT_DIR, "training_meta.json")
if os.path.exists(_meta_path):
    print("meta :", json.load(open(_meta_path)))

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map=None, attn_implementation="sdpa",
).to(DEVICE)
model = PeftModel.from_pretrained(model, CKPT_DIR, is_trainable=False)
model.eval()
# Inference pure : pas de gradient checkpointing (ne sert qu'a l'entrainement, ralentirait ici),
# cache actif (accelere la generation autoregressive).
model.config.use_cache = True
print("modele charge, mode eval, use_cache actif")
""")

md("## Chargement image (identique a l'inference de production : CLAHE, resolution native, pas d'augmentation) + prompt")

code('''
import cv2
from qwen_vl_utils import process_vision_info

PROMPT = ("Transcribe this handwritten historical document line exactly as written, preserving "
          "original spelling and any markup symbols (^ _ | ~). Output only the transcription, "
          "nothing else.")

def load_rgb(image_id):
    img = cv2.imread(f"{IMAGE_DIR}/{image_id}.jpg", cv2.IMREAD_GRAYSCALE)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return Image.fromarray(img).convert("RGB")

def build_messages(image):
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]

def _encode(image_id):
    image = load_rgb(image_id)
    messages = build_messages(image)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    return processor(text=[text], images=image_inputs, return_tensors="pt").to(DEVICE)
''')

md("""
## Deux modes de generation, sur le MEME encodage d'image (`_encode` appele une fois, reutilise
pour les deux) : beam=4 (production) et sampling a k hypotheses (`num_return_sequences=K`)
""")

code("""
@torch.no_grad()
def generate_text_beam(image_id):
    enc = _encode(image_id)
    out_ids = model.generate(
        **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=NUM_BEAMS,
        length_penalty=LENGTH_PENALTY, no_repeat_ngram_size=6,
    )
    trimmed = out_ids[0][enc["input_ids"].shape[1]:]
    return processor.decode(trimmed, skip_special_tokens=True).strip()

@torch.no_grad()
def generate_text_samples(image_id, k=K, temperature=TEMPERATURE, top_p=TOP_P):
    enc = _encode(image_id)
    prompt_len = enc["input_ids"].shape[1]
    out_ids = model.generate(
        **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, num_beams=1,
        num_return_sequences=k, temperature=temperature, top_p=top_p, no_repeat_ngram_size=6,
    )
    return [processor.decode(seq[prompt_len:], skip_special_tokens=True).strip() for seq in out_ids]
""")

md("""
## Micro-benchmark (8 images) : verifie EMPIRIQUEMENT si `num_return_sequences=K` partage
l'encodage vision (rapide) ou refait K forward complets (cout ~lineaire en K). Tranche une
incertitude annoncee comme telle a l'utilisateur plutot que de la supposer resolue. Verifie
aussi, a l'oeil (lecture du log), que les hypotheses echantillonnees sont du texte coherent et
pas du bruit -- l'equivalent textuel de l'inspection visuelle deja pratiquee sur les images.
""")

code("""
_bench_ids = list(pd.read_csv(f"{DATA_DIR}/Train.csv").ID)[:8]

t0 = time.time()
for i in _bench_ids:
    _ = generate_text_samples(i, k=1, temperature=TEMPERATURE, top_p=TOP_P)
t_separate_1x = (time.time() - t0) / len(_bench_ids)

t0 = time.time()
for i in _bench_ids:
    _ = [generate_text_samples(i, k=1, temperature=TEMPERATURE, top_p=TOP_P)[0] for _ in range(K)]
t_separate_Kx = (time.time() - t0) / len(_bench_ids)

t0 = time.time()
examples = []
for i in _bench_ids:
    examples.append((i, generate_text_samples(i, k=K, temperature=TEMPERATURE, top_p=TOP_P)))
t_batched_Kx = (time.time() - t0) / len(_bench_ids)

print(f"cout 1 hyp                          : {t_separate_1x:.2f}s/ligne")
print(f"cout {K} hyp, {K} appels separes        : {t_separate_Kx:.2f}s/ligne")
print(f"cout {K} hyp, 1 appel num_return_sequences={K} : {t_batched_Kx:.2f}s/ligne")
ratio = t_batched_Kx / max(t_separate_Kx, 1e-6)
print(f"ratio (1 appel groupe / {K} appels separes) : {ratio:.2f}"
      f"  -> {'encodage vision PARTAGE (gain reel)' if ratio < 0.7 else 'PAS de partage detecte (cout ~lineaire en K)'}")

print("\\ncontrole visuel (texte) -- beam vs 2 echantillons, sur les 3 premieres images :")
for i, samples in examples[:3]:
    beam = generate_text_beam(i)
    print(f"  [{i}]")
    print(f"    beam   : {beam!r}")
    for j, s in enumerate(samples[:2]):
        print(f"    sample{j} : {s!r}")
""")

md("""
## Boucle principale : N_SAMPLES lignes de validation, timees, avec garde-fou de duree.

Reutilise le meme split figé (frozen_val_ids) que le reste du pipeline pour que les IDs soient
directement comparables aux autres runs Qwen/CRNN.
""")

code(f"""
# Meme split fige que le reste du pipeline (genere une fois par src/split.py), injecte ici en
# dur au moment de la GENERATION du notebook -- frozen_val_ids n'existe pas sur Kaggle, donc pas
# question de l'importer depuis une cellule qui s'y execute (erreur deja evitee, pas commise).
FROZEN_VAL_IDS = {FROZEN_VAL_IDS!r}
""")

code("""
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}  # meme exclusion que le reste du pipeline

train_full = pd.read_csv(f"{DATA_DIR}/Train.csv")
train_full.columns = [c.strip().lstrip("\\ufeff") for c in train_full.columns]
train_full = train_full[~train_full.ID.isin(BAD_IDS)]
val_df = train_full[train_full.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
sample_df = val_df.sample(min(N_SAMPLES, len(val_df)), random_state=0).reset_index(drop=True)
print(f"{len(sample_df)} lignes de validation selectionnees pour cette mesure")

rows = []
t_beam_total = t_sample_total = 0.0
t_start = time.time()
oom_fail_streak = 0

for n, row in enumerate(sample_df.itertuples(), 1):
    t0 = time.time()
    try:
        beam_pred = generate_text_beam(row.ID)
    except Exception as exc:
        print(f"  [beam ECHEC] {row.ID}: {exc}"); continue
    t_beam = time.time() - t0
    t_beam_total += t_beam

    t0 = time.time()
    try:
        samples = generate_text_samples(row.ID)
        oom_fail_streak = 0
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        try:
            samples = generate_text_samples(row.ID, k=2)
            print(f"  [OOM, repli k=2] {row.ID}")
        except Exception as exc:
            oom_fail_streak += 1
            print(f"  [sample ECHEC apres repli] {row.ID}: {exc}")
            if oom_fail_streak >= 10:
                raise RuntimeError("10 echecs consecutifs meme avec k=2 replie -- arret, "
                                    "probleme systematique plutot que transitoire.")
            continue
    t_sample = time.time() - t0
    t_sample_total += t_sample

    rows.append({"ID": row.ID, "Target": str(row.Target), "beam": beam_pred,
                 **{f"sample{j}": s for j, s in enumerate(samples)},
                 "t_beam": t_beam, "t_sample": t_sample})

    if n % 20 == 0:
        elapsed_min = (time.time() - t_start) / 60
        proj_total_min = elapsed_min / n * len(sample_df)
        print(f"  {n}/{len(sample_df)}  beam {t_beam_total/n:.2f}s/l  "
              f"sample {t_sample_total/n:.2f}s/l  ecoule {elapsed_min:.1f}min  "
              f"projete {proj_total_min:.1f}min", flush=True)
        if proj_total_min > TIME_CAP_MINUTES:
            print(f"ARRET : projection {proj_total_min:.1f}min > plafond {TIME_CAP_MINUTES}min -- "
                  f"on garde les {len(rows)} lignes deja calculees plutot que de continuer a l'aveugle.")
            break

print(f"\\ntermine : {len(rows)} lignes, {(time.time()-t_start)/60:.1f} min au total")
print(f"cout mesure : beam {t_beam_total/max(len(rows),1):.2f}s/ligne, "
      f"sampling(k={K}) {t_sample_total/max(len(rows),1):.2f}s/ligne, "
      f"ratio {t_sample_total/max(t_beam_total,1e-6):.2f}x")
""")

md("""
## Analyse (CPU pur) : le vote Qwen-seul (beam + k echantillons) bat-il le beam seul, sur ces
lignes ? Fonctions copiees fidelement de src/metrics.py et src/tta.py (juste l'alignement +
vote, pas les augmentations d'image) pour ne pas dependre du repo local sur Kaggle.
""")

code('''
def edit_distance(a, b):
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j - 1], dp[j])
            prev = cur
    return dp[m]

def weighted_corpus_cer_wer(preds, refs):
    char_ed = char_len = word_ed = word_len = 0
    for p, r in zip(preds, refs):
        char_ed += edit_distance(list(p), list(r)); char_len += max(len(r), 1)
        rw, pw = r.split(), p.split()
        word_ed += edit_distance(pw, rw); word_len += max(len(rw), 1)
    return char_ed / char_len, word_ed / word_len

GAP = "\\x00"

def _nw_align(ref, hyp, match=2, mismatch=-1, gap=-2):
    n, m = len(ref), len(hyp)
    score = np.zeros((n + 1, m + 1), dtype=np.int32)
    score[:, 0] = np.arange(n + 1) * gap
    score[0, :] = np.arange(m + 1) * gap
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            s = match if ri == hyp[j - 1] else mismatch
            score[i, j] = max(score[i-1, j-1] + s, score[i-1, j] + gap, score[i, j-1] + gap)
    a_ref, a_hyp = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            s = match if ref[i-1] == hyp[j-1] else mismatch
            if score[i, j] == score[i-1, j-1] + s:
                a_ref.append(ref[i-1]); a_hyp.append(hyp[j-1]); i -= 1; j -= 1; continue
        if i > 0 and score[i, j] == score[i-1, j] + gap:
            a_ref.append(ref[i-1]); a_hyp.append(GAP); i -= 1; continue
        a_ref.append(GAP); a_hyp.append(hyp[j-1]); j -= 1
    return a_ref[::-1], a_hyp[::-1]

def consensus_vote(hypotheses, weights=None):
    hypotheses = [h for h in hypotheses if h is not None]
    if not hypotheses:
        return ""
    if weights is None:
        weights = [1.0] * len(hypotheses)
    columns = [__import__("collections").Counter({c: weights[0]}) for c in hypotheses[0]]
    for hyp, w in zip(hypotheses[1:], weights[1:]):
        current = "".join(col.most_common(1)[0][0] for col in columns).replace(GAP, "")
        a_cur, a_hyp = _nw_align(current, hyp)
        non_gap_idx = [k for k, col in enumerate(columns) if col.most_common(1)[0][0] != GAP]
        new_columns, pos = [], 0
        for sym_cur, sym_hyp in zip(a_cur, a_hyp):
            if sym_cur != GAP:
                col = columns[non_gap_idx[pos]]; pos += 1
                col[sym_hyp] += w
                new_columns.append(col)
            else:
                new_columns.append(__import__("collections").Counter({sym_hyp: w}))
        columns = new_columns
    out = []
    for col in columns:
        sym, _ = col.most_common(1)[0]
        if sym != GAP:
            out.append(sym)
    return "".join(out)


res_df = pd.DataFrame(rows)
refs = res_df["Target"].tolist()
sample_cols = [c for c in res_df.columns if c.startswith("sample")]

beam_c, beam_w = weighted_corpus_cer_wer(res_df["beam"].tolist(), refs)
print(f"beam seul                    : CER {beam_c:.4f}  WER {beam_w:.4f}  final {0.5*beam_c+0.5*beam_w:.4f}")

def hyps_for_row(r):
    return [r["beam"]] + [r[c] for c in sample_cols if pd.notna(r[c])]

consensus_preds = [consensus_vote(hyps_for_row(r)) for _, r in res_df.iterrows()]
c, w = weighted_corpus_cer_wer(consensus_preds, refs)
print(f"self-consensus (beam+{K}ech, poids egaux) : CER {c:.4f}  WER {w:.4f}  final {0.5*c+0.5*w:.4f}")

# Oracle : borne superieure de ce qu'une fusion parfaite pourrait atteindre sur CES lignes.
def oracle_row(r, ref):
    hyps = hyps_for_row(r)
    return min(weighted_corpus_cer_wer([h], [ref])[0] for h in hyps)
oracle_cers = [oracle_row(r, ref) for (_, r), ref in zip(res_df.iterrows(), refs)]
print(f"oracle (meilleure hyp par ligne, CER seul) : {np.mean(oracle_cers):.4f}"
      f"  (vs beam seul {beam_c:.4f}) -- plafond de ce qu'une fusion parfaite atteindrait ici")

# Diagnostic de diversite : le sampling produit-il vraiment des hypotheses DIFFERENTES ?
# Aplati en une seule liste plutot qu'une liste-de-listes : le nombre d'echantillons non-NaN
# varie d'une ligne a l'autre (repli k=2 sur OOM, echec isole), donc un tableau par ligne serait
# de forme irreguliere et ferait planter np.mean (verifie : c'est exactement ce qui arrive des
# qu'une ligne a un nombre d'echantillons different des autres).
flags = [r[c] == r["beam"] for _, r in res_df.iterrows() for c in sample_cols if pd.notna(r[c])]
same_as_beam = float(np.mean(flags)) if flags else float("nan")
print(f"fraction des echantillons IDENTIQUES au beam : {same_as_beam*100:.1f}%"
      f"  ({'PEU de diversite -- T trop basse ?' if same_as_beam > 0.5 else 'diversite mesurable'})")

out_path = f"{OUT_DIR}/qwen_temp_tta_results.csv"
res_df.to_csv(out_path, index=False)
print(f"\\nresultats bruts ecrits : {out_path} ({len(res_df)} lignes, colonnes {list(res_df.columns)})")
''')

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen_tta_temp" / "qwen_tta_temp.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
