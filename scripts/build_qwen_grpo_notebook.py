"""Generates notebooks/qwen_grpo/qwen_grpo.ipynb : GRPO (Group Relative Policy Optimization) sur
Qwen2.5-VL-3B-Instruct+LoRA, optimisant DIRECTEMENT la metrique de la competition
(0.5*CER + 0.5*WER) au lieu de la cross-entropy token-par-token du SFT.

Motivation (le levier theorique le plus fort identifie cette session pour le probleme de WER) :
la cross-entropy penalise une lettre confondue et un mot entier casse de la MEME facon token par
token, alors que la metrique reelle -- et donc GRPO -- non. Verifie empiriquement sur ce projet
meme (tests/test_grpo.py) : "helo"/"hello" ne coute que 1/11 en CER mais casse un mot entier sur
2 en WER (recompense -0.295, pas -0.05 comme une intuition CER-seule le suggererait).

Simplification cle par rapport au RLHF classique : on a la transcription verite-terrain pour
chaque exemple d'entrainement, donc la recompense est CALCULEE DIRECTEMENT (edit distance),
PAS un modele de recompense appris et bruite. Zero risque de reward hacking envers un juge
imparfait -- seulement envers la metrique elle-meme, ce qui est exactement l'objectif.

Architecture (chaque decision motivee, verifiee localement dans tests/test_grpo.py AVANT tout
lancement GPU -- voir ce fichier pour la justification detaillee de chaque piece) :
- Recompense = -(0.5*CER+0.5*WER), aucun modele de recompense.
- Avantage GROUPE-RELATIF (coeur de GRPO) : pas de fonction de valeur/critique -> economie
  memoire cruciale sur un P100 16 Go.
- Groupe de G completions par exemple, echantillonnees via `num_return_sequences=G` --
  MEME mecanisme que notebooks/qwen_tta_temp, deja mesure empiriquement cette session
  (encodage vision partage, cout batch ~0.40x le cout de G appels separes).
- Terme KL via DEUX adaptateurs LoRA nommes sur le MEME modele de base ("reference" gele,
  "policy" entrainable) plutot qu'une copie complete du modele -- verifie localement
  (tests/test_grpo.py) que peft bascule bien le comportement du forward via `set_adapter()`
  sans dupliquer les poids de base, et que le gradient n'atteint jamais l'adaptateur gele.
- "reference" = checkpoint round-6 FIGE pour toute la duree de la campagne GRPO (pas mis a jour
  a chaque round chaine) : ancre stable contre la derive, plus simple a chainer que si la
  reference elle-meme evoluait.
- Pas de ratio d'importance / clipping PPO dans cette premiere version : un seul pas de
  gradient par lot fraichement echantillonne (ratio policy/policy=1 par construction).
- Temperature d'echantillonnage PLUS HAUTE que pour le TTA-vote (0.7) : contrairement au vote
  positionnel ou une hypothese bruitee pollue directement le resultat final, GRPO tolere (et a
  besoin de) plus de diversite -- une completion mauvaise recoit juste un avantage negatif, et
  le terme KL empeche toute derive incontrolee. Defaut ici : 1.0.

NE PAS COMBINER avec l'augmentation d'image dans cette premiere version : une variable a la fois
(discipline deja appliquee toute la session), sinon impossible d'attribuer un effet observe a
GRPO ou a l'augmentation.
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
# GRPO Qwen2.5-VL-3B-Instruct+LoRA -- optimise directement 0.5*CER+0.5*WER

Kernel de RECHERCHE, a lancer seulement apres accord explicite (cout GPU eleve, resultat
incertain -- premiere execution reelle de ce code). Attache `barbados-htr-data` et le dataset
mirroir du checkpoint round-6 (memes datasets que notebooks/qwen_tta_temp).

Toute la logique mathematique (recompense, avantage groupe-relatif, masquage des sequences
generees, KL) est COPIEE FIDELEMENT de `src/grpo.py`, valide par 28 tests unitaires locaux
(`tests/test_grpo.py`, tous OK) avant l'ecriture de ce notebook -- pas de logique neuve
non testee introduite ici.
""")

md("## GPU compat fix (identique a la production)")

code("""
import subprocess, sys
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "torch==2.4.1", "torchvision==0.19.1", "--index-url", "https://download.pytorch.org/whl/cu118"],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "torch==2.4.1", "torchvision==0.19.1", "transformers>=4.49.0", "accelerate",
                "peft>=0.20.0", "qwen-vl-utils[decord]"], check=True)
""")

code("""
import os
# DOIT etre fixe AVANT `import torch` (l'allocateur CUDA lit cette variable a l'initialisation
# du contexte). Ajoute suite au round precedent (v6) : des OOM recurrents (~1.2% des exemples,
# toujours sur des images >0.7 Mpx) malgre un budget de pixels deja reduit -- diagnostic par les
# chiffres du message CUDA lui-meme (memoire utilisee oscillant entre 13.3 et 14.17 Go sur
# 14.56 Go, pas de progression monotone) : signature de FRAGMENTATION de l'allocateur, pas
# un manque de memoire pur. `expandable_segments` est la remediation que PyTorch suggere
# lui-meme dans ce message d'erreur exact.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json, time, random
import numpy as np
import pandas as pd
import torch
from PIL import Image

def find_dir_with(filename):
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")

def find_dir_with_all(filenames):
    \"\"\"Comme find_dir_with, mais exige TOUS les fichiers dans le MEME dossier.

    Necessaire ici (contrairement au notebook SFT) car DEUX adapter_config.json peuvent
    coexister parmi les datasets attaches une fois qu'une campagne GRPO est en cours (reference
    round-6 + policy d'un round precedent) : chercher "adapter_config.json" seul serait ambigu
    et son resultat dependrait de l'ordre de parcours d'os.walk, pas d'une garantie logique.
    \"\"\"
    for root, dirs, files in os.walk("/kaggle/input"):
        if all(f in files for f in filenames):
            return root
    return None

DATA_DIR = find_dir_with("Train.csv")
IMAGE_DIR = f"{DATA_DIR}/images"
OUT_DIR = "/kaggle/working"

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
SEED = 42
# Reduit de moitie par rapport au SFT/TTA-temperature (1024*768) : v2 a OOM sur des images
# capees a cette valeur (~1000 tokens visuels) des lors qu'elles etaient combinees a G=4 +
# gradient + checkpointing -- un regime plus lourd que le batch=1 du SFT ou l'inference pure
# (sans grad, sans checkpointing) du TTA-temperature, tous deux valides a 1024*768 mais dans un
# contexte moins gourmand. La memoire d'attention (backend MATH sur Pascal, pas de Flash-
# Attention -- cf. commentaire du chargement modele) croit AU CARRE de la longueur de sequence :
# diviser le budget de pixels par 2 divise le nombre de tokens visuels par ~2 mais la memoire
# d'attention dominante par ~4.
MAX_PIXELS = 768 * 512
MIN_PIXELS = 256 * 28
MAX_NEW_TOKENS = 160

# --- config GRPO -----------------------------------------------------------------------------
GROUP_SIZE = 4            # G completions par exemple -- meme G que le micro-benchmark deja
                          # mesure (notebooks/qwen_tta_temp) : cout partage ~4s/exemple pour G=4.
TEMPERATURE = 1.0         # plus haut que le TTA-vote (0.7) : voir docstring du generateur pour
                          # la justification (GRPO tolere/a besoin de plus de diversite).
TOP_P = 0.95
KL_COEF = 0.04            # valeur de depart standard GRPO/DeepSeekMath, PAS reglee finement ici
LR = 2e-6                 # tres bas -- la policy part deja d'un SFT convergent, GRPO doit
                          # affiner sans destabiliser (10-50x plus bas qu'un LR de SFT typique)
GRAD_ACCUM = 8
# 3.0 -> 5.5 : plafond de PRUDENCE, pas une limite de la plateforme Kaggle (quota verifie :
# 25.73h/30h restantes cette semaine ; le CLI accepte des sessions bien plus longues, borne
# seulement par "le maximum global de la plateforme", historiquement 9-12h pour un GPU -- 5.5h
# reste confortablement en dessous). Relever ce plafond EXIGE en retour une sauvegarde
# PERIODIQUE (cf. CHECKPOINT_EVERY_SEC plus bas) : a 3h, perdre la session entiere a un bug non
# capture etait un risque acceptable ; a 5.5h, ce serait un pari bien plus couteux a perdre.
MAX_PROJECTED_HOURS = 5.5
CHECKPOINT_EVERY_SEC = 1800  # sauvegarde toutes les ~30 min, pas seulement en fin de boucle
QUICK_VAL_N = 150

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

md("""
## Split fige (identique au reste du pipeline) + checkpoint round-6

`REFERENCE_CKPT` sert de point de depart FIGE pour toute la campagne GRPO (jamais mis a jour
d'un round chaine a l'autre) et de point de depart INITIAL pour `policy` au tout premier round
(les rounds suivants reprennent `policy` depuis son propre dernier etat via `POLICY_CKPT`, s'il
existe parmi les datasets attaches).
""")

code(f"""
FROZEN_VAL_IDS = {FROZEN_VAL_IDS!r}
""")

code("""
BAD_IDS = {"79tMUVyfIdy3GzkG", "F8DYDDp2AvW9Dytw"}

train_full = pd.read_csv(f"{DATA_DIR}/Train.csv")
train_full.columns = [c.strip().lstrip("\\ufeff") for c in train_full.columns]
train_full = train_full[~train_full.ID.isin(BAD_IDS)]
val_df = train_full[train_full.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
train_df = train_full[~train_full.ID.isin(FROZEN_VAL_IDS)].reset_index(drop=True)
print("train:", len(train_df), " val:", len(val_df))

# "reference" identifie par la coexistence de training_meta.json (marqueur du checkpoint SFT
# round-6, pas un artefact GRPO) -- jamais ambigu meme si une "policy" GRPO est aussi attachee.
REFERENCE_CKPT = find_dir_with_all(["adapter_config.json", "training_meta.json"])
if REFERENCE_CKPT is None:
    raise FileNotFoundError("checkpoint de reference (round-6) introuvable -- verifier que le "
                             "dataset barbados-htr-qwen-lora-checkpoint-mirror est attache")
print("reference (fige, round-6) :", REFERENCE_CKPT)

# "policy" identifiee par grpo_policy_meta.json (marqueur ecrit UNIQUEMENT par CE notebook,
# jamais par le SFT) -- disambiguise sans dependre de l'ordre de parcours d'os.walk.
POLICY_CKPT = find_dir_with_all(["adapter_config.json", "grpo_policy_meta.json"])
print("policy precedente :", POLICY_CKPT or "aucune -- premier round, policy part de la reference")
""")

md("## Modele de base + DEUX adaptateurs nommes partageant les memes poids geles")

code("""
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map=None, attn_implementation="sdpa",
).to(DEVICE)

# "reference" : gele, JAMAIS entraine, sert d'ancre KL pour toute la campagne.
model = PeftModel.from_pretrained(base_model, REFERENCE_CKPT, adapter_name="reference",
                                   is_trainable=False)
for p in model.parameters():
    p.requires_grad = False

# "policy" : le SEUL adaptateur entrainable. Reprend son propre etat si un round precedent
# existe, sinon repart du meme point de depart que la reference (round-6 SFT).
model.load_adapter(POLICY_CKPT or REFERENCE_CKPT, adapter_name="policy", is_trainable=True)
for n, p in model.named_parameters():
    if "lora" in n and ".policy" in n:
        p.requires_grad = True

model.set_adapter("policy")
# gradient_checkpointing REACTIVE (v1 l'avait desactive par prudence -- a cause OOM au premier
# lancement reel : batch=4 en pleine resolution sans recalcul d'activations remplit les 15.89 Go
# du P100). Le risque initial ("le recalcul de checkpointing relit l'adaptateur ACTIF au moment
# du backward, qui pourrait etre 'reference' si on a bascule entre-temps") est ecarte par
# CONSTRUCTION dans grpo_step() : la reference y est desormais evaluee EN PREMIER, et plus rien
# ne rebascule l'adaptateur apres le forward policy -- au moment ou loss.backward() declenche le
# recalcul, l'adaptateur actif est encore "policy", exactement comme lors du forward original.
model.gradient_checkpointing_enable()
model.config.use_cache = False
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_total = sum(p.numel() for p in model.parameters())
print(f"parametres entrainables (adaptateur policy uniquement) : {n_train:,} / {n_total:,} "
      f"({100*n_train/n_total:.2f}%)")
""")

md("## Chargement image (identique a la production, pas d'augmentation -- une variable a la fois) + prompt")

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
## Logique GRPO -- copiee fidelement de `src/grpo.py` (28 tests unitaires locaux, tous OK,
avant l'ecriture de cette cellule) : recompense, avantage groupe-relatif, masquage des
sequences generees, KL. Pas de logique neuve non testee ici.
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

def cer(pred, ref):
    if len(ref) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return edit_distance(list(pred), list(ref)) / len(ref)

def wer(pred, ref):
    rw = ref.split()
    if len(rw) == 0:
        return 0.0 if len(pred.split()) == 0 else 1.0
    return edit_distance(pred.split(), rw) / len(rw)

def reward_from_text(pred, ref):
    return -(0.5 * cer(pred, ref) + 0.5 * wer(pred, ref))

def group_advantages(rewards, eps=1e-4):
    if rewards.numel() <= 1:
        return torch.zeros_like(rewards)
    std = rewards.std(unbiased=False)
    if std < eps:
        return torch.zeros_like(rewards)
    return (rewards - rewards.mean()) / (std + eps)

def build_labels_from_generated(gen_ids, prompt_len, pad_token_id, eos_token_id, ignore_index=-100):
    G, T = gen_ids.shape
    labels = gen_ids.clone()
    labels[:, :prompt_len] = ignore_index
    for g in range(G):
        tail = gen_ids[g, prompt_len:]
        eos_positions = (tail == eos_token_id).nonzero(as_tuple=True)[0]
        if len(eos_positions) == 0:
            continue
        first_eos = prompt_len + eos_positions[0].item()
        if first_eos + 1 < T:
            labels[g, first_eos + 1:] = ignore_index
    return labels

def sequence_logprobs(logits, labels, ignore_index=-100):
    mask = labels != ignore_index
    safe_labels = labels.clamp(min=0)
    logp = torch.log_softmax(logits.float(), dim=-1)
    token_logp = logp.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return token_logp * mask, mask

def grpo_policy_loss(policy_logp, mask, advantages):
    n_valid = mask.sum().clamp(min=1)
    weighted = advantages.unsqueeze(-1) * policy_logp
    return -weighted.sum() / n_valid

def kl_penalty(policy_logp, ref_logp, mask):
    n_valid = mask.sum().clamp(min=1)
    d = (ref_logp - policy_logp) * mask
    kl = torch.exp(d) - d - 1.0
    return (kl * mask).sum() / n_valid
''')

md("""
## Un pas GRPO pour UN exemple : echantillonne G completions (policy), calcule leurs
recompenses, reevalue policy (avec gradient) et reference (sans) en teacher-forcing, assemble
la perte. `num_return_sequences=G` partage l'encodage vision -- MEME mecanisme deja mesure
empiriquement dans notebooks/qwen_tta_temp (cout ~0.40x G appels separes).
""")

code("""
PAD_ID = processor.tokenizer.pad_token_id
EOS_ID = processor.tokenizer.eos_token_id
print(f"pad_token_id={PAD_ID}  eos_token_id={EOS_ID}"
      f"{'  (IDENTIQUES -- cas gere explicitement, cf. tests/test_grpo.py)' if PAD_ID == EOS_ID else ''}")


def grpo_step(image_id, target_text):
    enc = _encode(image_id)
    prompt_len = enc["input_ids"].shape[1]

    model.set_adapter("policy")
    model.eval()  # generation : pas de dropout, mais gradients desactives seulement via no_grad ici
    with torch.no_grad():
        gen_ids = model.generate(
            **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, num_beams=1,
            num_return_sequences=GROUP_SIZE, temperature=TEMPERATURE, top_p=TOP_P,
            no_repeat_ngram_size=6, pad_token_id=PAD_ID,
        )
    texts = [processor.decode(g[prompt_len:], skip_special_tokens=True).strip() for g in gen_ids]
    # .to(DEVICE) indispensable : policy_logp/mask (plus bas) sont sur CUDA -- un tenseur CPU
    # multiplie par un tenseur CUDA leve un RuntimeError des le premier appel reel (pas visible
    # dans les tests CPU purs de tests/test_grpo.py, qui ne melangent jamais deux devices).
    rewards = torch.tensor([reward_from_text(t, target_text) for t in texts],
                            dtype=torch.float32, device=DEVICE)
    advantages = group_advantages(rewards)

    labels = build_labels_from_generated(gen_ids, prompt_len, PAD_ID, EOS_ID)

    # pixel_values/image_grid_thw doivent etre repliques G fois : meme image, mais un forward
    # en batch=G (pas G forwards separes) pour rester coherent avec le cout deja mesure.
    pixel_values = enc["pixel_values"].repeat(GROUP_SIZE, 1)
    image_grid_thw = enc["image_grid_thw"].repeat(GROUP_SIZE, 1)
    # Derive de `labels` (deja teste, cf. tests/test_grpo.py), PAS d'un `gen_ids != PAD_ID`
    # independant : quand pad_token_id == eos_token_id (frequent chez Qwen), cette derniere
    # regle exclurait a tort le VRAI token EOS de l'attention (sa valeur == PAD_ID), l'empechant
    # de s'attendre lui-meme et corrompant exactement la position que labels designe comme
    # active. `labels != -100` reprend la meme frontiere "premiere occurrence d'EOS incluse,
    # padding ulterieur exclu" deja validee par les tests.
    attention_mask = (labels != -100) | (torch.arange(gen_ids.shape[1], device=DEVICE) < prompt_len)

    # ORDRE IMPORTANT (corrige apres un OOM au premier lancement reel, cf. STRATEGY.md) :
    # reference D'ABORD, policy EN DERNIER, et plus aucune bascule d'adaptateur ensuite dans
    # cette fonction. gradient_checkpointing_enable() recalcule le forward PENDANT le backward
    # en relisant l'adaptateur ACTIF a ce moment-la -- avec policy en dernier et aucun switch
    # apres, cet adaptateur est encore "policy" au moment ou l'appelant appelle loss.backward(),
    # exactement comme lors du forward original. Le forward reference (sans grad, activations
    # jamais retenues) est aussi liberé de memoire AVANT que policy n'alloue les siennes.
    model.set_adapter("reference")
    model.eval()
    with torch.no_grad():
        ref_out = model(input_ids=gen_ids, attention_mask=attention_mask,
                         pixel_values=pixel_values, image_grid_thw=image_grid_thw)
    ref_logp, mask_ref = sequence_logprobs(ref_out.logits, labels)

    model.set_adapter("policy")
    model.train()
    policy_out = model(input_ids=gen_ids, attention_mask=attention_mask,
                        pixel_values=pixel_values, image_grid_thw=image_grid_thw)
    policy_logp, mask = sequence_logprobs(policy_out.logits, labels)
    # Garanti par construction (meme `labels` passe aux deux appels de sequence_logprobs), mais
    # verifie explicitement quand meme : c'est exactement l'assertion presente dans la fonction
    # assemblee testee (src/grpo.py::grpo_loss) -- pas de raison de s'en ecarter ici.
    assert torch.equal(mask, mask_ref), "policy et reference ont masque des positions differentes"

    p_loss = grpo_policy_loss(policy_logp, mask, advantages)
    kl = kl_penalty(policy_logp, ref_logp.detach(), mask)
    loss = p_loss + KL_COEF * kl

    return loss, {
        "reward_mean": rewards.mean().item(), "reward_std": rewards.std().item(),
        "policy_loss": p_loss.item(), "kl": kl.item(), "texts": texts,
    }
""")

md("""
## Garde-fou d'avertissement (avant la boucle) : verifie sur 3 exemples que `grpo_step`
tourne sans exception, produit une perte finie et un gradient non-nul -- avant de s'engager
dans potentiellement des heures de boucle. Meme discipline que le smoke-test CUDA plus haut :
echouer vite et clairement plutot que de bruler un budget de session sur un bug structurel.
""")

code("""
# Le premier lancement reel (v2) a plante par OOM UNIQUEMENT sur des images de grande resolution
# native (>1.3 Mpx, contre <150 Kpx pour les 3 premieres lignes du CSV utilisees par le smoke-
# test initial) : tester seulement `head(3)` avait laisse ce cas passer inaperçu jusqu'a la
# boucle complete. On teste desormais AUSSI, explicitement, les images les plus lourdes du
# corpus (proxy : taille du fichier sur disque, rapide -- pas besoin de decoder les 3621 images
# pour ca), pour verifier le pire cas AVANT de s'engager dans la boucle plutot que de compter
# sur l'ordre du melange pour tomber dessus tot.
_sizes = sorted(((os.path.getsize(f"{IMAGE_DIR}/{i}.jpg"), i) for i in train_df.ID),
                 key=lambda t: -t[0])[:3]
print("images les plus lourdes du corpus (taille fichier) :",
      [(i, f"{s/1024:.0f}Ko") for s, i in _sizes])
smoke_ids = list(train_df.head(3).ID) + [i for _, i in _sizes]

print("=== smoke-test : 3 exemples normaux + 3 images les plus lourdes du corpus ===")
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
target_by_id = dict(zip(train_df.ID, train_df.Target.astype(str)))
for image_id in smoke_ids:
    target_text = target_by_id[image_id]
    loss, info = grpo_step(image_id, target_text)
    assert torch.isfinite(loss), f"perte non-finie sur {image_id} : {loss}"
    loss.backward()
    grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters()
                     if p.requires_grad and p.grad is not None)
    assert grad_norm > 0, f"gradient nul sur {image_id} -- rien n'a ete appris de cet exemple"
    optimizer.zero_grad()
    print(f"  {image_id} : reward_mean={info['reward_mean']:.3f}  kl={info['kl']:.4f}  "
          f"grad_norm={grad_norm:.2e}  OK")
    print(f"    cible    : {target_text!r}")
    print(f"    echantillons : {info['texts']}")
print("smoke-test reussi -- la boucle complete peut demarrer")
""")

md("""
## Sauvegarde factorisee : appelee PERIODIQUEMENT dans la boucle (toutes les
CHECKPOINT_EVERY_SEC) ET a la fin, pour ne jamais dependre d'une seule sauvegarde finale sur un
run de plusieurs heures -- une exception non capturee ou une coupure de session en cours de
route ne doit pas faire perdre tout le progres accumule.
""")

code("""
def save_policy_checkpoint(n_examples_so_far, avg_reward_so_far):
    policy_dir = f"{OUT_DIR}/grpo_policy"
    model.set_adapter("policy")
    model.save_pretrained(policy_dir, selected_adapters=["policy"])
    # IMPORTANT (verifie empiriquement en local, pas suppose) : save_pretrained(...,
    # selected_adapters=["policy"]) ecrit adapter_config.json dans UN SOUS-DOSSIER "policy/",
    # pas a la racine de policy_dir. Le marqueur de reprise chainee DOIT vivre au MEME endroit
    # qu'adapter_config.json, sinon la recherche du round suivant retrouverait le mauvais
    # dossier (un niveau trop haut) et load_adapter() echouerait a trouver adapter_config.json.
    adapter_subdir = f"{policy_dir}/policy"
    json.dump({"n_examples_this_round": n_examples_so_far, "avg_reward_this_round": avg_reward_so_far},
              open(f"{adapter_subdir}/grpo_policy_meta.json", "w"))
    return adapter_subdir
""")

md("## Boucle principale (chainee via `policy`, plafonnee en duree comme le SFT)")

code("""
t_start = t_last_ckpt = time.time()
total_reward = n_examples = n_opt_steps = n_skipped = fail_streak = 0
optimizer.zero_grad()

order = train_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
for i, row in enumerate(order.itertuples()):
    try:
        loss, info = grpo_step(row.ID, str(row.Target))
        (loss / GRAD_ACCUM).backward()
        fail_streak = 0
    except torch.cuda.OutOfMemoryError as exc:
        optimizer.zero_grad()  # purge tout gradient partiel de cet exemple avant de continuer
        torch.cuda.empty_cache()
        n_skipped += 1; fail_streak += 1
        # Diagnostic complet (taille native de l'image + message CUDA) : le premier OOM (v1)
        # n'avait laisse que l'ID en log, obligeant a reconstituer la cause a posteriori
        # (retrouver la taille des images en dehors du kernel). Autant le capturer ici.
        _h, _w = cv2.imread(f"{IMAGE_DIR}/{row.ID}.jpg", cv2.IMREAD_GRAYSCALE).shape
        print(f"  [OOM, exemple ignore] {row.ID} (image native {_h}x{_w}={_h*_w} px) : {exc}")
        if fail_streak >= 10:
            raise RuntimeError("10 OOM consecutifs -- probleme systematique (GROUP_SIZE ou "
                                "MAX_PIXELS trop eleves pour ce GPU), pas transitoire.")
        continue
    except Exception as exc:
        optimizer.zero_grad()
        n_skipped += 1; fail_streak += 1
        print(f"  [ECHEC, exemple ignore] {row.ID}: {exc}")
        if fail_streak >= 10:
            raise RuntimeError(f"10 echecs consecutifs (dernier : {exc}) -- arret plutot que "
                                "de continuer a l'aveugle sur un bug structurel.")
        continue

    total_reward += info["reward_mean"]
    n_examples += 1

    if n_examples % GRAD_ACCUM == 0:
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        optimizer.zero_grad()
        n_opt_steps += 1

    if n_examples % 40 == 0:
        elapsed_min = (time.time() - t_start) / 60
        proj_total_min = elapsed_min / n_examples * len(order)
        print(f"  {n_examples}/{len(order)} (ignores: {n_skipped})  "
              f"reward_moy {total_reward/n_examples:.4f}  kl {info['kl']:.4f}  "
              f"ecoule {elapsed_min:.1f}min  (epoch complete projetee a {proj_total_min:.1f}min "
              f"a ce rythme -- purement informatif)", flush=True)

    # BUG corrige (round precedent, meme code) : la condition d'arret comparait le temps
    # PROJETE POUR FINIR TOUT LE CORPUS au plafond, pas le temps REELLEMENT ECOULE. Finir les
    # 3621 exemples prenait ~8.8h quel que soit le plafond choisi (3h, 5.5h, peu importe) --
    # la boucle s'arretait donc systematiquement des la premiere verification (n=40), le
    # plafond n'ayant jamais eu la moindre chance de jouer son role. La bonne question pour un
    # budget de session en heures n'est PAS "le corpus entier tiendrait-il dans ce budget ?"
    # mais "le temps ecoule depasse-t-il le budget ?" -- c'est desormais ce qui est teste.
    if time.time() - t_start > MAX_PROJECTED_HOURS * 3600:
        print(f"ARRET : {(time.time()-t_start)/3600:.2f}h ecoulees >= plafond {MAX_PROJECTED_HOURS}h "
              f"-- on sauvegarde les {n_examples} exemples deja traites plutot que de continuer.")
        break

    if time.time() - t_last_ckpt > CHECKPOINT_EVERY_SEC:
        _saved_to = save_policy_checkpoint(n_examples, total_reward / max(n_examples, 1))
        t_last_ckpt = time.time()
        print(f"  [checkpoint intermediaire] {n_examples} exemples sauvegardes -> {_saved_to}",
              flush=True)

print(f"\\ntermine : {n_examples} exemples, {n_opt_steps} pas d'optimiseur, "
      f"{(time.time()-t_start)/60:.1f} min, reward moyenne {total_reward/max(n_examples,1):.4f}")
""")

md("## Sauvegarde finale de l'adaptateur `policy` (jamais `reference`, qui reste figee au round-6)")

code("""
adapter_subdir = save_policy_checkpoint(n_examples, total_reward / max(n_examples, 1))
print("sauvegarde finale :", adapter_subdir)
""")

md("""
## Validation complete (beam search, comme le SFT) -- comparable directement a la reference
round-6 (val final 0.1128) et au TTA-temperature (0.1117 sur ce meme sous-echantillon).
""")

code("""
NUM_BEAMS_EVAL = 4
LENGTH_PENALTY_EVAL = 0.8

@torch.no_grad()
def generate_text_beam(image_id):
    enc = _encode(image_id)
    out_ids = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                              num_beams=NUM_BEAMS_EVAL, length_penalty=LENGTH_PENALTY_EVAL,
                              no_repeat_ngram_size=6, pad_token_id=PAD_ID)
    return processor.decode(out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

model.set_adapter("policy")
model.eval()
sample = val_df.sample(min(QUICK_VAL_N, len(val_df)), random_state=0)
char_ed = char_len = word_ed = word_len = 0
for _, row in sample.iterrows():
    pred = generate_text_beam(row.ID)
    ref = str(row.Target)
    char_ed += edit_distance(list(pred), list(ref)); char_len += max(len(ref), 1)
    word_ed += edit_distance(pred.split(), ref.split()); word_len += max(len(ref.split()), 1)

c, w = char_ed / char_len, word_ed / word_len
print(f"policy GRPO (beam, {len(sample)} ech.)  CER {c:.4f}  WER {w:.4f}  final {0.5*c+0.5*w:.4f}")
print("reference round-6 SFT (meme protocole, 475 ech.) : CER 0.0546  WER 0.1710  final 0.1128")
""")

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "qwen_grpo" / "qwen_grpo.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out_path)
