"""Teste le GAIN REEL du modele de restauration de casse (BERT, entraine separement via
notebooks/casemodel_finetune) sur la sortie du vote de production (vote4 : 3 CRNN + Qwen),
avec le meme protocole hold-out + bootstrap que pour TrOCR/TRIDIS -- l'accuracy de classification
per-mot (91.86% mesuree pendant l'entrainement) ne suffit pas a elle seule a decider : encore
faut-il verifier que l'appliquer a la sortie REELLEMENT DECODEE du vote (qui contient deja ses
propres erreurs de lettres, pas seulement de casse) ameliore la metrique finale, et pas seulement
sur les mots CORRECTEMENT reconnus.

Applique le modele mot par mot (lowercase le mot decode, classifie LOWER/CAP/OTHER, reconstruit)
sur les 475 lignes du val fige, compare au vote4 brut, avec poids choisi sur une moitie et
bootstrap sur l'autre (meme design que analyze_new_model_complementarity.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizerFast, BertForTokenClassification

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                   # noqa: E402
from split import split_train_val            # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance  # noqa: E402
from decode_lm import beam_search_lm         # noqa: E402
from tta import consensus_vote               # noqa: E402

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",     0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",      0.8, 0.0),
}
QWEN_VAL = ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv"
CASEMODEL_DIR = ROOT / "notebooks/kaggle_output_casemodel/casemodel_best"

LABELS = ["LOWER", "CAP", "OTHER"]


def load_case_model():
    tok = BertTokenizerFast.from_pretrained(str(CASEMODEL_DIR))
    model = BertForTokenClassification.from_pretrained(str(CASEMODEL_DIR))
    model.eval()
    return tok, model


def restore_case(text, tok, model):
    words = text.split()
    if not words:
        return text
    lower_words = [w.lower() for w in words]
    enc = tok(lower_words, is_split_into_words=True, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits[0]
    word_ids = enc.word_ids(batch_index=0)
    preds = logits.argmax(-1).tolist()
    word_label = {}
    for wid, p in zip(word_ids, preds):
        if wid is not None and wid not in word_label:
            word_label[wid] = LABELS[p]
    out_words = []
    for i, (orig, low) in enumerate(zip(words, lower_words)):
        label = word_label.get(i, "OTHER")
        if label == "LOWER":
            out_words.append(low)
        elif label == "CAP":
            out_words.append(low[:1].upper() + low[1:] if low else low)
        else:
            out_words.append(orig)  # OTHER : on garde la casse originale (pas de sur-correction)
    return " ".join(out_words)


def main():
    tok, model = load_case_model()
    print(f"modele de casse charge depuis {CASEMODEL_DIR}")

    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    crnn_preds = {}
    for name, (d, alpha, beta) in CRNNS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "val_logits.npz")
        crnn_preds[name] = {i: beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                               beta=beta, beam_width=24, top_k=8)
                             for i in data.files}

    q = pd.read_csv(QWEN_VAL)
    qwen_preds = dict(zip(q.ID, q.Target.fillna("").astype(str)))

    common = [i for i in ref if all(i in crnn_preds[n] for n in CRNNS) and i in qwen_preds]
    print(f"{len(common)} lignes communes (val fige)")
    refs = {i: ref[i] for i in common}

    def vote4(idx, w_qwen=2.5):
        return {i: consensus_vote([crnn_preds[n][i] for n in CRNNS] + [qwen_preds[i]],
                                   weights=[1.0, 1.0, 1.0, w_qwen]) for i in idx}

    print("calcul du vote4 (baseline, sans correction de casse)...")
    v4_raw = vote4(common, 2.5)

    print("application de la correction de casse a la sortie du vote4...")
    v4_corrected = {i: restore_case(v4_raw[i], tok, model) for i in common}

    def score(idx, mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in idx], [refs[i] for i in idx])
        return 0.5 * c + 0.5 * w

    print(f"\n=== Sur l'ensemble complet ({len(common)} lignes) ===")
    s_raw = score(common, v4_raw)
    s_corr = score(common, v4_corrected)
    print(f"vote4 brut                 : {s_raw:.4f}")
    print(f"vote4 + correction casse   : {s_corr:.4f}  ({(s_raw-s_corr)/s_raw*100:+.2f}%)")

    n_changed = sum(1 for i in common if v4_raw[i] != v4_corrected[i])
    print(f"lignes modifiees par la correction : {n_changed}/{len(common)} ({n_changed/len(common)*100:.1f}%)")

    # Exemples de corrections
    print("\n=== Exemples de lignes modifiees (5 premieres) ===")
    shown = 0
    for i in common:
        if v4_raw[i] != v4_corrected[i] and shown < 5:
            print(f"  ID={i}")
            print(f"    avant : {v4_raw[i]!r}")
            print(f"    apres : {v4_corrected[i]!r}")
            print(f"    cible : {refs[i]!r}")
            shown += 1

    print(f"\n=== Hold-out + bootstrap (protocole standard) ===")
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common))
    B = [common[k] for k in perm[len(common)//2:]]  # pas de poids a choisir ici (correction deterministe), juste mesure sur B pour coherence avec les autres analyses

    ce_raw = np.array([edit_distance(list(v4_raw[i]), list(refs[i])) for i in B]); cl = np.array([max(len(refs[i]),1) for i in B])
    we_raw = np.array([edit_distance(v4_raw[i].split(), refs[i].split()) for i in B]); wl = np.array([max(len(refs[i].split()),1) for i in B])
    ce_corr = np.array([edit_distance(list(v4_corrected[i]), list(refs[i])) for i in B])
    we_corr = np.array([edit_distance(v4_corrected[i].split(), refs[i].split()) for i in B])

    rng2 = np.random.default_rng(7)
    n = len(B)
    diffs = np.empty(2000)
    for b in range(2000):
        idx = rng2.integers(0, n, size=n)
        f_raw = 0.5*(ce_raw[idx].sum()/cl[idx].sum()) + 0.5*(we_raw[idx].sum()/wl[idx].sum())
        f_corr = 0.5*(ce_corr[idx].sum()/cl[idx].sum()) + 0.5*(we_corr[idx].sum()/wl[idx].sum())
        diffs[b] = f_raw - f_corr  # positif = correction meilleure

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_no_gain = float((diffs <= 0).mean())
    s_raw_B, s_corr_B = score(B, v4_raw), score(B, v4_corrected)
    print(f"vote4 brut         sur B ({len(B)}) : {s_raw_B:.4f}")
    print(f"vote4 + casse      sur B ({len(B)}) : {s_corr_B:.4f}  ({(s_raw_B-s_corr_B)/s_raw_B*100:+.2f}%)")
    print(f"IC95% du gain (bootstrap n=2000) : [{lo:+.4f}, {hi:+.4f}]")
    print(f"P(correction pas meilleure) : {p_no_gain:.3f}")
    if lo > 0:
        print(">>> GAIN SIGNIFICATIF : integrer la correction de casse est justifie")
    else:
        print(">>> NON significatif sur cette seule preuve")


if __name__ == "__main__":
    main()
