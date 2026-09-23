"""Reprend la 5e tentative de restauration de casse (classifieur BERT, 92.2% de precision sur
texte VRAI mais -29.3% quand applique EN AVEUGLE aux vraies predictions -- cf. STRATEGY.md,
"piste FORMELLEMENT CLOSE") avec un changement structurel : n'appliquer la correction QUE sur
les mots ou le vote inter-modeles est DIVISE, jamais sur les mots ou les 4 modeles (3 CRNN +
Qwen) sont deja d'accord.

Diagnostic de l'echec precedent (deja etabli) : 57.8% des mots modifies etaient DEJA corrects
et ont ete casses par la correction -- un correcteur independant applique EN AVEUGLE sur des
mots ou le modele a deja raison degrade plus qu'il ne repare, meme si ce correcteur est
individuellement meilleur que le hasard.

Signal de confiance utilise : `consensus_vote_with_confidence` (src/tta.py) expose desormais la
fraction du poids total ayant vote pour le caractere gagnant a chaque position -- signal DEJA
present dans l'alignement du vote, jamais expose avant. Mappe en confiance par MOT (moyenne des
confiances caracteres du mot). Correction de casse appliquee uniquement aux mots sous un seuil.

Cout : zero GPU, decode + inference BERT CPU uniquement (modele deja entraine).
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

from lm import CharNgramLM                                    # noqa: E402
from split import split_train_val                             # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance    # noqa: E402
from decode_lm import beam_search_lm                          # noqa: E402
from tta import consensus_vote_with_confidence                # noqa: E402

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",     0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",      0.8, 0.0),
}
QWEN_VAL = ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv"
CASEMODEL_DIR = ROOT / "notebooks/kaggle_output_casemodel/casemodel_best"
LABELS = ["LOWER", "CAP", "OTHER"]

THRESHOLDS = [1.01, 0.95, 0.85, 0.75, 0.65, 0.55]  # 1.01 = corrige tout (reproduit l'ancien resultat)


def load_case_model():
    tok = BertTokenizerFast.from_pretrained(str(CASEMODEL_DIR))
    model = BertForTokenClassification.from_pretrained(str(CASEMODEL_DIR))
    model.eval()
    return tok, model


def restore_case_word(word):
    low = word.lower()
    return low  # placeholder, remplace par le vrai label plus bas


def classify_words(words, tok, model):
    if not words:
        return []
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
    return [word_label.get(i, "OTHER") for i in range(len(words))]


def word_confidences(text, char_conf):
    """Decoupe `text` en mots et calcule la confiance moyenne des caracteres de chaque mot,
    en suivant les offsets (text et char_conf doivent avoir la meme longueur)."""
    assert len(text) == len(char_conf), (len(text), len(char_conf))
    words, confs = [], []
    cur_word, cur_confs = [], []
    for ch, cf in zip(text, char_conf):
        if ch.isspace():
            if cur_word:
                words.append("".join(cur_word))
                confs.append(float(np.mean(cur_confs)))
                cur_word, cur_confs = [], []
        else:
            cur_word.append(ch)
            cur_confs.append(cf)
    if cur_word:
        words.append("".join(cur_word))
        confs.append(float(np.mean(cur_confs)))
    return words, confs


def restore_case_selective(text, char_conf, tok, model, threshold):
    words, confs = word_confidences(text, char_conf)
    if not words:
        return text
    labels = classify_words(words, tok, model)
    out_words = []
    for w, cf, label in zip(words, confs, labels):
        if cf >= threshold:
            out_words.append(w)  # vote deja confiant -- ne pas toucher
            continue
        low = w.lower()
        if label == "LOWER":
            out_words.append(low)
        elif label == "CAP":
            out_words.append(low[:1].upper() + low[1:] if low else low)
        else:
            out_words.append(w)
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

    print("calcul du vote4 + confiance par caractere...")
    v4_raw, v4_conf = {}, {}
    for i in common:
        hyps = [crnn_preds[n][i] for n in CRNNS] + [qwen_preds[i]]
        text, conf = consensus_vote_with_confidence(hyps, weights=[1.0, 1.0, 1.0, 2.5])
        v4_raw[i] = text
        v4_conf[i] = conf

    def score(idx, mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in idx], [refs[i] for i in idx])
        return 0.5 * c + 0.5 * w

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common))
    A = [common[k] for k in perm[:len(common)//2]]
    B = [common[k] for k in perm[len(common)//2:]]
    print(f"moitie A (selection du seuil) : {len(A)}   moitie B (confirmation) : {len(B)}")

    s_raw_A = score(A, v4_raw)
    print(f"\nvote4 brut sur A : {s_raw_A:.4f}\n")

    print("=== recherche du seuil sur A ===")
    results = []
    corrected_cache = {}
    for th in THRESHOLDS:
        corrected = {i: restore_case_selective(v4_raw[i], v4_conf[i], tok, model, th) for i in A}
        corrected_cache[th] = corrected
        s = score(A, corrected)
        n_changed = sum(1 for i in A if corrected[i] != v4_raw[i])
        results.append((s, th))
        print(f"  seuil={th:.2f}  final={s:.4f}  ({(s_raw_A-s)/s_raw_A*100:+.2f}%)  "
              f"lignes modifiees={n_changed}/{len(A)}")

    results.sort()
    best_s, best_th = results[0]
    print(f"\nmeilleur seuil sur A : {best_th}  final={best_s:.4f}  ({(s_raw_A-best_s)/s_raw_A*100:+.2f}%)")

    if best_s >= s_raw_A:
        print("\n>>> Aucun seuil ne bat le vote brut sur A. Pas de confirmation necessaire.")
        return

    print(f"\n=== confirmation bootstrap sur B (jamais vu), seuil={best_th} ===")
    v4_corrected_B = {i: restore_case_selective(v4_raw[i], v4_conf[i], tok, model, best_th) for i in B}
    s_raw_B = score(B, v4_raw)
    s_corr_B = score(B, v4_corrected_B)
    n_changed_B = sum(1 for i in B if v4_corrected_B[i] != v4_raw[i])
    print(f"vote4 brut sur B          : {s_raw_B:.4f}")
    print(f"vote4 + casse selective B : {s_corr_B:.4f}  ({(s_raw_B-s_corr_B)/s_raw_B*100:+.2f}%)  "
          f"lignes modifiees={n_changed_B}/{len(B)}")

    ce_raw = np.array([edit_distance(list(v4_raw[i]), list(refs[i])) for i in B])
    cl = np.array([max(len(refs[i]), 1) for i in B])
    we_raw = np.array([edit_distance(v4_raw[i].split(), refs[i].split()) for i in B])
    wl = np.array([max(len(refs[i].split()), 1) for i in B])
    ce_corr = np.array([edit_distance(list(v4_corrected_B[i]), list(refs[i])) for i in B])
    we_corr = np.array([edit_distance(v4_corrected_B[i].split(), refs[i].split()) for i in B])

    rng2 = np.random.default_rng(7)
    n = len(B)
    diffs = np.empty(2000)
    for b in range(2000):
        idx = rng2.integers(0, n, size=n)
        f_raw = 0.5 * (ce_raw[idx].sum() / cl[idx].sum()) + 0.5 * (we_raw[idx].sum() / wl[idx].sum())
        f_corr = 0.5 * (ce_corr[idx].sum() / cl[idx].sum()) + 0.5 * (we_corr[idx].sum() / wl[idx].sum())
        diffs[b] = f_raw - f_corr

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_no_gain = float((diffs <= 0).mean())
    print(f"\ngain observe : {(s_raw_B - s_corr_B):+.4f}")
    print(f"IC95% (bootstrap n=2000) : [{lo:+.4f}, {hi:+.4f}]")
    print(f"P(pas de gain ou pire) : {p_no_gain:.3f}")
    print(">>> SIGNIFICATIF" if lo > 0 else ">>> NON significatif (0 dans l'IC95%)")

    print("\n=== Exemples de mots corriges sur B (5 premiers) ===")
    shown = 0
    for i in B:
        if v4_corrected_B[i] != v4_raw[i] and shown < 5:
            print(f"  ID={i}")
            print(f"    avant : {v4_raw[i]!r}")
            print(f"    apres : {v4_corrected_B[i]!r}")
            print(f"    cible : {refs[i]!r}")
            shown += 1

    json.dump({"threshold": best_th, "val_final_A": best_s, "val_final_B": s_corr_B,
               "gain_B": s_raw_B - s_corr_B, "ci95": [float(lo), float(hi)], "p_no_gain": p_no_gain},
              open(ROOT / "notebooks/best_selective_case.json", "w"), indent=2)


if __name__ == "__main__":
    main()
