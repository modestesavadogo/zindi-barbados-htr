"""Teste une version RESTREINTE de la correction lexicale deja tentee et echouee (19% de
precision, cf. STRATEGY.md) : ne corriger QUE si le mot candidat est TRES FREQUENT dans le train
(>=20 occurrences) ET que le mot produit est RARE/absent (<=1 occurrence dans le train, donc pas
une variante d'epoque legitime deja vue) ET a distance d'edition 1. Motive par des exemples
concrets observes dans la meilleure soumission (vote4_qwen_fulldata_v16) : 'prsence' (jamais vu
dans le train) au lieu de 'presence' (tres frequent), 'hat' isole au lieu de 'that'.

Exclut tout token contenant '^' (marqueur d'abreviation d'epoque legitime, ex. w^th, S^t) pour
ne jamais toucher aux formes archaiques correctes deja bien documentees comme un piege cette
session (restauration de casse, 5 echecs).

Protocole standard : hold-out + bootstrap.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                                    # noqa: E402
from split import split_train_val                             # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance    # noqa: E402
from decode_lm import beam_search_lm                          # noqa: E402
from tta import consensus_vote                                # noqa: E402

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",     0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",      0.8, 0.0),
}
QWEN_VAL = ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv"

FREQ_THRESHOLD = 20   # le mot candidat de remplacement doit etre au moins ce frequent
RARE_THRESHOLD = 1    # le mot produit doit etre au plus ce frequent (quasi jamais vu)
MIN_LEN = 4


def build_freq_table(texts):
    counts = Counter()
    for t in texts:
        for w in t.split():
            if "^" in w or any(ch.isdigit() for ch in w):
                continue
            counts[w] += 1
    return counts


def fix_line(text, freq, common_words):
    words = text.split()
    out = []
    for w in words:
        clean = re.sub(r"[^A-Za-z]", "", w)
        if "^" in w or len(clean) < MIN_LEN or freq.get(w, 0) > RARE_THRESHOLD:
            out.append(w)
            continue
        best, best_d = None, 2
        for cand in common_words:
            if abs(len(cand) - len(clean)) > 1:
                continue
            d = edit_distance(list(clean.lower()), list(cand.lower()))
            if d <= 1 and d < best_d:
                best, best_d = cand, d
        if best is not None:
            # preserve la casse du premier caractere du mot original
            fixed = best[0].upper() + best[1:] if clean[:1].isupper() else best
            prefix = w[:len(w) - len(clean)] if not w.startswith(clean) else ""
            out.append(prefix + fixed if prefix else fixed)
        else:
            out.append(w)
    return " ".join(out)


def main():
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    freq = build_freq_table(tr.Target.astype(str).tolist())
    common_words = [w for w, c in freq.items() if c >= FREQ_THRESHOLD and len(w) >= MIN_LEN]
    print(f"vocabulaire frequent (>= {FREQ_THRESHOLD} occ., train seul) : {len(common_words)} mots")
    print(f"exemples : {common_words[:15]}")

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
    refs = {i: ref[i] for i in common}

    print("\ncalcul du vote4...")
    voted = {i: consensus_vote([crnn_preds[n][i] for n in CRNNS] + [qwen_preds[i]], weights=[1, 1, 1, 2.5])
             for i in common}

    print("application de la correction ciblee...")
    fixed = {i: fix_line(voted[i], freq, common_words) for i in common}

    n_changed = sum(1 for i in common if fixed[i] != voted[i])
    print(f"lignes modifiees : {n_changed}/{len(common)}")
    print("\n=== Exemples de corrections ===")
    shown = 0
    for i in common:
        if fixed[i] != voted[i] and shown < 15:
            print(f"  avant: {voted[i]!r}")
            print(f"  apres: {fixed[i]!r}")
            print(f"  cible: {refs[i]!r}")
            print()
            shown += 1

    def score(idx, mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in idx], [refs[i] for i in idx])
        return 0.5 * c + 0.5 * w

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common))
    B = [common[k] for k in perm[len(common)//2:]]

    s_raw_B = score(B, voted)
    s_fix_B = score(B, fixed)
    print(f"\nvote4 brut sur B      : {s_raw_B:.4f}")
    print(f"vote4 + correction B  : {s_fix_B:.4f}  ({(s_raw_B-s_fix_B)/s_raw_B*100:+.2f}%)")

    ce_raw = np.array([edit_distance(list(voted[i]), list(refs[i])) for i in B])
    cl = np.array([max(len(refs[i]), 1) for i in B])
    we_raw = np.array([edit_distance(voted[i].split(), refs[i].split()) for i in B])
    wl = np.array([max(len(refs[i].split()), 1) for i in B])
    ce_fix = np.array([edit_distance(list(fixed[i]), list(refs[i])) for i in B])
    we_fix = np.array([edit_distance(fixed[i].split(), refs[i].split()) for i in B])

    rng2 = np.random.default_rng(7)
    n = len(B)
    diffs = np.empty(2000)
    for b in range(2000):
        idx = rng2.integers(0, n, size=n)
        f_raw = 0.5 * (ce_raw[idx].sum() / cl[idx].sum()) + 0.5 * (we_raw[idx].sum() / wl[idx].sum())
        f_fix = 0.5 * (ce_fix[idx].sum() / cl[idx].sum()) + 0.5 * (we_fix[idx].sum() / wl[idx].sum())
        diffs[b] = f_raw - f_fix

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_no_gain = float((diffs <= 0).mean())
    print(f"\ngain observe : {(s_raw_B - s_fix_B):+.4f}")
    print(f"IC95% (bootstrap n=2000) : [{lo:+.4f}, {hi:+.4f}]")
    print(f"P(pas de gain ou pire) : {p_no_gain:.3f}")
    print(">>> SIGNIFICATIF" if lo > 0 else ">>> NON significatif (0 dans l'IC95%)")


if __name__ == "__main__":
    main()
