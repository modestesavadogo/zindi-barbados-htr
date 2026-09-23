"""Teste le vote AU NIVEAU MOT (consensus_vote_words) contre le vote caractere-par-caractere de
production (consensus_vote). Motive par un cas concret observe (ID=5qQyslLM4GClqCUn) : 2/3 CRNN
produisent le mot correct 'County', mais le vote caractere-par-caractere produit 'Country' a
cause du poids de Qwen (2.5) applique position par position -- un votant a poids fort peut
localement l'emporter meme quand la MAJORITE DES VOTANTS a le mot entier juste.

Le vote-mot ne peut choisir QUE parmi des mots deja proposes par au moins un des 4 modeles --
aucun risque d'introduire une correction externe/modernisee (contrairement a un LM generaliste).

Protocole standard : hold-out + bootstrap, poids choisis sur A, confirmes sur B.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                                    # noqa: E402
from split import split_train_val                             # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance    # noqa: E402
from decode_lm import beam_search_lm                          # noqa: E402
from tta import consensus_vote, consensus_vote_words           # noqa: E402

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",     0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",      0.8, 0.0),
}
QWEN_VAL = ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv"
W_GRID = [1.0, 1.5, 2.0, 2.5, 3.0]


def main():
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

    def hyps(i):
        return [crnn_preds[n][i] for n in CRNNS] + [qwen_preds[i]]

    def score(idx, mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in idx], [refs[i] for i in idx])
        return 0.5 * c + 0.5 * w

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common))
    A = [common[k] for k in perm[:len(common)//2]]
    B = [common[k] for k in perm[len(common)//2:]]
    print(f"moitie A (selection) : {len(A)}   moitie B (confirmation) : {len(B)}")

    print("\n=== Cas concret : ID=5qQyslLM4GClqCUn (County) ===")
    if "5qQyslLM4GClqCUn" in common:
        i = "5qQyslLM4GClqCUn"
        v_char = consensus_vote(hyps(i), weights=[1, 1, 1, 2.5])
        v_word = consensus_vote_words(hyps(i), weights=[1, 1, 1, 2.5])
        print(f"  vote caractere : {v_char[:60]!r}")
        print(f"  vote mot       : {v_word[:60]!r}")
        print(f"  reference      : {refs[i][:60]!r}")

    print("\n=== recherche du poids sur A (vote caractere vs vote mot) ===")
    results = []
    for kind in ["char", "word"]:
        for w in W_GRID:
            voted = {}
            for i in A:
                h = hyps(i)
                voted[i] = (consensus_vote if kind == "char" else consensus_vote_words)(h, weights=[1, 1, 1, w])
            s = score(A, voted)
            results.append((s, kind, w))
            print(f"  {kind:5s} w_qwen={w:.1f}  final={s:.4f}")
    results.sort()
    best_s, best_kind, best_w = results[0]

    base_voted_A = {i: consensus_vote(hyps(i), weights=[1, 1, 1, 2.5]) for i in A}
    base_s_A = score(A, base_voted_A)
    print(f"\nbaseline (char, w=2.5) sur A : {base_s_A:.4f}")
    print(f"meilleure config sur A       : {best_kind} w={best_w}  final={best_s:.4f}"
          f"  ({(base_s_A-best_s)/base_s_A*100:+.2f}%)")

    if best_s >= base_s_A:
        print("\n>>> Le vote-mot ne bat pas le vote caractere sur A. Pas de confirmation necessaire.")
        return

    print(f"\n=== confirmation bootstrap sur B (jamais vu) ===")
    base_voted_B = {i: consensus_vote(hyps(i), weights=[1, 1, 1, 2.5]) for i in B}
    best_voted_B = {}
    for i in B:
        h = hyps(i)
        best_voted_B[i] = (consensus_vote if best_kind == "char" else consensus_vote_words)(h, weights=[1, 1, 1, best_w])

    s_base_B = score(B, base_voted_B)
    s_best_B = score(B, best_voted_B)
    print(f"baseline sur B      : {s_base_B:.4f}")
    print(f"meilleure config B  : {s_best_B:.4f}  ({(s_base_B-s_best_B)/s_base_B*100:+.2f}%)")

    def per_id_stats(mapping, ids_subset):
        char_ed = np.array([edit_distance(list(mapping[i]), list(refs[i])) for i in ids_subset])
        char_len = np.array([max(len(refs[i]), 1) for i in ids_subset])
        word_ed = np.array([edit_distance(mapping[i].split(), refs[i].split()) for i in ids_subset])
        word_len = np.array([max(len(refs[i].split()), 1) for i in ids_subset])
        return char_ed, char_len, word_ed, word_len

    ce_b, cl_b, we_b, wl_b = per_id_stats(base_voted_B, B)
    ce_n, cl_n, we_n, wl_n = per_id_stats(best_voted_B, B)

    def final_vec(ce, cl, we, wl, idx):
        c = ce[idx].sum() / cl[idx].sum()
        w = we[idx].sum() / wl[idx].sum()
        return 0.5 * c + 0.5 * w

    n = len(B)
    n_boot = 2000
    rng2 = np.random.default_rng(7)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng2.integers(0, n, size=n)
        diffs[b] = final_vec(ce_b, cl_b, we_b, wl_b, idx) - final_vec(ce_n, cl_n, we_n, wl_n, idx)

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_no_gain = float((diffs <= 0).mean())
    print(f"\ngain observe : {(s_base_B - s_best_B):+.4f}")
    print(f"IC95% (bootstrap n={n_boot}) : [{lo:+.4f}, {hi:+.4f}]")
    print(f"P(pas de gain ou pire) : {p_no_gain:.3f}")
    print(">>> SIGNIFICATIF" if lo > 0 else ">>> NON significatif (0 dans l'IC95%)")

    json.dump({"kind": best_kind, "w_qwen": best_w, "val_final_A": best_s, "val_final_B": s_best_B,
               "gain_B": s_base_B - s_best_B, "ci95": [float(lo), float(hi)], "p_no_gain": p_no_gain},
              open(ROOT / "notebooks/best_word_vote.json", "w"), indent=2)


if __name__ == "__main__":
    main()
