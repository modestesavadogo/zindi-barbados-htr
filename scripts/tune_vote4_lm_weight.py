"""Cherche un gain GRATUIT (zero GPU, decode CPU seulement) a combiner avec le Qwen fulldata
record (0.903075), en testant deux leviers jamais essayes ENSEMBLE avec le vote actuel :

1. Elargir le corpus du LM caractere (order=6, backoff=0.7) aux 166 pseudo-labels, en plus des
   4096 lignes Train.csv -- les modeles s'entrainent deja sur ces 4262 lignes (entrainement
   integral), mais le LM de decodage n'a jamais ete refit dessus.
2. Re-optimiser W_QWEN (poids du Qwen dans le vote a 4) -- fixe a 2.5 depuis le round 5,
   jamais retune depuis.

Tout est mesure sur le Qwen de PRODUCTION (round7, val NON contamine -- le val fige n'a jamais
ete vu par ce checkpoint), donc la selection est valide. Protocole identique a
bootstrap_best_vote.py : moitie A pour choisir, moitie B (jamais vue pendant la selection) pour
confirmer via bootstrap. Si un gain survit, on l'applique tel quel a la combinaison avec le Qwen
fulldata record (dont le val EST contamine -- on ne peut donc QUE reprendre une config deja
validee ailleurs, pas en retuner une nouvelle directement dessus).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                                    # noqa: E402
from split import split_train_val, BAD_IDS                    # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance    # noqa: E402
from decode_lm import beam_search_lm                          # noqa: E402
from tta import consensus_vote                                # noqa: E402

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",      0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",       0.8, 0.0),
}
W_GRID = [2.0, 2.25, 2.5, 2.75, 3.0, 3.5]


def score(mapping, refs, ids):
    c, w = weighted_corpus_cer_wer([mapping[i] for i in ids], [refs[i] for i in ids])
    return 0.5 * c + 0.5 * w


def main():
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))

    pseudo_df = pd.read_csv(ROOT / "data/pseudo_labels.csv") if (ROOT / "data/pseudo_labels.csv").exists() else None
    if pseudo_df is None:
        for cand in ROOT.glob("notebooks/**/pseudo_labels.csv"):
            pseudo_df = pd.read_csv(cand)
            break
    assert pseudo_df is not None, "pseudo_labels.csv introuvable"
    print(f"pseudo-labels charges : {len(pseudo_df)} lignes")

    lm_orig = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())
    lm_plus = CharNgramLM(order=6, backoff=0.7).fit(
        tr.Target.astype(str).tolist() + pseudo_df.Target.astype(str).tolist()
    )
    print(f"LM orig  : {len(tr)} lignes")
    print(f"LM plus  : {len(tr) + len(pseudo_df)} lignes (train + pseudo-labels)")

    q = pd.read_csv(ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv")
    qwen_preds = dict(zip(q.ID, q.Target.fillna("").astype(str)))
    print(f"qwen (production, val NON contamine) : {len(qwen_preds)} predictions")

    def decode_all(lm):
        preds = {}
        for name, (d, alpha, beta) in CRNNS.items():
            vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
            data = np.load(ROOT / d / "val_logits.npz")
            preds[name] = {i: beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                              beta=beta, beam_width=24, top_k=8)
                           for i in data.files}
        return preds

    print("\ndecodage avec LM orig...")
    preds_orig = decode_all(lm_orig)
    print("decodage avec LM plus (train+pseudo)...")
    preds_plus = decode_all(lm_plus)

    ids = [i for i in ref if all(i in preds_orig[n] for n in CRNNS) and i in qwen_preds]
    print(f"\n{len(ids)} lignes val communes a tous les modeles")

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(ids))
    A = [ids[k] for k in perm[:len(ids) // 2]]
    B = [ids[k] for k in perm[len(ids) // 2:]]
    print(f"moitie A (selection) : {len(A)}   moitie B (confirmation, jamais vue) : {len(B)}")

    order = ["stackmix", "h128", "v13", "qwen"]
    baseline_weights = [1.0, 1.0, 1.0, 2.5]

    def build_vote(crnn_preds, w_qwen, ids_subset):
        weights = [1.0, 1.0, 1.0, w_qwen]
        return {i: consensus_vote([crnn_preds[n][i] for n in ["stackmix", "h128", "v13"]] + [qwen_preds[i]],
                                   weights=weights) for i in ids_subset}

    print("\n=== recherche sur A (LM orig/plus x W_QWEN) ===")
    results = []
    for lm_name, crnn_preds in [("orig", preds_orig), ("plus", preds_plus)]:
        for w in W_GRID:
            voted = build_vote(crnn_preds, w, A)
            s = score(voted, ref, A)
            results.append((s, lm_name, w))
            print(f"  LM={lm_name:5s} w_qwen={w:.2f}  final={s:.4f}")
    results.sort()
    best_s, best_lm, best_w = results[0]

    base_voted_A = build_vote(preds_orig, 2.5, A)
    base_s_A = score(base_voted_A, ref, A)
    print(f"\nbaseline (LM=orig, w=2.5) sur A : {base_s_A:.4f}")
    print(f"meilleure config sur A          : LM={best_lm} w_qwen={best_w}  final={best_s:.4f}"
          f"  ({(base_s_A - best_s) / base_s_A * 100:+.2f}%)")

    if (best_lm, best_w) == ("orig", 2.5):
        print("\n>>> La config actuelle est deja optimale sur A. Rien a changer.")
        return

    print(f"\n=== confirmation bootstrap sur B (jamais vu) ===")
    best_preds = preds_plus if best_lm == "plus" else preds_orig
    voted_base_B = build_vote(preds_orig, 2.5, B)
    voted_best_B = build_vote(best_preds, best_w, B)

    s_base_B = score(voted_base_B, ref, B)
    s_best_B = score(voted_best_B, ref, B)
    print(f"baseline sur B      : {s_base_B:.4f}")
    print(f"meilleure config B  : {s_best_B:.4f}  ({(s_base_B - s_best_B) / s_base_B * 100:+.2f}%)")

    def per_id_stats(mapping, ids_subset):
        char_ed = np.array([edit_distance(list(mapping[i]), list(ref[i])) for i in ids_subset])
        char_len = np.array([max(len(ref[i]), 1) for i in ids_subset])
        word_ed = np.array([edit_distance(mapping[i].split(), ref[i].split()) for i in ids_subset])
        word_len = np.array([max(len(ref[i].split()), 1) for i in ids_subset])
        return char_ed, char_len, word_ed, word_len

    ce_b, cl_b, we_b, wl_b = per_id_stats(voted_base_B, B)
    ce_n, cl_n, we_n, wl_n = per_id_stats(voted_best_B, B)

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
    print(f"\ngain observe (baseline - meilleure) : {(s_base_B - s_best_B):+.4f}")
    print(f"IC95% (bootstrap, n={n_boot}) : [{lo:+.4f}, {hi:+.4f}]")
    print(f"P(pas de gain ou pire) : {p_no_gain:.3f}")
    print(">>> SIGNIFICATIF" if lo > 0 else ">>> NON significatif (0 dans l'IC95%)")

    json.dump({"lm": best_lm, "w_qwen": best_w, "val_final_A": best_s, "val_final_B": s_best_B,
               "gain_B": s_base_B - s_best_B, "ci95": [float(lo), float(hi)], "p_no_gain": p_no_gain},
              open(ROOT / "notebooks/best_vote4_tune.json", "w"), indent=2)


if __name__ == "__main__":
    main()
