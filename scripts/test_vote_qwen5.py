"""Re-teste le vote en incluant le Qwen du round 5 (0.1128), qui dépasse désormais les CRNN
individuels. Le vote à 4 avait échoué précédemment avec le Qwen du round 4 (0.1237) : la raison
invoquée -- votant trop faible -- n'existe plus, donc l'expérience mérite d'être refaite.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                   # noqa: E402
from split import split_train_val            # noqa: E402
from metrics import weighted_corpus_cer_wer  # noqa: E402
from decode_lm import beam_search_lm         # noqa: E402
from tta import consensus_vote               # noqa: E402

MODELS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",      0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",       0.8, 0.0),
}


def main():
    clean = [i for i in pd.read_csv(ROOT / "data/clean_eval_ids.csv").ID]
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    preds = {}
    for name, (d, alpha, beta) in MODELS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "val_logits.npz")
        preds[name] = {i: beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                          beta=beta, beam_width=24, top_k=8)
                        for i in clean if i in data.files}
    q = pd.read_csv(ROOT / "notebooks/kaggle_output_qwen_r5/qwen_val_preds.csv")
    preds["qwen5"] = dict(zip(q.ID, q.Target.astype(str)))

    ids = [i for i in clean if all(i in preds[n] for n in preds)]
    refs = [ref[i] for i in ids]

    def report(label, p):
        c, w = weighted_corpus_cer_wer(p, refs)
        f = 0.5 * c + 0.5 * w
        print(f"  {label:36s} CER {c:.4f}  WER {w:.4f}  final {f:.4f}", flush=True)
        return f

    print(f"{len(ids)} echantillons propres\n")
    for n in preds:
        report(f"{n} seul", [preds[n][i] for i in ids])

    print()
    v3 = report("vote 3 CRNN (soumis 0.885189)",
                 [consensus_vote([preds[n][i] for n in MODELS]) for i in ids])

    order = ["stackmix", "h128", "v13", "qwen5"]
    best = (v3, "vote 3 CRNN")
    for w in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
        f = report(f"vote 4 (qwen5 poids {w})",
                    [consensus_vote([preds[n][i] for n in order], weights=[1, 1, 1, w])
                     for i in ids])
        if f < best[0]:
            best = (f, f"vote 4 (poids {w})")

    # --- validation hold-out : poids choisi sur une moitie, mesure sur l'autre ---
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(ids))
    A, B = perm[:len(ids)//2], perm[len(ids)//2:]

    def score_on(idx_list, p_list):
        c, w_ = weighted_corpus_cer_wer([p_list[k] for k in idx_list],
                                        [refs[k] for k in idx_list])
        return 0.5 * c + 0.5 * w_

    cand = {w: [consensus_vote([preds[n][i] for n in order], weights=[1, 1, 1, w])
                for i in ids] for w in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)}
    v3_list = [consensus_vote([preds[n][i] for n in MODELS]) for i in ids]
    w_star = min(cand, key=lambda w: score_on(A, cand[w]))
    sB_v3, sB_v4 = score_on(B, v3_list), score_on(B, cand[w_star])
    print("\n--- HOLD-OUT ---")
    print(f"  poids choisi sur la moitie A : {w_star}")
    print(f"  moitie B : vote3 {sB_v3:.4f}  |  vote4(w={w_star}) {sB_v4:.4f}")
    print(f"  -> {'GAIN CONFIRME' if sB_v4 < sB_v3 else 'PAS DE GAIN'} "
          f"({(sB_v3-sB_v4)/sB_v3*100:+.1f}%)")

    print(f"\nmeilleur : {best[1]} -> {best[0]:.4f}")
    if best[1] != "vote 3 CRNN":
        print(f"  gain vs vote 3 CRNN : {v3-best[0]:+.4f} ({(v3-best[0])/v3*100:+.1f}%)")
    else:
        print("  -> ajouter Qwen n'apporte toujours rien")


if __name__ == "__main__":
    main()
