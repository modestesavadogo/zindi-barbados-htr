"""Teste un vote elargi : 4 CRNN (stackmix, h128, v13, xheight) + Qwen round 5.

Le CRNN x-height est individuellement MOINS BON que v13 (0.1226 contre 0.1175), mais c'est
exactement le cas de h128 (0.1214 contre 0.1195 pour v13) qui contribue pourtant au vote a 3 :
un votant plus faible peut apporter de la diversite utile des lors que ses erreurs sont
decorrelees de celles des autres.

Interet supplementaire : 4 CRNN + Qwen = 5 votants, nombre IMPAIR. Le vote a 4 souffrait des
egalites 2-2 tranchees arbitrairement, ce qui obligeait a regler finement le poids de Qwen
(optimum etroit 1.5-3.0). Avec 5 votants a poids egaux, une majorite stricte existe toujours.

Evaluation sur les 292 IDs communs a toutes les validations (stackmix et h128 ayant ete
entraines avant l'exclusion des bad IDs, 183 des 475 IDs du val fige sont dans LEUR train).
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

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",      0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",       0.8, 0.0),
    "xheight":  ("notebooks/kaggle_output_xheight",   0.8, 0.0),
}


def main():
    clean = [i for i in pd.read_csv(ROOT / "data/clean_eval_ids.csv").ID]
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    preds = {}
    for name, (d, alpha, beta) in CRNNS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "val_logits.npz")
        preds[name] = {i: beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                          beta=beta, beam_width=24, top_k=8)
                        for i in clean if i in data.files}
        print(f"{name:10s} decode ({len(preds[name])} ids)", flush=True)
    q = pd.read_csv(ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv")
    preds["qwen"] = dict(zip(q.ID, q.Target.fillna("").astype(str)))

    ids = [i for i in clean if all(i in preds[n] for n in preds)]
    refs = [ref[i] for i in ids]

    def report(label, p):
        c, w = weighted_corpus_cer_wer(p, refs)
        f = 0.5 * c + 0.5 * w
        print(f"  {label:38s} CER {c:.4f}  WER {w:.4f}  final {f:.4f}", flush=True)
        return f

    print(f"\n{len(ids)} echantillons propres\n--- modeles seuls ---")
    for n in preds:
        report(f"{n} seul", [preds[n][i] for i in ids])

    print("\n--- votes ---")
    c3 = ["stackmix", "h128", "v13"]
    v3 = report("vote 3 CRNN (soumis 0.885189)",
                 [consensus_vote([preds[n][i] for n in c3]) for i in ids])
    report("vote 4 CRNN (avec xheight)",
            [consensus_vote([preds[n][i] for n in CRNNS]) for i in ids])
    v4q = report("vote 4 = 3 CRNN + qwen (w=2.5)",
                  [consensus_vote([preds[n][i] for n in c3 + ["qwen"]],
                                   weights=[1, 1, 1, 2.5]) for i in ids])
    five = list(CRNNS) + ["qwen"]
    v5 = report("VOTE 5 (4 CRNN + qwen, poids egaux)",
                 [consensus_vote([preds[n][i] for n in five]) for i in ids])
    for w in (1.5, 2.0, 2.5):
        report(f"vote 5 (qwen poids {w})",
                [consensus_vote([preds[n][i] for n in five], weights=[1, 1, 1, 1, w])
                 for i in ids])

    print(f"\nreference vote3 {v3:.4f} | vote4+qwen {v4q:.4f} | vote5 {v5:.4f}")


if __name__ == "__main__":
    main()
