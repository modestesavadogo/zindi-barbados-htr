"""Vote a 5 (3 CRNN + Qwen3B + Qwen7B) sur le vrai test set, poids calibres dans
scripts/analyze_qwen7b_vote.py (choisis sur hold-out A, mesures sur B) : w_qwen3b=1.5,
w_qwen7b=2.0. NON significatif en interne (IC95% [-0.0113,+0.0042], P=0.820, penche negatif) --
soumis quand meme pour lecture leaderboard reelle, meme logique que TRIDIS/Qwen-pseudolabel
cette session : le hold-out interne (146 lignes) s'est trompe de sens au moins une fois deja
(Qwen-pseudolabel), donc une lecture reelle reste informative malgre un signal interne
defavorable.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM              # noqa: E402
from split import BAD_IDS               # noqa: E402
from decode_lm import beam_search_lm    # noqa: E402
from tta import consensus_vote          # noqa: E402

BEAM, TOP_K, ORDER, BACKOFF = 24, 8, 6, 0.7
W_QWEN3B = 1.5
W_QWEN7B = 2.0
MODELS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",      0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",       0.8, 0.0),
}
QWEN3B_SUB = ROOT / "notebooks/kaggle_output_qwen_infer/submission.csv"
QWEN7B_SUB = ROOT / "notebooks/kaggle_output_qwen7b_finetune/qwen7b_test_preds.csv"
OUT = ROOT / "submissions/vote5_qwen7b_v15.csv"


def main():
    if not QWEN3B_SUB.exists():
        sys.exit(f"manquant : {QWEN3B_SUB}")
    if not QWEN7B_SUB.exists():
        sys.exit(f"manquant : {QWEN7B_SUB}")

    train_full = pd.read_csv(ROOT / "data/raw/Train.csv")
    train_full = train_full[~train_full.ID.isin(BAD_IDS)]
    lm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(train_full.Target.astype(str).tolist())
    print(f"LM ajuste sur {len(train_full)} lignes")

    preds, all_ids = {}, None
    for name, (d, alpha, beta) in MODELS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "test_logits.npz")
        ids = list(data.files)
        all_ids = ids if all_ids is None else all_ids
        print(f"{name:10s} : decodage de {len(ids)} lignes", flush=True)
        t0, out = time.time(), {}
        for n, i in enumerate(ids, 1):
            out[i] = beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                     beta=beta, beam_width=BEAM, top_k=TOP_K)
            if n % 400 == 0:
                print(f"    {n}/{len(ids)} ({time.time()-t0:.0f}s)", flush=True)
        preds[name] = out

    q3 = pd.read_csv(QWEN3B_SUB)
    preds["qwen3b"] = dict(zip(q3.ID, q3.Target.fillna("").astype(str)))
    print(f"qwen3b : {len(preds['qwen3b'])} predictions chargees")

    q7 = pd.read_csv(QWEN7B_SUB)
    preds["qwen7b"] = dict(zip(q7.ID, q7.Target.fillna("").astype(str)))
    print(f"qwen7b : {len(preds['qwen7b'])} predictions chargees")

    order = ["stackmix", "h128", "v13", "qwen3b", "qwen7b"]
    weights = [1.0, 1.0, 1.0, W_QWEN3B, W_QWEN7B]
    common = [i for i in all_ids if all(i in preds[n] for n in order)]
    print(f"\nvote a 5 (poids qwen3b={W_QWEN3B}, qwen7b={W_QWEN7B}) sur {len(common)} lignes")
    voted = {i: consensus_vote([preds[n][i] for n in order], weights=weights) for i in common}

    sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv")
    sub = sample[["ID"]].copy()
    sub["Target"] = sub.ID.map(voted).fillna("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT, index=False)

    print(f"\necrit {OUT}")
    print(f"  lignes {len(sub)}  vides {int((sub.Target=='').sum())}  "
          f"longueur moyenne {sub.Target.str.len().mean():.1f}")
    prev = pd.read_csv(ROOT / "submissions/vote4_qwen_pseudolabel_v13.csv")
    m = sub.merge(prev, on="ID", suffixes=("_new", "_old"))
    diff = (m.Target_new.fillna("") != m.Target_old.fillna("")).sum()
    print(f"  differe du meilleur score actuel (v13) sur {diff}/{len(m)} lignes ({diff/len(m)*100:.1f}%)")


if __name__ == "__main__":
    main()
