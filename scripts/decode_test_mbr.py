"""Soumission par décodage MBR (Minimum Bayes Risk) sur les N-best combinés de 3 CRNN.

Principe : au lieu de choisir l'hypothèse la plus PROBABLE (top-1) ou de voter position par
position (ce qui peut fabriquer des chaînes incohérentes), on choisit l'hypothèse qui minimise
le RISQUE ATTENDU sous la métrique exacte de la compétition :

    y* = argmin_y  sum_y' P(y') * [0.5*CER(y,y') + 0.5*WER(y,y')]

où l'ensemble des candidats est l'union des N-best des trois modèles. On optimise donc
directement ce qui est noté, et non un proxy.

Ce qui motive l'approche (mesuré sur les 292 val propres) : le beam search de largeur 24 contient
la référence EXACTE dans 34.9% des cas, mais ne la classe en top-1 que dans 18.5% -- autrement
dit, pour 16.4% des lignes la bonne réponse est présente et jetée. L'oracle sur 24-best vaut
0.0865 contre 0.1195 en top-1, soit -27.6% de potentiel.

Aucun hyperparamètre n'est ajusté ici (comme le vote positionnel, et contrairement à la fusion
pondérée CRNN/Qwen qui s'était révélée non significative en hold-out).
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

BEAM, TOP_K, ORDER, BACKOFF = 24, 8, 6, 0.7
NBEST = 12
MODELS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",      0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",       0.8, 0.0),
}
OUT = ROOT / "submissions/crnn_mbr_v10.csv"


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


def metric_loss(y, y_ref):
    """La métrique de la compétition, entre deux hypothèses."""
    c = edit_distance(list(y), list(y_ref)) / max(len(y_ref), 1)
    w = edit_distance(y.split(), y_ref.split()) / max(len(y_ref.split()), 1)
    return 0.5 * c + 0.5 * w


def mbr_select(candidates):
    """candidates : liste de (texte, log_score). Renvoie le texte de risque attendu minimal."""
    if not candidates:
        return ""
    texts = [c[0] for c in candidates]
    sc = np.array([c[1] for c in candidates], dtype=np.float64)
    p = np.exp(sc - sc.max())
    p /= p.sum()
    best_text, best_risk = texts[0], None
    for k, y in enumerate(texts):
        risk = sum(p[j] * metric_loss(y, texts[j]) for j in range(len(texts)))
        if best_risk is None or risk < best_risk:
            best_risk, best_text = risk, y
    return best_text


def main():
    train_full = pd.read_csv(ROOT / "data/raw/Train.csv")
    train_full = train_full[~train_full.ID.isin(BAD_IDS)]
    print(f"LM ajusté sur {len(train_full)} lignes (bad labels exclus)")
    lm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(train_full.Target.astype(str).tolist())

    nbest, all_ids = {}, None
    for name, (d, alpha, beta) in MODELS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "test_logits.npz")
        ids = list(data.files)
        all_ids = ids if all_ids is None else all_ids
        print(f"{name:10s} : {len(ids)} lignes, extraction {NBEST}-best", flush=True)
        t0, out = time.time(), {}
        for n, i in enumerate(ids, 1):
            out[i] = beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                     beta=beta, beam_width=BEAM, top_k=TOP_K, return_nbest=NBEST)
            if n % 400 == 0:
                print(f"    {n}/{len(ids)} ({time.time()-t0:.0f}s)", flush=True)
        nbest[name] = out

    common = [i for i in all_ids if all(i in nbest[n] for n in MODELS)]
    print(f"\nsélection MBR sur {len(common)} lignes ({NBEST}x{len(MODELS)} candidats par ligne)")
    t0 = time.time()
    chosen = {}
    for n, i in enumerate(common, 1):
        pool = []
        for m in MODELS:
            pool += nbest[m][i]
        chosen[i] = mbr_select(pool)
        if n % 400 == 0:
            print(f"    {n}/{len(common)} ({time.time()-t0:.0f}s)", flush=True)

    sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv")
    sub = sample[["ID"]].copy()
    sub["Target"] = sub.ID.map(chosen).fillna("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT, index=False)

    print(f"\nécrit {OUT}")
    print(f"  lignes {len(sub)}  vides {int((sub.Target=='').sum())}  "
          f"longueur moyenne {sub.Target.str.len().mean():.1f}")
    for prev_name in ("crnn_ensemble3_v9.csv", "crnn_tta_v8.csv"):
        prev = pd.read_csv(ROOT / "submissions" / prev_name)
        m = sub.merge(prev, on="ID", suffixes=("_new", "_old"))
        diff = (m.Target_new.fillna("") != m.Target_old.fillna("")).sum()
        print(f"  diffère de {prev_name} sur {diff}/{len(m)} lignes ({diff/len(m)*100:.1f}%)")


if __name__ == "__main__":
    main()
