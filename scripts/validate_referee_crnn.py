"""Un arbitre plus fort ? Sur le VAL propre (292 lignes, 7 candidats non contamines), compare l'arbitrage
actuel (referent = consensus de 3 CRNN : stackmix, h128, v13) a des referents construits avec PLUS de CRNN
(+v9, +v8, +xheight), tous disposant de logits val et test. Meme regle de selection (candidat le plus proche
du consensus des CRNN), meme vote final (3 CRNN de production + candidat choisi, poids 2.5) : on isole l'effet
du referent seul.
Reutilise le cache de decodage de validate_selection_rules.py ; decode les CRNN supplementaires au besoin.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                                   # noqa: E402
from split import split_train_val                            # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance   # noqa: E402
from decode_lm import beam_search_lm                         # noqa: E402
from tta import consensus_vote                               # noqa: E402

BASE3 = ["stackmix", "h128", "v13"]
EXTRA = {"v9": ("notebooks/kaggle_output_v9", 0.8, 0.5),
         "v8": ("notebooks/kaggle_output_v8", 0.8, 0.5),
         "xheight": ("notebooks/kaggle_output_xheight", 0.8, 0.0)}
CANDS = {
    "production":  "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv",
    "qwen7b":      "notebooks/kaggle_output_qwen7b_finetune/qwen7b_val_preds.csv",
    "pseudolabel": "notebooks/kaggle_output_qwen_pseudolabel/qwen_val_preds.csv",
    "qwen_old":    "notebooks/kaggle_output_qwen/qwen_val_preds.csv",
    "grpo":        "notebooks/kaggle_output_grpo_eval_r2/qwen_val_preds.csv",
    "tridis":      "notebooks/kaggle_output_tridis_recover/tridis_val_preds.csv",
    "trocr":       "notebooks/kaggle_output_trocr_final/trocr_val_preds.csv",
}
CACHE2 = ROOT / "scratchpad_cache_val_crnn_extra.pkl"


def main():
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    base = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
    common = list(base["v13"].keys())
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    extra = pickle.load(open(CACHE2, "rb")) if CACHE2.exists() else {}
    for name, (d, alpha, beta) in EXTRA.items():
        if name in extra:
            continue
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        z = np.load(ROOT / d / "val_logits.npz")
        ids = [i for i in common if i in z.files]
        print(f"decodage {name} ({len(ids)}/{len(common)} lignes)", flush=True)
        extra[name] = {i: beam_search_lm(z[i].astype(np.float32), vocab, lm=lm, alpha=alpha, beta=beta,
                                          beam_width=24, top_k=8) for i in ids}
        pickle.dump(extra, open(CACHE2, "wb"))
    crnn = {**base, **extra}

    cand = {}
    for k, p in CANDS.items():
        df = pd.read_csv(ROOT / p); df.columns = [c.strip() for c in df.columns]
        cand[k] = dict(zip(df.ID, df.Target.fillna("").astype(str)))
    common = [i for i in common if all(i in c for c in cand.values()) and all(i in crnn[n] for n in crnn)]
    print(f"{len(common)} lignes communes")

    def score(m, idx):
        c, w = weighted_corpus_cer_wer([m[i] for i in idx], [ref[i] for i in idx])
        return 0.5 * c + 0.5 * w

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common))
    A = [common[k] for k in perm[: len(common) // 2]]
    B = [common[k] for k in perm[len(common) // 2:]]

    variants = {"R3 (actuel)": BASE3, "R4 (+v9)": BASE3 + ["v9"], "R4b (+xheight)": BASE3 + ["xheight"],
                "R5 (+v9,+v8)": BASE3 + ["v9", "v8"], "R6 (+v9,v8,xheight)": BASE3 + ["v9", "v8", "xheight"]}
    outs = {}
    print(f"\n{'referent':22s} {'tout':>7s} {'moitie A':>9s} {'moitie B':>9s}   {'texte choisi seul':>18s}")
    for vn, members in variants.items():
        fin, raw = {}, {}
        for i in common:
            cons = consensus_vote([crnn[n][i] for n in members], weights=[1.0] * len(members))
            best = min(cand, key=lambda k: edit_distance(list(cand[k][i]), list(cons)))
            raw[i] = cand[best][i]
            fin[i] = consensus_vote([crnn[n][i] for n in BASE3] + [raw[i]], weights=[1, 1, 1, 2.5])
        outs[vn] = fin
        print(f"{vn:22s} {score(fin, common):7.4f} {score(fin, A):9.4f} {score(fin, B):9.4f}   {score(raw, common):18.4f}")

    def per_id(m, idx):
        ce = np.array([edit_distance(list(m[i]), list(ref[i])) for i in idx])
        cl = np.array([max(len(ref[i]), 1) for i in idx])
        we = np.array([edit_distance(m[i].split(), ref[i].split()) for i in idx])
        wl = np.array([max(len(ref[i].split()), 1) for i in idx])
        return ce, cl, we, wl

    def fin_v(t, ix):
        ce, cl, we, wl = t
        return 0.5 * ce[ix].sum() / cl[ix].sum() + 0.5 * we[ix].sum() / wl[ix].sum()

    usable = [v for v in variants if not v.startswith("R3")]
    best = min(usable, key=lambda v: score(outs[v], A))
    print(f"\nmeilleur referent sur A : {best}")
    base_t, new_t = per_id(outs["R3 (actuel)"], B), per_id(outs[best], B)
    r2, n = np.random.default_rng(7), len(B)
    d = np.array([fin_v(base_t, ix) - fin_v(new_t, ix) for ix in (r2.integers(0, n, n) for _ in range(2000))])
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"gain sur B (jamais vue) vs referent actuel : {score(outs['R3 (actuel)'], B) - score(outs[best], B):+.4f}")
    print(f"IC95% bootstrap : [{lo:+.4f}, {hi:+.4f}]   P(pas de gain) = {(d <= 0).mean():.3f}")
    print(">>> SIGNIFICATIF" if lo > 0 else ">>> non significatif")


if __name__ == "__main__":
    main()
