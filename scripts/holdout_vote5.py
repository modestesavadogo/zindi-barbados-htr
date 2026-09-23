"""Validation hold-out du vote a 5 (4 CRNN + Qwen), pour ne pas repeter le piege qui a deja
invalide une fusion : le poids doit etre choisi sur une moitie et mesure sur l'autre.
"""
import json
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, 'src')
from lm import CharNgramLM
from split import split_train_val
from metrics import weighted_corpus_cer_wer
from decode_lm import beam_search_lm
from tta import consensus_vote

CRNNS = {"stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
         "h128": ("notebooks/kaggle_output_h128", 0.8, 0.5),
         "v13": ("notebooks/kaggle_output_v13", 0.8, 0.0),
         "xheight": ("notebooks/kaggle_output_xheight", 0.8, 0.0)}
clean = [i for i in pd.read_csv('data/clean_eval_ids.csv').ID]
tr, va = split_train_val('data/raw/Train.csv')
ref = dict(zip(va.ID, va.Target.astype(str)))
lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())
preds = {}
for n, (d, a, b) in CRNNS.items():
    voc = json.load(open(f'{d}/vocab.json', encoding='utf-8'))
    dat = np.load(f'{d}/val_logits.npz')
    preds[n] = {i: beam_search_lm(dat[i].astype(np.float32), voc, lm=lm, alpha=a, beta=b,
                                   beam_width=24, top_k=8) for i in clean if i in dat.files}
q = pd.read_csv('notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv')
preds["qwen"] = dict(zip(q.ID, q.Target.fillna("").astype(str)))
ids = [i for i in clean if all(i in preds[n] for n in preds)]
refs = [ref[i] for i in ids]


def score_on(idx, plist):
    c, w = weighted_corpus_cer_wer([plist[k] for k in idx], [refs[k] for k in idx])
    return 0.5 * c + 0.5 * w


rng = np.random.default_rng(42)
perm = rng.permutation(len(ids))
A, B = perm[:len(ids) // 2], perm[len(ids) // 2:]
five = list(CRNNS) + ["qwen"]
cand = {w: [consensus_vote([preds[n][i] for n in five], weights=[1, 1, 1, 1, w]) for i in ids]
        for w in (1.5, 2.0, 2.5, 3.0, 3.5)}
v3_list = [consensus_vote([preds[n][i] for n in ["stackmix", "h128", "v13"]]) for i in ids]
v4_list = [consensus_vote([preds[n][i] for n in ["stackmix", "h128", "v13", "qwen"]],
                            weights=[1, 1, 1, 2.5]) for i in ids]

w_star = min(cand, key=lambda w: score_on(A, cand[w]))
print(f"poids choisi sur moitie A : {w_star}")
sB_v3, sB_v4, sB_v5 = score_on(B, v3_list), score_on(B, v4_list), score_on(B, cand[w_star])
print(f"moitie B : vote3 {sB_v3:.4f} | vote4(w=2.5) {sB_v4:.4f} | vote5(w={w_star}) {sB_v5:.4f}")
print(f"vote5 vs vote4 : {'GAIN' if sB_v5 < sB_v4 else 'PAS DE GAIN'} ({(sB_v4-sB_v5)/sB_v4*100:+.1f}%)")
print(f"vote5 vs vote3 : {'GAIN' if sB_v5 < sB_v3 else 'PAS DE GAIN'} ({(sB_v3-sB_v5)/sB_v3*100:+.1f}%)")
