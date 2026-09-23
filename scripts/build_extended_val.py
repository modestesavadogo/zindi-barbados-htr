"""Decode v13 et xheight sur les 475 lignes du val fige (les deux seuls CRNN propres sur l'integralite du val --
stackmix/h128/v9/v8 ont une fuite sur 183/475 lignes, entraines avant l'exclusion finale des mauvais IDs, cf.
scripts/test_ensemble_3crnn.py). Ecrit data/ext_val_v13.csv et data/ext_val_xheight.csv (ID, Target) pour servir
de sources TEXTE propres sur les 183 lignes que le cache existant (scratchpad_cache_val_crnn.pkl, limite a 292)
ne couvre pas."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from split import split_train_val, BAD_IDS   # noqa: E402
from lm import CharNgramLM                     # noqa: E402
from decode_lm import beam_search_lm            # noqa: E402


def main():
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    lmm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())
    # stackmix/h128 : PAS decodes ici -- leur val_logits.npz ne couvre que 292/475 lignes du val fige actuel (ils
    # ont ete evalues sur un decoupage plus ancien, 512 lignes dont seulement 292 recoupent le val fige final) ;
    # les 183 lignes supplementaires n'existent simplement pas dans leurs logits, ce n'est pas une question de
    # contamination a contourner. Le cache existant (scratchpad_cache_val_crnn.pkl) couvre deja exactement ces
    # 292 lignes -- pas besoin de redecoder.
    for name, alpha, beta in (("v13", 0.8, 0.0), ("xheight", 0.8, 0.0)):
        vocab = json.load(open(ROOT / f"notebooks/kaggle_output_{name}/vocab.json", encoding="utf-8"))
        data = np.load(ROOT / f"notebooks/kaggle_output_{name}/val_logits.npz")
        ids = [i for i in va.ID if i in data.files]
        assert len(ids) == 475, len(ids)
        preds = {i: beam_search_lm(data[i].astype(np.float32), vocab, lm=lmm, alpha=alpha, beta=beta,
                                   beam_width=24, top_k=8) for i in ids}
        pd.DataFrame({"ID": ids, "Target": [preds[i] for i in ids]}).to_csv(ROOT / f"data/ext_val_{name}.csv", index=False)
        print(f"{name} : {len(ids)} lignes decodees -> data/ext_val_{name}.csv")


if __name__ == "__main__":
    main()
