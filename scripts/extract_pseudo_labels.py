"""Applique les criteres de pseudo-labeling CALIBRES sur le val fige (voir
simulate_pseudo_labeling.py : accord-EXACT vote-CRNN<->Qwen + confiance>=percentile70 ->
100% precision a <=2 caracteres, 11% de couverture, sur 475 lignes val) au VRAI test set
(1374 lignes non-etiquetees).

Important : le seuil de confiance est calcule comme une VALEUR ABSOLUE sur le val fige (pas
recalcule en percentile sur le test), pour preserver le sens de la calibration -- recalculer un
percentile sur le test changerait silencieusement le seuil si la distribution de difficulte du
test differe de celle du val.

Pseudo-etiquette retenue = le VOTE CRNN (3 CRNN, sans Qwen) sur les lignes ou il est d'accord
EXACT avec Qwen ET au-dessus du seuil de confiance -- exactement le critere valide sur le val.

Ecrit data/pseudo_labels.csv (ID, Target, confidence) pour inspection manuelle AVANT tout
reentrainement (principe de rigueur du projet : verifier visuellement avant de faire confiance).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                   # noqa: E402
from split import split_train_val, BAD_IDS   # noqa: E402
from metrics import edit_distance            # noqa: E402
from decode_lm import beam_search_lm         # noqa: E402
from tta import consensus_vote               # noqa: E402

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",     0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",      0.8, 0.0),
}
QWEN_VAL = ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv"
QWEN_TEST = ROOT / "notebooks/kaggle_output_qwen_infer/submission.csv"
OUT = ROOT / "data/pseudo_labels.csv"
CONF_PERCENTILE = 70


def decode_all(ids_source, crnn_dirs, lm):
    """Decode toutes les lignes des 3 CRNN, retourne {name: {id: (pred, score)}}."""
    out = {}
    for name, (d, alpha, beta) in crnn_dirs.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / f"{ids_source}_logits.npz")
        preds, scores = {}, {}
        for i in data.files:
            nbest = beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                    beta=beta, beam_width=24, top_k=8, return_nbest=1)
            preds[i], scores[i] = nbest[0]
        out[name] = (preds, scores)
        print(f"  {name:10s} decode ({len(preds)} ids)", flush=True)
    return out


def main():
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    # --- 1. Recalibrer le seuil de confiance EN VALEUR ABSOLUE sur le val fige -----------
    print("=== Recalibration du seuil (val fige, pour obtenir la valeur absolue) ===")
    val_decoded = decode_all("val", CRNNS, lm)
    val_ids = set(val_decoded["stackmix"][0]) & set(val_decoded["h128"][0]) & set(val_decoded["v13"][0])
    val_ids = [i for i in val_ids if i in ref]

    q_val = pd.read_csv(QWEN_VAL)
    qwen_val_preds = dict(zip(q_val.ID, q_val.Target.fillna("").astype(str)))
    val_ids = [i for i in val_ids if i in qwen_val_preds]

    val_crnn_vote = {i: consensus_vote([val_decoded[n][0][i] for n in CRNNS]) for i in val_ids}
    val_conf = {i: np.mean([val_decoded[n][1][i] / max(len(val_decoded[n][0][i]), 1) for n in CRNNS])
                for i in val_ids}
    threshold = float(np.percentile([val_conf[i] for i in val_ids], CONF_PERCENTILE))
    print(f"seuil de confiance (percentile {CONF_PERCENTILE} sur val, {len(val_ids)} lignes) : {threshold:.4f}")

    val_exact_agree = {i: val_crnn_vote[i].strip() == qwen_val_preds[i].strip() for i in val_ids}
    val_selected = [i for i in val_ids if val_exact_agree[i] and val_conf[i] >= threshold]
    exact = sum(edit_distance(val_crnn_vote[i], ref[i]) == 0 for i in val_selected)
    d2 = sum(edit_distance(val_crnn_vote[i], ref[i]) <= 2 for i in val_selected)
    print(f"verification sur val (doit matcher simulate_pseudo_labeling.py) : "
          f"couverture {len(val_selected)}/{len(val_ids)} ({len(val_selected)/len(val_ids)*100:.1f}%)  "
          f"precision exacte {exact/max(len(val_selected),1)*100:.1f}%  "
          f"<=2 car. {d2/max(len(val_selected),1)*100:.1f}%")

    # --- 2. Appliquer au VRAI test set ------------------------------------------------------
    print("\n=== Decodage du test set (1374 lignes) ===")
    test_decoded = decode_all("test", CRNNS, lm)
    test_ids = set(test_decoded["stackmix"][0]) & set(test_decoded["h128"][0]) & set(test_decoded["v13"][0])

    q_test = pd.read_csv(QWEN_TEST)
    qwen_test_preds = dict(zip(q_test.ID, q_test.Target.fillna("").astype(str)))
    test_ids = [i for i in test_ids if i in qwen_test_preds]
    print(f"{len(test_ids)} lignes test communes aux 3 CRNN + Qwen")

    test_crnn_vote = {i: consensus_vote([test_decoded[n][0][i] for n in CRNNS]) for i in test_ids}
    test_conf = {i: np.mean([test_decoded[n][1][i] / max(len(test_decoded[n][0][i]), 1) for n in CRNNS])
                 for i in test_ids}
    test_exact_agree = {i: test_crnn_vote[i].strip() == qwen_test_preds[i].strip() for i in test_ids}

    selected = [i for i in test_ids if test_exact_agree[i] and test_conf[i] >= threshold]
    print(f"\npseudo-labels retenus (accord exact + confiance>={threshold:.4f}) : "
          f"{len(selected)}/{len(test_ids)} ({len(selected)/len(test_ids)*100:.1f}%)")

    out_df = pd.DataFrame({
        "ID": selected,
        "Target": [test_crnn_vote[i] for i in selected],
        "confidence": [test_conf[i] for i in selected],
    }).sort_values("confidence", ascending=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT, index=False)
    print(f"ecrit {OUT}")

    print("\n=== Echantillon pour inspection manuelle (10 lignes, confiance decroissante) ===")
    for _, row in out_df.head(10).iterrows():
        print(f"  ID={row.ID}  conf={row.confidence:.4f}")
        print(f"    CRNN vote : {row.Target!r}")
        print(f"    Qwen      : {qwen_test_preds[row.ID]!r}  (doit etre identique par construction)")


if __name__ == "__main__":
    main()
