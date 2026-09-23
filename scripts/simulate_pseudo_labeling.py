"""Calibre les criteres de pseudo-labeling AVANT de toucher au vrai test set, en reutilisant le
jeu de validation fige (475 lignes) : aucun de nos modeles de production ne l'a jamais vu
pendant l'entrainement, et on CONNAIT deja les vraies reponses -- exactement la situation qu'on
veut simuler ("si ces lignes etaient du test non-etiquete, quelles pseudo-etiquettes aurait-on
retenues, et auraient-elles ete correctes ?"), sans aucun calcul GPU supplementaire.

Rejette une premiere idee plus naive (simuler en cachant une partie du train) : le CRNN dont on
a les logits sur tout le train l'a lui-meme deja vu pendant SON PROPRE entrainement -- sa
confiance dessus serait trompeuse (il peut "reconnaitre" au lieu de generaliser). Le val fige
est le bon substitut : genuinement jamais vu par les modeles evalues ici.

Deux signaux de confiance testes, seuls et combines :
1. ACCORD inter-architectures : vote CRNN (vote4 sans Qwen) vs Qwen, independamment entraines,
   architectures tres differentes (CTC vs VLM) -- peu de chances de partager le meme angle mort.
2. SCORE du beam search+LM (confiance du decodeur CRNN lui-meme).

Pour chaque critere/seuil : couverture (% des 475 lignes retenues) et precision (% des lignes
retenues dont la pseudo-etiquette est EXACTEMENT correcte, et separement a distance d'edition
<=1/<=2) -- pour choisir un seuil sur preuve, pas sur intuition, avant d'appliquer quoi que ce
soit au vrai test.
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
from metrics import edit_distance            # noqa: E402
from decode_lm import beam_search_lm         # noqa: E402
from tta import consensus_vote               # noqa: E402

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",     0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",      0.8, 0.0),
}
QWEN_VAL = ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv"


def main():
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    crnn_preds, crnn_scores = {}, {}
    for name, (d, alpha, beta) in CRNNS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "val_logits.npz")
        preds, scores = {}, {}
        for i in data.files:
            nbest = beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                    beta=beta, beam_width=24, top_k=8, return_nbest=1)
            preds[i], scores[i] = nbest[0]
        crnn_preds[name], crnn_scores[name] = preds, scores
        print(f"  {name:10s} decode ({len(preds)} ids)", flush=True)

    q = pd.read_csv(QWEN_VAL)
    qwen_preds = dict(zip(q.ID, q.Target.fillna("").astype(str)))

    common = [i for i in ref if all(i in crnn_preds[n] for n in CRNNS) and i in qwen_preds]
    print(f"\n{len(common)} lignes communes (val fige complet, aucune n'a ete vue en entrainement)")

    # "vote CRNN" (sans Qwen) : le signal purement CRNN, independant de Qwen pour le critere d'accord
    crnn_vote = {i: consensus_vote([crnn_preds[n][i] for n in CRNNS]) for i in common}
    # score de confiance CRNN : moyenne des 3 scores de beam+LM (normalisee par longueur pour
    # rester comparable entre lignes courtes et longues)
    def norm_score(i):
        return np.mean([crnn_scores[n][i] / max(len(crnn_preds[n][i]), 1) for n in CRNNS])
    conf_score = {i: norm_score(i) for i in common}

    def is_correct(pred, r, max_dist=0):
        return edit_distance(pred, r) <= max_dist

    # candidate "pseudo-label" retenue = le vote CRNN si accord avec Qwen, sinon rien
    exact_agree = {i: crnn_vote[i].strip() == qwen_preds[i].strip() for i in common}
    close_agree = {i: edit_distance(crnn_vote[i], qwen_preds[i]) <= 1 for i in common}

    def report(label, selected_ids):
        n = len(selected_ids)
        cov = n / len(common) * 100
        if n == 0:
            print(f"  {label:45s} couverture 0.0%  (aucune ligne selectionnee)")
            return
        exact = sum(is_correct(crnn_vote[i], ref[i], 0) for i in selected_ids) / n * 100
        d1 = sum(is_correct(crnn_vote[i], ref[i], 1) for i in selected_ids) / n * 100
        d2 = sum(is_correct(crnn_vote[i], ref[i], 2) for i in selected_ids) / n * 100
        print(f"  {label:45s} couverture {cov:5.1f}%  precision exacte {exact:5.1f}%  "
              f"(<=1 car. {d1:5.1f}%, <=2 car. {d2:5.1f}%)")

    print("\n=== Reference : sans aucun filtre (tout le val comme pseudo-etiquette) ===")
    report("aucun filtre (baseline)", common)

    print("\n=== Critere 1 seul : accord vote-CRNN <-> Qwen ===")
    report("accord EXACT", [i for i in common if exact_agree[i]])
    report("accord a <=1 caractere pres", [i for i in common if close_agree[i]])

    print("\n=== Critere 2 seul : score de confiance CRNN (percentiles) ===")
    scores_arr = np.array([conf_score[i] for i in common])
    for p in (50, 70, 80, 90):
        thresh = np.percentile(scores_arr, p)
        sel = [i for i in common if conf_score[i] >= thresh]
        report(f"score >= percentile {p}", sel)

    print("\n=== Combine : accord EXACT + score de confiance ===")
    for p in (0, 50, 70, 80):
        thresh = np.percentile(scores_arr, p)
        sel = [i for i in common if exact_agree[i] and conf_score[i] >= thresh]
        report(f"accord exact + score >= p{p}", sel)

    print("\n=== Combine : accord <=1 caractere + score de confiance ===")
    for p in (0, 50, 70, 80):
        thresh = np.percentile(scores_arr, p)
        sel = [i for i in common if close_agree[i] and conf_score[i] >= thresh]
        report(f"accord<=1 + score >= p{p}", sel)


if __name__ == "__main__":
    main()
