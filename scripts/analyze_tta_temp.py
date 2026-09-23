"""Analyse (CPU pur) des resultats du kernel TTA-temperature Qwen des qu'ils sont recuperes.

Le kernel calcule deja un premier signal "self-consensus Qwen seul" (beam + k echantillons).
Ce script va plus loin : il integre ce self-consensus dans le vote de PRODUCTION (3 CRNN + Qwen)
a la place du simple beam Qwen, et mesure si ca ameliore vote4 -- avec le MEME protocole
hold-out que le reste de la session (poids choisi sur une moitie, mesure sur l'autre), pour ne
pas retomber dans le piege deja rencontre avec le vote pondere par confiance (+1% en apparence,
non significatif au bootstrap).

Usage : recuperer notebooks/kaggle_output_qwen_tta_temp/qwen_temp_tta_results.csv (sortie du
kernel modestesavadogomaths/barbados-htr-qwen-tta-temperature), puis lancer ce script.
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
from metrics import weighted_corpus_cer_wer  # noqa: E402
from decode_lm import beam_search_lm         # noqa: E402
from tta import consensus_vote               # noqa: E402

RESULTS_CSV = ROOT / "notebooks/kaggle_output_qwen_tta_temp/qwen_temp_tta_results.csv"

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",     0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",      0.8, 0.0),
}


def main():
    if not RESULTS_CSV.exists():
        sys.exit(f"manquant : {RESULTS_CSV}\n"
                  f"-> recuperer d'abord la sortie du kernel avec :\n"
                  f"   kaggle kernels output modestesavadogomaths/barbados-htr-qwen-tta-temperature "
                  f"-p notebooks/kaggle_output_qwen_tta_temp")

    res = pd.read_csv(RESULTS_CSV)
    sample_cols = [c for c in res.columns if c.startswith("sample")]
    print(f"{len(res)} lignes recuperees, {len(sample_cols)} echantillons/ligne max")
    print(f"cout mesure : beam {res.t_beam.mean():.2f}s/ligne, "
          f"sampling {res.t_sample.mean():.2f}s/ligne, "
          f"ratio {res.t_sample.sum()/res.t_beam.sum():.2f}x")

    ids = list(res.ID)
    refs = dict(zip(res.ID, res.Target.astype(str)))
    qwen_beam = dict(zip(res.ID, res.beam.fillna("").astype(str)))

    def hyps_for_row(r):
        return [r["beam"]] + [r[c] for c in sample_cols if pd.notna(r[c])]

    qwen_selfconsensus = {}
    for _, r in res.iterrows():
        qwen_selfconsensus[r["ID"]] = consensus_vote(hyps_for_row(r))

    # --- charge les 3 CRNN de production sur ces memes IDs ---------------------------------
    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    crnn_preds = {}
    for name, (d, alpha, beta) in CRNNS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "val_logits.npz")
        crnn_preds[name] = {i: beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                               beta=beta, beam_width=24, top_k=8)
                             for i in ids if i in data.files}

    common = [i for i in ids if all(i in crnn_preds[n] for n in CRNNS)]
    print(f"{len(common)}/{len(ids)} IDs couverts par les 3 CRNN de production")
    if len(common) < 30:
        print("ATTENTION : trop peu d'IDs communs pour une comparaison fiable (stackmix/h128 "
              "ont ete entraines avant l'exclusion des bad IDs -- recoupement partiel connu).")

    def score(idx, mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in idx], [refs[i] for i in idx])
        return 0.5 * c + 0.5 * w

    order = list(CRNNS) + ["qwen"]

    def vote4(idx, qwen_map, w_qwen=2.5):
        return {i: consensus_vote([crnn_preds[n][i] for n in CRNNS] + [qwen_map[i]],
                                   weights=[1.0, 1.0, 1.0, w_qwen])
                for i in idx}

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common))
    A = [common[k] for k in perm[:len(common) // 2]]
    B = [common[k] for k in perm[len(common) // 2:]]

    print(f"\n--- comparaison sur ces {len(common)} IDs (echantillon limite : {len(A)}/{len(B)} en A/B) ---")
    for label, qmap in (("beam seul (production actuelle)", qwen_beam),
                         ("self-consensus (beam+echantillons)", qwen_selfconsensus)):
        weights_to_try = (1.5, 2.0, 2.5, 3.0, 3.5)
        cands = {w: vote4(A, qmap, w) for w in weights_to_try}
        w_star = min(cands, key=lambda w: score(A, cands[w]))
        vB = vote4(B, qmap, w_star)
        print(f"  {label:38s} (w*={w_star})  score B = {score(B, vB):.4f}")

    print("\nRappel : vote4 production (3 CRNN + Qwen beam, w=2.5) sur le hold-out complet "
          "(292 ids) etait a 0.1008 -- cette comparaison porte sur un sous-ensemble beaucoup "
          f"plus petit ({len(common)} ids), donc plus bruite. A interpreter comme un premier "
          "signal, pas une decision definitive.")


if __name__ == "__main__":
    main()
