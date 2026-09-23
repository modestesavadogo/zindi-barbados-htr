"""Analyse la complementarite d'un nouveau modele (TrOCR ou TRIDIS fine-tune) avec le vote de
production (3 CRNN + Qwen round-6), et teste son integration dans un vote a 5.

Deux questions, dans l'ordre :
1. Le nouveau modele corrige-t-il des erreurs que Qwen (et le vote CRNN) ne corrigent pas ?
   P(nouveau correct | Qwen faux) est la statistique qui decide -- un modele individuellement
   plus faible mais fortement complementaire peut valoir plus qu'un modele plus fort mais
   redondant (deja observe cette session : h128 individuellement plus faible que v13, mais utile
   au vote a 3 par decorrelation de ses erreurs).
2. Integre dans un vote a 5 (3 CRNN + Qwen + nouveau), y a-t-il un gain reel sur le hold-out ?
   Poids choisi sur une moitie, mesure + bootstrap sur l'autre -- meme protocole que pour
   v8/v9/v10 et le vote pondere par confiance (tous deux non significatifs malgre un gain
   apparent), pour ne pas retomber dans le meme piege.

Usage : lancer une fois les predictions de validation du nouveau modele recuperees (ex.
notebooks/kaggle_output_trocr_ft/trocr_val_preds.csv ou .../tridis_val_preds.csv), avec le nom
du modele et le chemin en argument.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lm import CharNgramLM                   # noqa: E402
from split import split_train_val            # noqa: E402
from metrics import weighted_corpus_cer_wer, edit_distance  # noqa: E402
from decode_lm import beam_search_lm         # noqa: E402
from tta import consensus_vote               # noqa: E402

CRNNS = {
    "stackmix": ("notebooks/kaggle_output_stackmix", 0.8, 0.5),
    "h128":     ("notebooks/kaggle_output_h128",     0.8, 0.5),
    "v13":      ("notebooks/kaggle_output_v13",      0.8, 0.0),
}
QWEN_VAL = ROOT / "notebooks/kaggle_output_qwen_infer/qwen_val_preds.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="nom du nouveau modele (ex. trocr, tridis)")
    ap.add_argument("--preds", required=True, help="chemin vers ses predictions de validation (ID,Target)")
    args = ap.parse_args()

    new_preds_path = Path(args.preds)
    if not new_preds_path.exists():
        sys.exit(f"manquant : {new_preds_path}")

    new_df = pd.read_csv(new_preds_path)
    new_preds_all = dict(zip(new_df.ID, new_df.Target.fillna("").astype(str)))

    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    ref = dict(zip(va.ID, va.Target.astype(str)))
    lm = CharNgramLM(order=6, backoff=0.7).fit(tr.Target.astype(str).tolist())

    crnn_preds = {}
    for name, (d, alpha, beta) in CRNNS.items():
        vocab = json.load(open(ROOT / d / "vocab.json", encoding="utf-8"))
        data = np.load(ROOT / d / "val_logits.npz")
        crnn_preds[name] = {i: beam_search_lm(data[i].astype(np.float32), vocab, lm=lm, alpha=alpha,
                                               beta=beta, beam_width=24, top_k=8)
                             for i in new_preds_all if i in data.files}

    q = pd.read_csv(QWEN_VAL)
    qwen_preds = dict(zip(q.ID, q.Target.fillna("").astype(str)))

    common = [i for i in new_preds_all if all(i in crnn_preds[n] for n in CRNNS) and i in qwen_preds]
    print(f"{len(common)}/{len(new_preds_all)} IDs communs aux 3 CRNN + Qwen + {args.name}")
    if len(common) < 50:
        print("ATTENTION : echantillon commun petit (stackmix/h128 entraines avant l'exclusion "
              "des bad IDs, recoupement partiel connu) -- interpreter avec prudence.")

    refs = {i: ref[i] for i in common}

    def cer1(pred, r):
        return edit_distance(list(pred), list(r)) / max(len(r), 1)

    def is_wrong(pred, r):
        return pred.strip() != r.strip()

    # --- 1. Complementarite ---------------------------------------------------------------
    print(f"\n=== Complementarite {args.name} <-> Qwen (sur {len(common)} ex. communs) ===")
    qwen_wrong = [i for i in common if is_wrong(qwen_preds[i], refs[i])]
    new_wrong = [i for i in common if is_wrong(new_preds_all[i], refs[i])]
    print(f"Qwen se trompe sur {len(qwen_wrong)}/{len(common)} lignes (exact match)")
    print(f"{args.name} se trompe sur {len(new_wrong)}/{len(common)} lignes (exact match)")

    if qwen_wrong:
        fixed = sum(1 for i in qwen_wrong if not is_wrong(new_preds_all[i], refs[i]))
        print(f"P({args.name} correct | Qwen faux) = {fixed}/{len(qwen_wrong)} = {fixed/len(qwen_wrong)*100:.1f}%")
    if new_wrong:
        fixed_by_qwen = sum(1 for i in new_wrong if not is_wrong(qwen_preds[i], refs[i]))
        print(f"P(Qwen correct | {args.name} faux) = {fixed_by_qwen}/{len(new_wrong)} = {fixed_by_qwen/len(new_wrong)*100:.1f}%")

    both_wrong = set(qwen_wrong) & set(new_wrong)
    print(f"les deux se trompent ensemble sur {len(both_wrong)} lignes "
          f"({len(both_wrong)/max(len(qwen_wrong),1)*100:.1f}% des erreurs Qwen non recuperees)")

    # --- 2. Scores individuels + vote a 5 -------------------------------------------------
    def score(idx, mapping):
        c, w = weighted_corpus_cer_wer([mapping[i] for i in idx], [refs[i] for i in idx])
        return 0.5 * c + 0.5 * w

    print(f"\n=== Scores individuels (sur {len(common)} ex. communs) ===")
    for label, preds in [("Qwen round-6", qwen_preds)] + [(n, p) for n, p in crnn_preds.items()] + [(args.name, new_preds_all)]:
        print(f"  {label:15s} : {score(common, preds):.4f}")

    order4 = list(CRNNS) + ["qwen"]

    def vote4(idx, w_qwen=2.5):
        return {i: consensus_vote([crnn_preds[n][i] for n in CRNNS] + [qwen_preds[i]],
                                   weights=[1.0, 1.0, 1.0, w_qwen]) for i in idx}

    def vote5(idx, w_qwen, w_new):
        return {i: consensus_vote([crnn_preds[n][i] for n in CRNNS] + [qwen_preds[i], new_preds_all[i]],
                                   weights=[1.0, 1.0, 1.0, w_qwen, w_new]) for i in idx}

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(common))
    A = [common[k] for k in perm[:len(common)//2]]
    B = [common[k] for k in perm[len(common)//2:]]

    print(f"\n=== Vote a 5 (3 CRNN + Qwen + {args.name}) -- poids choisi sur A ({len(A)}), mesure sur B ({len(B)}) ===")
    cands = {}
    for w_qwen in (1.5, 2.0, 2.5, 3.0):
        for w_new in (0.5, 1.0, 1.5, 2.0, 2.5):
            cands[(w_qwen, w_new)] = vote5(A, w_qwen, w_new)
    best_key = min(cands, key=lambda k: score(A, cands[k]))
    print(f"poids choisis sur A : w_qwen={best_key[0]}, w_{args.name}={best_key[1]}")

    v4_B = vote4(B, 2.5)
    v5_B = vote5(B, *best_key)
    s4, s5 = score(B, v4_B), score(B, v5_B)
    print(f"vote4 (production)         sur B : {s4:.4f}")
    print(f"vote5 (+{args.name})       sur B : {s5:.4f}  ({(s4-s5)/s4*100:+.2f}%)")

    # Bootstrap par re-echantillonnage des IDs (vectorise, pas la version lente deja corrigee cette session)
    ce4 = np.array([edit_distance(list(v4_B[i]), list(refs[i])) for i in B]); cl4 = np.array([max(len(refs[i]),1) for i in B])
    we4 = np.array([edit_distance(v4_B[i].split(), refs[i].split()) for i in B]); wl4 = np.array([max(len(refs[i].split()),1) for i in B])
    ce5 = np.array([edit_distance(list(v5_B[i]), list(refs[i])) for i in B]); cl5 = cl4
    we5 = np.array([edit_distance(v5_B[i].split(), refs[i].split()) for i in B]); wl5 = wl4

    rng2 = np.random.default_rng(7)
    n = len(B)
    diffs = np.empty(2000)
    for b in range(2000):
        idx = rng2.integers(0, n, size=n)
        f4 = 0.5*(ce4[idx].sum()/cl4[idx].sum()) + 0.5*(we4[idx].sum()/wl4[idx].sum())
        f5 = 0.5*(ce5[idx].sum()/cl5[idx].sum()) + 0.5*(we5[idx].sum()/wl5[idx].sum())
        diffs[b] = f4 - f5  # positif = vote5 meilleur

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_no_gain = float((diffs <= 0).mean())
    print(f"\nIC95% du gain (bootstrap n=2000) : [{lo:+.4f}, {hi:+.4f}]")
    print(f"P(vote5 pas meilleur) : {p_no_gain:.3f}")
    if lo > 0:
        print(f">>> GAIN SIGNIFICATIF : integrer {args.name} au vote est justifie")
    else:
        print(f">>> NON significatif : ne pas integrer {args.name} sur cette seule preuve")


if __name__ == "__main__":
    main()
