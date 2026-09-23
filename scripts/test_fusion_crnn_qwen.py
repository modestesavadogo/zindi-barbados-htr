"""Fusion CRNN + Qwen par vote positionnel, avec Qwen en ARBITRE.

Pourquoi pas un simple vote à 2 : avec deux votants, tout désaccord est une égalité 1-1 et c'est
le premier votant qui l'emporte systématiquement -- le résultat est alors identique à ce modèle
seul. C'est précisément l'échec du premier essai de ROVER.

Construction retenue : les N variantes TTA du CRNN votent chacune avec un poids 1 (elles créent
une vraie distribution positionnelle : là où le CRNN est sûr, elles sont unanimes ; là où il
hésite, elles se divisent), et Qwen vote avec un poids w réglable. Quand les variantes CRNN sont
unanimes, elles l'emportent ; quand elles se divisent, Qwen tranche. On balaye w pour trouver le
point où l'arbitrage aide sans écraser le CRNN.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lm import CharNgramLM                       # noqa: E402
from split import split_train_val                # noqa: E402
from metrics import weighted_corpus_cer_wer       # noqa: E402
from decode_lm import beam_search_lm              # noqa: E402
from tta import build_tta_variants, consensus_vote  # noqa: E402
from test_tta_crnn import CRNN, preprocess, TARGET_HEIGHT, ALPHA, BETA, BEAM, TOP_K  # noqa: E402

ORDER, BACKOFF = 6, 0.7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--variants", type=int, default=7)
    args = ap.parse_args()

    vocab = json.load(open(ROOT / "notebooks/kaggle_output_v13/vocab.json", encoding="utf-8"))
    model = CRNN(num_classes=len(vocab), img_height=TARGET_HEIGHT)
    model.load_state_dict(torch.load(ROOT / "notebooks/kaggle_output_v13/best_crnn.pt",
                                      map_location="cpu", weights_only=False))
    model.eval()

    tr, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
    lm = CharNgramLM(order=ORDER, backoff=BACKOFF).fit(tr.Target.astype(str).tolist())

    qwen = pd.read_csv(ROOT / "notebooks/kaggle_output_qwen_resume1/qwen_val_preds.csv")
    qwen_by_id = dict(zip(qwen.ID, qwen.Target.astype(str)))

    va = va[va.ID.isin(qwen_by_id)].head(args.n)
    print(f"fusion sur {len(va)} échantillons val (communs CRNN v13 / Qwen), "
          f"{args.variants} variantes TTA CRNN\n")

    crnn_hyps_all, qwen_preds, refs, crnn_base = [], [], [], []
    t0 = time.time()
    for n, row in enumerate(va.itertuples(), 1):
        raw = cv2.imread(f"{ROOT}/data/kaggle_dataset/images/{row.ID}.jpg", cv2.IMREAD_GRAYSCALE)
        raw = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(raw)
        hyps = []
        for variant in build_tta_variants(raw, n_variants=args.variants, seed=n):
            x = torch.from_numpy(preprocess(variant)).unsqueeze(0).unsqueeze(0)
            with torch.no_grad():
                logits = model(x)[:, 0, :].numpy().astype(np.float32)
            hyps.append(beam_search_lm(logits, vocab, lm=lm, alpha=ALPHA, beta=BETA,
                                        beam_width=BEAM, top_k=TOP_K))
        crnn_hyps_all.append(hyps)
        crnn_base.append(hyps[0])
        qwen_preds.append(qwen_by_id[row.ID])
        refs.append(str(row.Target))
        if n % 25 == 0:
            print(f"  {n}/{len(va)}  ({time.time()-t0:.0f}s)")

    import pickle
    with open(ROOT / "notebooks/fusion_cache.pkl", "wb") as f:
        pickle.dump({"ids": va.ID.tolist(), "crnn_hyps": crnn_hyps_all,
                     "qwen": qwen_preds, "refs": refs}, f)
    print("cache ecrit -> notebooks/fusion_cache.pkl")

    def report(name, preds):
        c, w = weighted_corpus_cer_wer(preds, refs)
        print(f"  {name:34s} CER {c:.4f}  WER {w:.4f}  final {0.5*c+0.5*w:.4f}")
        return 0.5 * c + 0.5 * w

    print("\n--- références individuelles ---")
    base = report("CRNN seul (sans TTA)", crnn_base)
    report("Qwen seul", qwen_preds)
    tta_only = report("CRNN + TTA (sans Qwen)", [consensus_vote(h) for h in crnn_hyps_all])

    print("\n--- fusion CRNN-TTA + Qwen arbitre (balayage du poids) ---")
    best = None
    for w_qwen in [2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0]:
        fused = []
        for hyps, qp in zip(crnn_hyps_all, qwen_preds):
            weights = [1.0] * len(hyps) + [w_qwen]
            fused.append(consensus_vote(hyps + [qp], weights=weights))
        f = report(f"w_qwen={w_qwen}", fused)
        if best is None or f < best[0]:
            best = (f, w_qwen, fused)

    print(f"\nmeilleure fusion : w_qwen={best[1]}  final {best[0]:.4f}")
    print(f"vs CRNN seul {base:.4f}  |  vs CRNN+TTA {tta_only:.4f}")
    if best[0] < min(base, tta_only):
        gain = min(base, tta_only) - best[0]
        print(f">>> GAIN RÉEL : {gain:.4f} absolu ({gain/min(base,tta_only)*100:.1f}% relatif)")
    else:
        print(">>> pas de gain par rapport au meilleur composant seul")

    pd.DataFrame({"ID": va.ID.tolist(), "ref": refs, "crnn": crnn_base,
                   "qwen": qwen_preds, "fused": best[2]}).to_csv(
        ROOT / "notebooks/fusion_val_predictions.csv", index=False)


if __name__ == "__main__":
    main()
