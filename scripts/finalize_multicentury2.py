"""Automatise l'apres-run de multicentury run 2 : une seule commande.
    python scripts/finalize_multicentury2.py            # valide, mesure en CV, construit v39 SI gain CV >= +0.002
    python scripts/finalize_multicentury2.py --dry      # valide et mesure seulement
Attend notebooks/kaggle_output_multicentury_ft2/mc2_val_preds.csv et mc2_test_preds.csv.
Etapes : (1) score brut val du run 2 (critere <= 0.110) ; (2) CV du reranker a 7 vs 8 candidats (+ mc2) sur les 292 lignes propres ;
(3) si gain >= +0.002 : construit submissions/vote4_compliant_rerank_mc2_v39.csv (meme vote final, reranker appris a 8 candidats)."""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
D = ROOT / "notebooks/kaggle_output_multicentury_ft2"
DRY = "--dry" in sys.argv
for f in ("mc2_val_preds.csv", "mc2_test_preds.csv"):
    if not (D / f).exists():
        sys.exit(f"manquant : {D / f}  (telecharger les sorties du kernel multicentury-ft2 dans ce dossier)")

# (0) rerank_lib8 = rerank_lib7 + mc2 ; enregistrement de mc2 dans le script de decodage
lib7 = (ROOT / "scripts/rerank_lib7.py").read_text(encoding="utf-8")
lib8 = lib7.replace('"q3full", "mc"]', '"q3full", "mc", "mc2"]').replace(
    '"mc": "notebooks/kaggle_output_multicentury_ft/mc_val_preds.csv"}',
    '"mc": "notebooks/kaggle_output_multicentury_ft/mc_val_preds.csv",\n       "mc2": "notebooks/kaggle_output_multicentury_ft2/mc2_val_preds.csv"}')
assert '"mc2"' in lib8 and "mc2_val_preds" in lib8
(ROOT / "scripts/rerank_lib8.py").write_text(lib8, encoding="utf-8")
nway = ROOT / "scripts/decode_test_vote_qwen_arbitrated_nway.py"; t = nway.read_text(encoding="utf-8")
if '"mc2":' not in t:
    t = t.replace('    "trocr":  ', '    "mc2":         ROOT / "notebooks/kaggle_output_multicentury_ft2/mc2_test_preds.csv",  # multicentury run 2 (seed 11, 10 epochs)\n    "trocr":  ', 1)
    nway.write_text(t, encoding="utf-8")

import rerank_lib8 as RL                        # noqa: E402
import analyze_error_budget as E                # noqa: E402
from split import split_train_val               # noqa: E402
from metrics import edit_distance, weighted_corpus_cer_wer   # noqa: E402
from tta import consensus_vote                  # noqa: E402

_, va = split_train_val(str(ROOT / "data/raw/Train.csv")); ref = dict(zip(va.ID, va.Target.astype(str)))
P = {k: E.load(p) for k, p in RL.VAL.items()}
crnn = pickle.load(open(ROOT / "scratchpad_cache_val_crnn.pkl", "rb"))
ids_all = [i for i in ref if all(i in P[k] for k in RL.NAMES)]
c, w = weighted_corpus_cer_wer([P["mc2"][i] for i in ids_all], [ref[i] for i in ids_all])
print(f"(1) multicentury run 2 : val {len(ids_all)} lignes, CER {c:.4f} WER {w:.4f} score brut {0.5*c+0.5*w:.4f}   "
      f"(critere <= 0.110 : {'ATTEINT' if 0.5*c+0.5*w <= 0.110 else 'non atteint'} ; run 1 : 0.1133)")

ids = [i for i in ids_all if i in crnn["v13"]]
cons = {i: consensus_vote([crnn[n][i] for n in RL.CRNNS], weights=[1, 1, 1]) for i in ids}
def tx(i, names): return {k: P[k][i] for k in names}
def cv(names, seeds=(0, 1, 2), folds=8):
    RL.NAMES = list(names)                      # feats() lit RL.NAMES : one-hot et 'autres candidats'
    F = {(i, k): RL.feats(tx(i, names), {n: crnn[n][i] for n in RL.CRNNS}, cons[i], k) for i in ids for k in names}
    Y = {(i, k): edit_distance(P[k][i].split(), ref[i].split()) / 12 + edit_distance(list(P[k][i]), list(ref[i])) / 55
         for i in ids for k in names}
    out = []
    for sd in seeds:
        perm = np.random.default_rng(sd).permutation(len(ids)); pick = {}
        for f in range(folds):
            te = [ids[j] for j in perm[f::folds]]; ts = set(te); tr = [i for i in ids if i not in ts]
            m = GradientBoostingRegressor(n_estimators=60, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)
            m.fit(np.array([F[(i, k)] for i in tr for k in names]), np.array([Y[(i, k)] for i in tr for k in names]))
            for i in te: pick[i] = names[int(np.argmin(m.predict(np.array([F[(i, k)] for k in names]))))]
        fin = {i: consensus_vote([crnn[n][i] for n in RL.CRNNS] + [P[pick[i]][i]], weights=[1, 1, 1, 2.5]) for i in ids}
        out.append(E.lb_score([fin[i] for i in ids], [ref[i] for i in ids])[0])
    return float(np.mean(out)), float(np.std(out))
seven = ["qwen7b", "qwen7b_r2", "trocr", "tridis", "q3vl", "q3full", "mc"]
m7, s7 = cv(seven); m8, s8 = cv(seven + ["mc2"])
gain = m8 - m7
print(f"(2) reranker CV (292 lignes propres) : 7 candidats {m7:.4f} +-{s7:.4f} | 8 candidats (+mc2) {m8:.4f} +-{s8:.4f} | gain {gain:+.4f}")
if gain < 0.002 or DRY:
    print("(3) pas de construction :", "mode --dry" if DRY else "gain CV < +0.002 (seuil fixe avant lancement)")
    sys.exit(0)
# (3) decodeur a 8 candidats, fabrique depuis le script nway (meme methode que pour v37/v38)
s = nway.read_text(encoding="utf-8")
i1 = s.index("arbitrage a {len(cand_names)}"); a = s.rfind("\n", 0, i1) + 1
b = s.index('order = ["stackmix"'); b = s.rfind("\n", 0, b) + 1
new = '''    import rerank_lib8 as RL
    assert cand_names == RL.NAMES, (cand_names, RL.NAMES)
    models = RL.train()
    print("reranker sur", len(common), "lignes...")
    n_chosen = {n: 0 for n in cand_names}
    qwen_selected = {}
    for i in common:
        texts = {n: qwen_preds[n][i] for n in cand_names}
        crn = {n: preds[n][i] for n in crnn_names}
        cons = consensus_vote([crn[n] for n in crnn_names], weights=[1.0, 1.0, 1.0])
        k = RL.pick(models, texts, crn, cons)
        qwen_selected[i] = texts[k]; n_chosen[k] += 1
    for n in cand_names:
        print("  choisi :", n, n_chosen[n])

'''
dec = ROOT / "scripts/decode_test_vote_compliant_rerank8.py"
dec.write_text(s[:a] + new + s[b:], encoding="utf-8")
RL.NAMES = seven + ["mc2"]
pool = ",".join(seven + ["mc2"]); out = "submissions/vote4_compliant_rerank_mc2_v39.csv"
print("(3) construction de", out, "(~10 min)")
subprocess.run([sys.executable, str(dec), "--pool", pool, "--out", out], check=True, cwd=str(ROOT))
print("termine :", out)
