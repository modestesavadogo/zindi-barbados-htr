"""Word-level majority-vote ensembles of already-scored submissions (no new model, no compute): each variant makes slightly different mistakes, a vote over aligned words
keeps the form most files agree on. The first file is the alignment anchor and wins ties. Writes submissions/ens_*.csv"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tta import consensus_vote_words

SUB = ROOT / "submissions"
FILES = {"F2": "cand_F2_nomc_pp_ppft_tuned.csv", "F5": "cand_F5_nomc_pp_ppft2_tuned.csv", "NPT": "cand_NPT_v43_nomc_pp_tuned.csv", "F7": "cand_F7_nomc_pp_ppft2pad0_tuned.csv",
         "F1": "cand_F1_nomc_ppft_tuned.csv", "PT": "cand_PT_v43_pp_tuned.csv", "F3": "cand_F3_nomc_pp_ppft_pptext_tuned.csv", "F6": "cand_F6_nomc_pp_ppsmall_ppft_tuned.csv",
         "G1": "cand_G1_F2_minus_q3full.csv", "G2": "cand_G2_F2_minus_v8voice.csv", "F8": "cand_F8_nomc_pp_ppft_florence2_tuned.csv"}
SCORE = {"F2": 0.919602, "F5": 0.919433, "NPT": 0.919035, "F7": 0.918783, "F1": 0.918717, "PT": 0.918383, "F3": 0.918538, "F6": 0.918277, "F8": 0.922289}
sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv"); ids = list(sample.ID)
D = {}
for k, f in FILES.items():
    d = pd.read_csv(SUB / f); d.columns = [c.strip() for c in d.columns]; D[k] = dict(zip(d.ID, d.Target.fillna("").astype(str)))
def build(names, weights, out):
    txt = {i: consensus_vote_words([D[n][i] for n in names], weights=weights) for i in ids}
    pd.DataFrame({"ID": ids, "Target": [txt[i] for i in ids]}).to_csv(SUB / out, index=False)
    ch = sum(txt[i] != D["F2"][i] for i in ids); wd = sum(len(set(txt[i].split()) ^ set(D["F2"][i].split())) for i in ids)
    print(f"{out:38s} files={'+'.join(names)} | lines changed vs F2: {ch} ({100*ch/len(ids):.1f}%)", flush=True)
top5 = ["F2", "F5", "NPT", "F7", "F1"]; top3 = ["F2", "F5", "NPT"]; all8 = ["F2", "F5", "NPT", "F7", "F1", "PT", "F3", "F6"]
build(top3, [1.01, 1, 1], "ens_A_top3_majority.csv")
build(top5, [1.01, 1, 1, 1, 1], "ens_B_top5_majority.csv")
build(all8, [1.01] + [1] * 7, "ens_C_all8_majority.csv")
build(all8, [1.0 + 40 * (SCORE[n] - 0.9182) for n in all8], "ens_D_all8_score_weighted.csv")

build(top5 + ["G1", "G2"], [1.01] + [1] * 6, "ens_E_top5_G1G2_majority.csv")
build(top3 + ["G1", "G2"], [1.01] + [1] * 4, "ens_F_top3_G1G2_majority.csv")
top5_f8 = ["F8", "F5", "NPT", "F7", "F1"]; top3_f8 = ["F8", "F5", "NPT"]
build(top3_f8, [1.01, 1, 1], "ens_G_top3_f8_majority.csv")
build(top5_f8, [1.01, 1, 1, 1, 1], "ens_H_top5_f8_majority.csv")
build(["F8", "F2", "F5", "NPT", "F7", "F1"], [1.02, 1.01, 1, 1, 1, 1], "ens_I_f8_f2_top5_majority.csv")
