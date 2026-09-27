"""Build a realistic character-level error/confusion model from our pipeline's ACTUAL observed mistakes (several candidates' predictions on the
475-line frozen val vs. the true reference), for generating synthetic (corrupted, correct) training pairs for a character-level post-editor
(scripts/build_charfix_finetune_notebook.py). Char-level Needleman-Wunsch alignment -> substitution/insertion/deletion frequencies.
Writes data/char_error_model.json. Run: python scripts/build_char_error_model.py"""
import json, sys, collections
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from split import split_train_val

ROOT = Path(__file__).resolve().parent.parent
_, va = split_train_val(str(ROOT / "data/raw/Train.csv"))
ref = dict(zip(va.ID, va.Target.astype(str)))

SOURCES = {
    "florence2_r1": "notebooks/kaggle_output_florence2_ft/val_preds.csv",
    "florence2_r2": "notebooks/kaggle_output_florence2_ft_r2/val_preds.csv",
    "ppft_r1_lm": "notebooks/kaggle_output_ppocr_ft_r1/val_lm_preds.csv",
    "ppft_r2_lm": "notebooks/kaggle_output_ppocr_ft_r2/val_lm_preds.csv",
    "qwen7b": "notebooks/kaggle_output_qwen7b_finetune/qwen7b_val_preds.csv",
    "mc2": "notebooks/kaggle_output_multicentury_ft2/mc2_val_preds.csv",
    "trocr": "notebooks/kaggle_output_trocr_final/trocr_val_preds.csv",
}

def nw_align(a, b):
    """Needleman-Wunsch char alignment, cost 1 for sub/ins/del, 0 for match. Returns list of (op, src_char_or_None, tgt_char_or_None)."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j - 1] + (a[i - 1] != b[j - 1]), D[i - 1, j] + 1, D[i, j - 1] + 1)
    ops = []; i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            ops.append(("sub" if a[i - 1] != b[j - 1] else "match", a[i - 1], b[j - 1])); i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append(("del", a[i - 1], None)); i -= 1
        else:
            ops.append(("ins", None, b[j - 1])); j -= 1
    return ops[::-1]

# nw_align(pred, ref): "del" = a char in pred with no counterpart in ref (a SPURIOUS char the model inserted);
# "ins" = a char in ref with no counterpart in pred (a TRUE char the model dropped). Named from ref's point of view below.
sub = collections.Counter()               # (true_char, predicted_char) substitution
extra_in_pred = collections.Counter()     # spurious char the model produced that isn't in the true text
missing_from_pred = collections.Counter()  # true char the model dropped
n_chars = 0; n_lines = 0
for name, rel in SOURCES.items():
    p = ROOT / rel
    if not p.exists():
        print(f"  skip {name}: {rel} not found", flush=True); continue
    d = pd.read_csv(p); preds = dict(zip(d.ID, d.Target.fillna("").astype(str)))
    n = 0
    for i, pred in preds.items():
        if i not in ref: continue
        r = ref[i]; ops = nw_align(pred, r)
        for op, s, t in ops:
            if op == "match": n_chars += 1
            elif op == "sub": sub[(t, s)] += 1
            elif op == "del": extra_in_pred[s] += 1
            elif op == "ins": missing_from_pred[t] += 1
        n += 1
    print(f"  {name}: {n} lines aligned", flush=True); n_lines += n

total_ops = sum(sub.values()) + sum(extra_in_pred.values()) + sum(missing_from_pred.values())
print(f"\n{n_lines} (source, line) pairs aligned | {n_chars} char matches | {total_ops} error ops | "
      f"overall char error rate {total_ops / (n_chars + total_ops):.4f}", flush=True)
print("top substitutions (true->predicted):", sub.most_common(15))
print("top spurious-insertion chars:", extra_in_pred.most_common(10))
print("top dropped chars:", missing_from_pred.most_common(10))

model = {
    "n_lines": n_lines, "n_char_matches": n_chars, "total_ops": total_ops,
    "char_error_rate": total_ops / (n_chars + total_ops),
    "sub_rate": sum(sub.values()) / (n_chars + total_ops), "ins_rate": sum(extra_in_pred.values()) / (n_chars + total_ops),
    "del_rate": sum(missing_from_pred.values()) / (n_chars + total_ops),
    "substitutions": {f"{t}\t{s}": c for (t, s), c in sub.items()},   # key = "true_char<TAB>predicted_char"
    "spurious_inserts": dict(extra_in_pred), "dropped_chars": dict(missing_from_pred),
}
json.dump(model, open(ROOT / "data/char_error_model.json", "w", encoding="utf-8"), indent=1)
print("\nwrote data/char_error_model.json")
