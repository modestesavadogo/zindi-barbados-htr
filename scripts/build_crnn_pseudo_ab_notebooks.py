"""Builds TWO Kaggle notebooks for the pseudo-label A/B test on the CRNN (h=96), both derived from the live pipeline
notebook builder (scripts/build_notebook.py, frozen 475-line val split, same model/optimizer/schedule):

  control : train only                               -> notebooks/crnn_pseudo_control/
  p60     : train + 822 pseudo-labeled TEST lines    -> notebooks/crnn_pseudo_p60/   (data/pseudo_full_top60.csv, embedded)

Everything is IDENTICAL between the two arms except the pseudo lines (same seed, same recipe, same val).
Deliberate deviations from build_notebook.py (each one verified, see docs/archive/CHECKLIST_AVANT_LANCEMENT.md):
  * USE_STACKMIX=False : the StackMix bank was built from the FULL Train.csv (scripts/build_stackmix_bank.py), i.e. it
    contains ink from the frozen-val images -> would leak into the val estimate.
  * USE_XHEIGHT=False  : the x-height normalisation was measured WORSE (0.1226 vs 0.1175, STRATEGY.md); v13 = no x-height.
  * torch reinstall only on P100 (nvidia-smi name check); T4 keeps the preinstalled torch.
  * in-loop time guard (MAX_TRAIN_H), per-epoch history dump, GPU presence assertion, pseudo-label integrity assertions.
  * BARBADOS_SMOKE env var (local CPU dry run only; never set on Kaggle).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

MAX_TRAIN_H = 3.0
ARMS = {"control": None, "p60": ROOT / "data" / "pseudo_full_top60.csv"}


def load_cells():
    src = (ROOT / "scripts" / "build_notebook.py").read_text(encoding="utf-8")
    marker = 'out_path = Path(__file__).resolve().parent.parent / "notebooks" / "train_crnn.ipynb"'
    assert src.count(marker) == 1
    src = src.replace(marker, 'out_path = Path(__import__("tempfile").gettempdir()) / "_unused_train_crnn.ipynb"')
    ns = {"__file__": str(ROOT / "scripts" / "build_notebook.py"), "__name__": "__main__"}
    exec(compile(src, "build_notebook.py", "exec"), ns)
    return ns["CELLS"]


def rep(text, old, new, count=1):
    assert text.count(old) == count, f"expected {count}x {old[:60]!r}, found {text.count(old)}"
    return text.replace(old, new)


def transform(cells, arm, pseudo_csv):
    import pandas as pd
    out = []
    hit = dict.fromkeys(("pip", "flags", "split", "loop", "guard"), False)
    pseudo_json = "None"
    if pseudo_csv is not None:
        d = pd.read_csv(pseudo_csv)
        pseudo_json = json.dumps([[r.ID, r.Target] for r in d.itertuples()], ensure_ascii=False)
    for c in cells:
        c = json.loads(json.dumps(c))
        if c["cell_type"] == "code":
            s = "".join(c["source"])
            if "torch==2.4.1" in s and "subprocess.run" in s:
                s = ('import subprocess, sys\n'
                     'try:\n'
                     '    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()\n'
                     'except Exception as e:\n'
                     '    raise SystemExit(f"NO GPU visible (nvidia-smi failed: {e}) -- refusing to train on CPU")\n'
                     'print("GPU:", gpu)\n'
                     'if "P100" in gpu:   # Pascal (sm_60): the preinstalled torch has no kernels for it\n'
                     '    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch==2.4.1", "--index-url", "https://download.pytorch.org/whl/cu118"], check=True)\n'
                     'else:\n'
                     '    print("no torch reinstall needed for", gpu)\n')
                hit["pip"] = True
            if "USE_XHEIGHT = True" in s:
                s = rep(s, "USE_XHEIGHT = True", "USE_XHEIGHT = False")
                s = rep(s, "USE_STACKMIX = True", "USE_STACKMIX = False")
                s = rep(s, "PATIENCE = 10", f'PATIENCE = 10\nMAX_TRAIN_H = {MAX_TRAIN_H}   # in-loop time guard (hours of pure training)\n'
                        f'ARM = "{arm}"\nSMOKE = bool(os.environ.get("BARBADOS_SMOKE"))   # local CPU dry run only\n'
                        'if SMOKE:\n    EPOCHS = 1')
                hit["flags"] = True
            if 'print("train (real):", len(train_df), " val:", len(val_df))' in s:
                block = (
                    'print("train (real):", len(train_df), " val:", len(val_df))\n'
                    'N_REAL = len(train_df)\n'
                    f'PSEUDO = {pseudo_json}\n'
                    'if PSEUDO is not None:\n'
                    '    ps_df = pd.DataFrame(PSEUDO, columns=["ID", "Target"])\n'
                    '    assert len(ps_df) == len(set(ps_df.ID)), "duplicate pseudo IDs"\n'
                    '    assert not (set(ps_df.ID) & set(val_df.ID)), "pseudo IDs overlap the frozen val"\n'
                    '    assert not (set(ps_df.ID) & set(train_df.ID)), "pseudo IDs overlap real train IDs"\n'
                    '    assert all(isinstance(t, str) and t.strip() for t in ps_df.Target), "empty pseudo target"\n'
                    '    _bad = {c for t in ps_df.Target for c in t} - set(vocab)\n'
                    '    assert not _bad, f"pseudo chars outside vocab: {_bad}"\n'
                    '    _missing = [i for i in ps_df.ID if not os.path.exists(f"{IMAGE_DIR}/{i}.jpg")]\n'
                    '    assert not _missing, f"{len(_missing)} pseudo images missing, e.g. {_missing[:3]}"\n'
                    '    ps_df["image_path"] = ps_df.ID.apply(lambda i: f"{IMAGE_DIR}/{i}.jpg")\n'
                    '    train_df = pd.concat([train_df, ps_df[["ID", "Target", "image_path"]]], ignore_index=True)\n'
                    '    print(f"added {len(ps_df)} PSEUDO-labeled test lines -> train now {len(train_df)}")\n'
                    'else:\n    print("ARM without pseudo-labels")\n'
                    'if SMOKE:   # local dry run: 24 real + up to 24 pseudo lines, 24 val lines\n'
                    '    train_df = pd.concat([train_df.iloc[:24], train_df.iloc[N_REAL:N_REAL + 24]]).reset_index(drop=True)\n'
                    '    val_df = val_df.head(24).reset_index(drop=True)\n'
                    'print(f"ARM={ARM}  TRAIN LINES={len(train_df)}  VAL LINES={len(val_df)}  EPOCHS={EPOCHS}  LR={LR}  BATCH={BATCH_SIZE}  SEED={SEED}  STACKMIX={USE_STACKMIX}  XHEIGHT={USE_XHEIGHT}")\n')
                s = rep(s, 'print("train (real):", len(train_df), " val:", len(val_df))', block)
                hit["split"] = True
            if "best_cer = float(\"inf\")\npatience_left = PATIENCE" in s:
                s = rep(s, "best_cer = float(\"inf\")\npatience_left = PATIENCE", "best_cer = float(\"inf\")\npatience_left = PATIENCE\nTRAIN_T0 = time.time()")
                s = rep(s, "    else:\n        patience_left -= 1\n        if patience_left <= 0:\n            print(\"early stopping\")\n            break\n",
                        "    else:\n        patience_left -= 1\n        if patience_left <= 0:\n            print(\"early stopping\")\n            break\n"
                        "    pd.DataFrame(history).to_csv(f\"{OUT_DIR}/training_history.csv\", index=False)\n"
                        "    if epoch == 1:\n        print(f\"projected full run: {dt * EPOCHS / 3600:.2f} h (guard at {MAX_TRAIN_H} h)\")\n"
                        "    if (time.time() - TRAIN_T0) + dt > MAX_TRAIN_H * 3600:\n        print(f\"TIME GUARD: stopping after epoch {epoch}\")\n        break\n")
                hit["loop"] = True
            if 'val_df = train_full_df[train_full_df.ID.isin(FROZEN_VAL_IDS)]' in s:
                assert "FROZEN_VAL_IDS = [" in s
            if "test_df = pd.read_csv" in s and "SMOKE" not in s:
                s = rep(s, 'test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]',
                        'test_df.columns = [c.strip().lstrip("\\ufeff") for c in test_df.columns]\nif SMOKE:\n    test_df = test_df.head(12)')
                hit["guard"] = True
            c["source"] = s.splitlines(keepends=True)
        out.append(c)
    assert all(hit.values()), f"transform misses: {hit}"
    return out


def main():
    cells = load_cells()
    for arm, csv in ARMS.items():
        nb_cells = transform(cells, arm, csv)
        for c in nb_cells:
            if c["cell_type"] == "code":
                compile("".join(c["source"]).replace("!pip", "#!pip"), f"{arm}-cell", "exec")   # syntax check every cell
        d = ROOT / "notebooks" / f"crnn_pseudo_{arm}"
        d.mkdir(parents=True, exist_ok=True)
        nb = {"cells": nb_cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                              "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
        (d / f"crnn_pseudo_{arm}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": f"arthurawi/barbados-crnn-pseudo-{arm}", "title": f"Barbados CRNN pseudo {arm}",
            "code_file": f"crnn_pseudo_{arm}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": ["modestesavadogomaths/barbados-htr-data"], "competition_sources": [], "kernel_sources": []}, indent=2), encoding="utf-8")
        print(f"wrote {d}")


if __name__ == "__main__":
    main()
