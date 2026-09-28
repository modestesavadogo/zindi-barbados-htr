"""Inventory of the weight files needed by the record pipeline (F2 / ens_B): existence, size, sha256.
Writes WEIGHTS_INVENTORY.md at the project root. Run: python scripts/build_weights_inventory.py"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
K = "notebooks/kaggle_output_"

# (component, role, base model / license, weight path (relative), note)
ITEMS = [
    ("crnn stackmix", "text voter + CTC", "from scratch", K + "stackmix/best_crnn.pt", ""),
    ("crnn h128", "text voter + CTC", "from scratch", K + "h128/best_crnn.pt", ""),
    ("crnn v13", "text voter + CTC", "from scratch", K + "v13/best_crnn.pt", ""),
    ("crnn v9", "CTC only", "from scratch", K + "v9/best_crnn.pt", ""),
    ("crnn v8", "CTC only", "from scratch", K + "v8/best_crnn.pt", ""),
    ("crnn xheight", "CTC only", "from scratch", K + "xheight/best_crnn.pt", ""),
    ("mc2", "candidate", "Kansallisarkisto/multicentury-htr-model (Apache 2.0)", K + "multicentury_ft2/mc2_best_fp16.pt",
     "fp16 state dict"),
    ("mc", "candidate", "Kansallisarkisto/multicentury-htr-model (Apache 2.0)", None,
     "MISSING: run 1 weights never saved; only mc_val/test_preds.csv exist"),
    ("trocr", "candidate", "microsoft/trocr-large-handwritten (MIT)", K + "trocr_final/trocr_best/model.safetensors", ""),
    ("tridis", "candidate", "TRIDIS pretrained encoder-decoder (MIT)", K + "tridis_error/tridis_best/model.safetensors",
     "test preds loaded a Kaggle dataset copy of this checkpoint"),
    ("qwen7b", "candidate", "Qwen/Qwen2.5-VL-7B-Instruct (Apache 2.0)", K + "qwen7b_finetune/qwen7b_lora_best/adapter_model.safetensors",
     "LoRA r=16, 4-bit base; verified: qwen7b_lora_best and qwen7b_lora_last are byte-identical (epoch 2 was best), so no ambiguity"),
    ("qwen7b_r2", "candidate", "Qwen/Qwen2.5-VL-7B-Instruct (Apache 2.0)", K + "qwen7b_round2/qwen7b_lora_last/adapter_model.safetensors",
     "resumed adapter, 3 cumulative epochs; val and test preds both differ from round 1 (262/475 and 739/1374 lines), so they come from a different adapter than round 1"),
    ("q3vl", "candidate", "Qwen/Qwen3-VL-4B-Instruct (Apache 2.0)", K + "q3vl4b_s1/qwen_lineage_q3vl4b_last/adapter_model.safetensors",
     "2 epochs, seed 7; val preds from session 1, test preds from inference-only session (inf2)"),
    ("q3full", "candidate", "Qwen/Qwen3-VL-4B-Instruct (Apache 2.0)", K + "q3vl4b_full/qwen_lineage_q3vl4b_best/adapter_model.safetensors",
     "best epoch = 3"),
    ("ppocrv6 medium (zero-shot)", "CTC voice (ppmed_zs)", "kraken PP-OCRv6 medium, Zenodo record 21788410 (Apache 2.0)", "EXTERNAL",
     "NOT MISSING, NOT STORED LOCALLY: downloaded fresh from Zenodo at run time, used zero-shot (no fine-tuning); pinned by hash instead of a local file: "
     "sha256 15313b51ace64cbfa81f8f6ef25ad64f04e5a6fb7f7823e67b107527bc081ac9, size 63779644 bytes (see scripts/build_ppocr_finetune_notebook.py)"),
    ("ppocrv6 fine-tuned run 1", "CTC voice + text candidate (ppft_lm)", "kraken PP-OCRv6 medium, fine-tuned on the 3621 train lines (Apache 2.0 base)",
     K + "ppocr_ft_r1/ppocr_ft_best.safetensors", "8 epochs of a 16-epoch cosine schedule; this is the checkpoint F2/ens_B actually use (run_variant.py default --ftdir)"),
    ("ppocrv6 fine-tuned run 2", "not used in the record pipeline", "kraken PP-OCRv6 medium, resumed fine-tune (Apache 2.0 base)",
     K + "ppocr_ft_r2/ppocr_ft_best.safetensors", "epochs 9-16 of the same schedule; built for comparison (F5/F7), not part of F2/ens_B"),
    ("florence2 run 1 (candidate `florence2`)", "candidate, autoregressive VLM reader", "florence-community/Florence-2-large (MIT; converted from microsoft/Florence-2-large)",
     K + "florence2_ft/adapter_best/adapter_model.safetensors",
     "LoRA r=32/alpha=64, 3 epochs, line-folded 768x768 input (scripts/florence_fold.py); THE key lever that took the pipeline from ~0.9196 (F2) to ~0.922 (F8); "
     "used both as its own candidate `florence2` and (SAME weights, no retraining) re-decoded with a different fold jitter for the `florence2c` TTA candidate (F13)"),
    ("florence2 run 2 (candidate `florence2b`)", "candidate, autoregressive VLM reader", "florence-community/Florence-2-large (MIT)",
     K + "florence2_ft_r2/adapter_best/adapter_model.safetensors",
     "resumed from run 1, 3 more epochs (6 total), LR/2; used ALONGSIDE run 1 (not instead of) as a second independent candidate -- F10/F13/F14"),
    ("florence2 run 3 / TRAIN_ON_VAL (candidate `florence2d`)", "candidate, autoregressive VLM reader", "florence-community/Florence-2-large (MIT)",
     K + "florence2_ft_r3/adapter_best/adapter_model.safetensors",
     "resumed from run 1, 2 more epochs on train+415 val lines (LR/4), 60 fresh val lines held out for monitoring; this run's OWN val predictions are "
     "intentionally NOT generated (would be leaked, see build_florence2_finetune_notebook.py TRAIN_ON_VAL) -- the reranker's training features for this "
     "candidate reuse run 1's honest val_preds.csv as an approximate proxy (run_variant.py --florence2r3); test predictions are genuine (Test.csv was never "
     "part of any training data)"),
]


def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    rows, total, missing, full = [], 0, [], []
    for name, role, base, rel, note in ITEMS:
        if rel == "EXTERNAL":
            rows.append(f"| {name} | {role} | {base} | *(pinned by hash, not a local file)* | - | - | {note} |"); continue
        if rel is None or not (ROOT / rel).exists():
            rows.append(f"| {name} | {role} | {base} | **MISSING** | - | - | {note} |"); missing.append(name); continue
        p = ROOT / rel; size = p.stat().st_size; total += size
        print(f"hashing {name} ({size/1e6:.0f} MB)", flush=True)
        h = sha256(p); full.append(f"{h}  {rel}")
        rows.append(f"| {name} | {role} | {base} | `{rel}` | {size/1e6:.1f} | `{h[:16]}...` | {note} |")
    out = ["# Weights inventory (record pipeline: F13/F14, built on F2 -> F8 -> F10)", "",
           "Generated by `scripts/build_weights_inventory.py`. sha256 shown truncated to 16 hex chars; full hashes are in `WEIGHTS_SHA256.txt`.", "",
           "| Component | Role | Base model (license) | Weight file | MB | sha256 | Note |", "|---|---|---|---|---|---|---|"] + rows
    out += ["", f"Total present: {total/1e9:.2f} GB. Missing: {', '.join(missing) or 'none'}.", "",
            "Not stored as weights (retrained deterministically at run time from the 292 clean val lines and the val/test predictions): line reranker and word reranker.",
            "Base models are downloaded from Hugging Face by ID; pin the revision hash in the release manifest."]
    (ROOT / "WEIGHTS_INVENTORY.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    (ROOT / "WEIGHTS_SHA256.txt").write_text("\n".join(full) + "\n", encoding="utf-8")
    print(f"wrote WEIGHTS_INVENTORY.md; missing: {missing}")


if __name__ == "__main__":
    main()
