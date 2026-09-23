"""CHURRO-3B (stanford-oval, fine-tune de Qwen2.5-VL-3B-Instruct, licence Qwen Research) en ZERO-SHOT sur nos 475 lignes val.
Meme code que les notebooks lignee, mais MODEL_ID = CHURRO, 0 epoch (LoRA neuf a B=0 => sorties identiques au modele de
base), inference val complete + 50 lignes test seulement (controle de format). Sortie : qwen_churro_val_preds.csv.
Comparer a notre meilleur candidat seul (0.1128, plus bas = mieux) et a l'oracle marginal (validate_add_candidate.py).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_qwen_lineage_notebooks as L   # noqa: E402


def main():
    assert L.CONFIG_AND_IMPORTS.count('MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"') == 1
    L.CONFIG_AND_IMPORTS = L.CONFIG_AND_IMPORTS.replace('MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"',
                                                        'MODEL_ID = "stanford-oval/churro-3B"')
    key = '    test_df.columns = [c.strip().lstrip("﻿") for c in test_df.columns]\n'
    assert L.INFER_CELL.count(key) == 1
    L.INFER_CELL = L.INFER_CELL.replace(key, key + "    test_df = test_df.head(50)\n")
    L.build(dict(name="churro-zs", owner="modestesavadogomaths", lineage="churro", session=1, seed=7,
                 hold_out=True, n_stackmix=0, epochs=0, inference=True, max_train_h=1.0,
                 sources=["barbados-htr-data"], kernels=[]))


if __name__ == "__main__":
    main()
