"""Test controle de PERCEPTION (A/B) : meme reprise que x1-s2 (checkpoint x1-s1, seed 7, 2 epochs, meme LR, val 475
tenu a l'ecart) mais (1) LoRA ajoute sur la tour VISION (qkv/proj/mlp des blocs + merger), (2) grands scans (h>=200)
comptes 2x, en retirant autant de petits scans pour garder la MEME taille d'epoch (meme nombre de pas).
Controle = x1-s2 (deja fait). Succes pre-declare : voir STRATEGY.md. Nichts n'est pousse ici.
Limite connue : le checkpoint sauvegarde contient les poids LoRA vision mais pas leur config -> on n'utilise que les
predictions produites dans la meme session (val + test), pas un rechargement du checkpoint.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_qwen_lineage_notebooks as L   # noqa: E402

VISION_CODE = r'''
from peft import LoraConfig as _LC, inject_adapter_in_model
VIS_LEAVES = {"qkv", "proj", "gate_proj", "up_proj", "down_proj", "fc1", "fc2"}
vis_names = [n.replace("base_model.model.", "", 1) for n, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and ("visual" in n) and
             (n.split(".")[-1] in VIS_LEAVES or ".merger.mlp." in n)]
assert len(vis_names) > 0, "aucun module vision trouve"
print(f"modules VISION cibles : {len(vis_names)} (ex. {vis_names[0]})")
inject_adapter_in_model(_LC(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none",
                            target_modules=vis_names), model.base_model.model, adapter_name="default")
for n, p in model.named_parameters():
    if "lora_" in n:
        p.requires_grad = True
        if p.dtype != torch.float32:
            p.data = p.data.float()
n_vis = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n and "visual" in n and p.requires_grad)
n_all = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert n_vis > 0, "LoRA vision non entrainable"
print(f"parametres LoRA vision entrainables : {n_vis:,} / {n_all:,} au total")
'''

REWEIGHT_CELL = r'''
train_df = train_df.copy()
train_df["h"] = [load_rgb(r.ID, r.image_dir).size[1] for r in train_df.itertuples()]
big = train_df[train_df.h >= 200]
small = train_df[train_df.h < 200]
n_target = len(train_df)
small_keep = small.sample(n=n_target - 2 * len(big), random_state=SEED)
train_df = pd.concat([big, big, small_keep], ignore_index=True)
assert len(train_df) == n_target
print(f"sur-ponderation : {len(big)} grands scans x2 + {len(small_keep)}/{len(small)} petits = {len(train_df)} lignes")
'''


def main():
    s = dict(name="x1v-s2", owner="daniokodan", lineage="x1", session=2, seed=7, hold_out=True, n_stackmix=0,
             epochs=2, inference=True, max_train_h=8.0, sources=["barbados-htr-data"],
             kernels=["daniokodan/barbados-lineage-x1-s1"])
    key = "model.print_trainable_parameters()\n"
    assert L.MODEL_CELL.count(key) == 1
    L.MODEL_CELL = L.MODEL_CELL.replace(key, key + VISION_CODE + key)
    L.DATA_FUNCS = L.DATA_FUNCS + "\n" + REWEIGHT_CELL
    L.build(s)


if __name__ == "__main__":
    main()
