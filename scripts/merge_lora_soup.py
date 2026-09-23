"""Fusionne deux adaptateurs LoRA (meme rang r=16, meme alpha=32, meme target_modules, meme
modele de base) en un seul adaptateur de rang 32 representant EXACTEMENT la moyenne 50/50 de
leurs deltas de poids complets -- pas une approximation, une identite algebrique de matrices par
blocs :

    delta_i = (alpha/r) * B_i @ A_i = 2.0 * B_i @ A_i   (r=16, alpha=32)
    avg_delta = 0.5*delta_1 + 0.5*delta_2 = B_1@A_1 + B_2@A_2
              = [B_1 | B_2] @ [A_1 ; A_2]                (produit par blocs, terme croises nuls)

Donc B_new = concat([B_1, B_2], dim=1)  (rang 32)
     A_new = concat([A_1, A_2], dim=0)  (rang 32)
     avec r_new=32, alpha_new=32 (scaling alpha/r = 1.0) reproduit EXACTEMENT avg_delta.

Aucun chargement du modele de base 3B necessaire -- les fichiers d'adaptateur (~148MB chacun,
matrices de rang 16) suffisent. Executable localement (CPU), contrairement a un vrai "model
soup" qui fusionnerait les poids complets et necessiterait de charger le modele 2x.

Motivation : les deux checkpoints (record 7ep, public 0.903075 ; StackMix natif v1 8ep, public
0.902799518) partagent le MEME ancetre (le meme adaptateur a 7 epochs) et ne divergent que d'UNE
etape d'entrainement -- condition ideale pour qu'une fusion de poids ("model soup", Wortsman et
al. 2022) generalise mieux que chaque checkpoint pris isolement, plutot qu'un simple vote texte
qui ne peut jamais depasser le meilleur des deux textes deja produits.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt1", required=True, help="dossier du 1er checkpoint adapter (contient adapter_model.safetensors)")
    ap.add_argument("--ckpt2", required=True, help="dossier du 2e checkpoint adapter")
    ap.add_argument("--out", required=True, help="dossier de sortie pour l'adaptateur fusionne")
    args = ap.parse_args()

    ckpt1, ckpt2, out = Path(args.ckpt1), Path(args.ckpt2), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg1 = json.load(open(ckpt1 / "adapter_config.json"))
    cfg2 = json.load(open(ckpt2 / "adapter_config.json"))
    assert cfg1["r"] == cfg2["r"] == 16, f"rangs inattendus : {cfg1['r']}, {cfg2['r']}"
    assert cfg1["lora_alpha"] == cfg2["lora_alpha"] == 32, "alpha inattendu"
    assert cfg1["base_model_name_or_path"] == cfg2["base_model_name_or_path"]
    assert set(cfg1["target_modules"]) == set(cfg2["target_modules"])
    print(f"configs compatibles : r={cfg1['r']}, alpha={cfg1['lora_alpha']}, "
          f"{len(cfg1['target_modules'])} target_modules")

    sd1 = load_file(str(ckpt1 / "adapter_model.safetensors"))
    sd2 = load_file(str(ckpt2 / "adapter_model.safetensors"))
    assert set(sd1.keys()) == set(sd2.keys()), "cles d'adaptateur differentes entre les deux checkpoints"
    print(f"{len(sd1)} tenseurs par adaptateur")

    merged = {}
    n_A = n_B = 0
    for key, t1 in sd1.items():
        t2 = sd2[key]
        assert t1.shape == t2.shape, f"forme differente pour {key} : {t1.shape} vs {t2.shape}"
        if key.endswith("lora_A.weight"):
            merged[key] = torch.cat([t1, t2], dim=0)  # (16,in)+(16,in) -> (32,in)
            n_A += 1
        elif key.endswith("lora_B.weight"):
            merged[key] = torch.cat([t1, t2], dim=1)  # (out,16)+(out,16) -> (out,32)
            n_B += 1
        else:
            raise ValueError(f"cle inattendue (ni lora_A ni lora_B) : {key}")
    print(f"fusionne : {n_A} matrices lora_A, {n_B} matrices lora_B -> rang 32")

    # verification numerique sur UN module au hasard : le delta fusionne doit reproduire
    # EXACTEMENT (aux erreurs flottantes pres) la moyenne des deux deltas originaux.
    sample_key_A = next(k for k in sd1 if k.endswith("lora_A.weight"))
    sample_key_B = sample_key_A.replace("lora_A.weight", "lora_B.weight")
    scaling_orig = cfg1["lora_alpha"] / cfg1["r"]
    delta1 = scaling_orig * (sd1[sample_key_B].float() @ sd1[sample_key_A].float())
    delta2 = scaling_orig * (sd2[sample_key_B].float() @ sd2[sample_key_A].float())
    avg_expected = 0.5 * delta1 + 0.5 * delta2

    r_new, alpha_new = 32, 32
    scaling_new = alpha_new / r_new
    A_new = merged[sample_key_A].float()
    B_new = merged[sample_key_B].float()
    avg_actual = scaling_new * (B_new @ A_new)

    max_err = (avg_expected - avg_actual).abs().max().item()
    rel_err = max_err / (avg_expected.abs().max().item() + 1e-8)
    print(f"verification numerique ({sample_key_A}) : erreur max absolue={max_err:.2e}  relative={rel_err:.2e}")
    assert max_err < 1e-2, f"la fusion ne reproduit PAS la moyenne attendue (erreur {max_err})"
    print("OK -- la fusion reproduit exactement (aux erreurs flottantes pres) la moyenne des deux deltas")

    save_file(merged, str(out / "adapter_model.safetensors"))
    new_cfg = dict(cfg1)
    new_cfg["r"] = r_new
    new_cfg["lora_alpha"] = alpha_new
    json.dump(new_cfg, open(out / "adapter_config.json", "w"), indent=2)
    json.dump({"total_epochs_trained": None, "best_cer": None,
               "note": "LoRA soup (rang 32, moyenne exacte) : record 7ep (0.903075) + StackMix natif v1 8ep (0.902799518)"},
              open(out / "training_meta.json", "w"), indent=2)
    print(f"\necrit {out}/adapter_model.safetensors + adapter_config.json (r=32)")


if __name__ == "__main__":
    main()
