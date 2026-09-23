"""Test COMPLIANT (Qwen3-VL-4B-Instruct, Apache 2.0) avec la recette lignee (LoRA LM, from scratch, seed 7, 2 epochs, val 475
tenu a l'ecart). Reference de meme recette sur Qwen2.5-VL-3B (x1, 5 epochs) : score brut val 0.1819. SUCCES pre-declare :
score brut <= 0.18 apres 2 epochs seulement (plus bas = mieux). Inference val seule (test : 50 lignes de controle)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_qwen_lineage_notebooks as L   # noqa: E402


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a, s.count(a))
    return s.replace(a, b)


QV = r"""
    # quick-val (150 lignes) : garder la MEILLEURE epoch (le surapprentissage arrive apres ~2 epochs)
    model.eval(); model.config.use_cache = True
    qv_ids = list(val_df.ID[:150]); qv_ref = dict(zip(val_df.ID, val_df.Target.astype(str)))
    ced = sum(edit_distance(list(generate_text(i)), list(qv_ref[i])) for i in qv_ids)
    qcer = ced / sum(max(len(qv_ref[i]), 1) for i in qv_ids)
    print(f"  quick-val 150 lignes : CER {qcer:.4f} (meilleur avant : {best_qcer:.4f})")
    model.config.use_cache = False
    if qcer < best_qcer:
        best_qcer, best_epoch = qcer, global_epoch
        model.save_pretrained(f"{OUT_DIR}/qwen_lineage_{LINEAGE}_best")
        print(f"  -> nouvelle meilleure epoch : {best_epoch}")
"""
RELOAD = r"""
print("meilleure epoch :", best_epoch, "quick-val CER", best_qcer)
from safetensors.torch import load_file
from peft import set_peft_model_state_dict
set_peft_model_state_dict(model, load_file(f"{OUT_DIR}/qwen_lineage_{LINEAGE}_best/adapter_model.safetensors"))
print("adaptateur de la meilleure epoch recharge pour l'inference")
"""


def full_recipe(t):
    t = rep(t, "epochs_done = 0\n", "epochs_done = 0\nbest_qcer, best_epoch = 9.0, 0\n")
    t = rep(t, "    if elapsed_h > MAX_TRAIN_HOURS:", QV + "    if elapsed_h > MAX_TRAIN_HOURS:")
    t = rep(t, 'print("epochs cumulees :", PREV_EPOCHS + epochs_done)', 'print("epochs cumulees :", PREV_EPOCHS + epochs_done)' + RELOAD)
    return t


def main(session=1):
    L.TEMPLATE = rep(L.TEMPLATE, "transformers>=4.49.0", "transformers>=4.57.0")
    L.TEMPLATE += "\nimport os\nos.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n"
    L.CONFIG_AND_IMPORTS = rep(L.CONFIG_AND_IMPORTS, 'MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"', 'MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"')
    m = L.MODEL_CELL
    m = rep(m, "from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor",
            "from transformers import AutoModelForImageTextToText, AutoProcessor")
    m = rep(m, "AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)",
            "AutoProcessor.from_pretrained(MODEL_ID)\n"
            "_ip = processor.image_processor\n"
            "_ip.size = {'shortest_edge': 256 * 32, 'longest_edge': 640 * 640}\n"
            "for _a, _v in (('min_pixels', 256 * 32), ('max_pixels', 640 * 640)):\n"
            "    setattr(_ip, _a, _v)\n"
            "print('image_processor.size ->', _ip.size)")
    m = rep(m, "Qwen2_5_VLForConditionalGeneration.from_pretrained(", "AutoModelForImageTextToText.from_pretrained(")
    L.MODEL_CELL = m
    f = L.DATA_FUNCS
    f = rep(f, "    image_inputs, _ = process_vision_info(full_messages)\n", "    image_inputs = [image]\n")
    f = rep(f, "    image_inputs, _ = process_vision_info(messages)\n", "    image_inputs = [image]\n")
    f += r'''
# controle de finitude (fp16 + Qwen3 : risque de NaN) AVANT d'engager le GPU
model.train()
_ex = encode_example(train_df.iloc[0].ID, str(train_df.iloc[0].Target), train_df.iloc[0].image_dir)
with torch.no_grad():
    _l = step_on(_ex).loss.item()
print("perte initiale (1 exemple) :", _l, "| jetons :", _ex["input_ids"].shape[0])
assert np.isfinite(_l), "perte non finie en fp16 : arret"
'''
    L.DATA_FUNCS = f
    key = '    test_df.columns = [c.strip().lstrip("﻿") for c in test_df.columns]\n'
    if session == 1:
        L.INFER_CELL = rep(L.INFER_CELL, key, key + "    test_df = test_df.head(50)\n")
    if session == 4:
        L.TRAIN_CELL = full_recipe(L.TRAIN_CELL)
    if session == 1:
        L.build(dict(name="q3vl4b-s1", owner="modestesavadogomaths", lineage="q3vl4b", session=1, seed=7, hold_out=True,
                     n_stackmix=0, epochs=2, inference=True, max_train_h=9.0, sources=["barbados-htr-data"], kernels=[]))
    elif session == 4:   # entrainement COMPLET : 4 epochs, un seul cosinus, StackMix 1500, meilleure epoch (quick-val), val+test complets
        L.build(dict(name="q3vl4b-full", owner="daniokodan", lineage="q3vl4b", session=1, seed=7, hold_out=True,
                     n_stackmix=1500, epochs=4, inference=True, max_train_h=9.5,
                     sources=["barbados-htr-data", "barbados-stackmix-native"], kernels=[]))
    elif session == 3:   # inference SEULE du checkpoint 2 epochs (s1) : val + test complets, 0 epoch d'entrainement
        L.build(dict(name="q3vl4b-inf2", owner="modestesavadogomaths", lineage="q3vl4b", session=2, seed=7, hold_out=True,
                     n_stackmix=0, epochs=0, inference=True, max_train_h=1.0, sources=["barbados-htr-data"],
                     kernels=["modestesavadogomaths/barbados-lineage-q3vl4b-s1"]))
    else:   # reprise du checkpoint de s1 : 3 epochs de plus (cumul 5), inference val + TEST complets
        L.build(dict(name="q3vl4b-s2", owner="modestesavadogomaths", lineage="q3vl4b", session=2, seed=7, hold_out=True,
                     n_stackmix=0, epochs=3, inference=True, max_train_h=6.0, sources=["barbados-htr-data"],
                     kernels=["modestesavadogomaths/barbados-lineage-q3vl4b-s1"]))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
