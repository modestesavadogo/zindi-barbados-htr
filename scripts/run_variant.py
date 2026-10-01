"""Runs the line-stage or word-stage decode script with optional patches, without touching the scripts themselves.
  --nomc    : drop candidate `mc` (weights missing) -> 7 candidates
  --pptext  : add the LM-decoded text of the fine-tuned PP-OCRv6 as a reranker candidate
  --ppft    : add the FINE-TUNED PP-OCRv6 medium logits (notebooks/kaggle_output_ppocr_ft_r1) as an extra CTC voice
  --pp      : add the zero-shot PP-OCRv6 medium logits (notebooks/kaggle_output_ppmed_zs) as an extra CTC voice in both rerankers
  --tuned   : line GBR 100 trees/lr .08/subsample 1.0/leaf 5/max_features .5 ; word GBC 200 trees/depth 2/lr .1/subsample .6/leaf 10, margins sub 0 / ins 0.1
  --florence2 : add the Florence-2 LoRA (line-folded input) predictions as an extra reranker CANDIDATE (text only, no CTC voice: autoregressive, no logits)
Usage : python scripts/run_variant.py line|word [flags] --out X.csv [--base Y.csv]     (PYTHONHASHSEED=0 recommended)"""
import argparse, json, runpy, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["line", "word"]); ap.add_argument("--nomc", action="store_true")
ap.add_argument("--pp", action="store_true"); ap.add_argument("--ppft", action="store_true"); ap.add_argument("--pptext", action="store_true"); ap.add_argument("--ppsmall", action="store_true"); ap.add_argument("--ftdir", default="ppocr_ft_r1"); ap.add_argument("--tuned", action="store_true"); ap.add_argument("--out", required=True)
ap.add_argument("--dropcand", nargs="*", default=[]); ap.add_argument("--dropvoice", nargs="*", default=[]); ap.add_argument("--lseed", type=int, default=0); ap.add_argument("--wseed", type=int, default=0)
ap.add_argument("--florence2tta", action="store_true"); ap.add_argument("--florence2r3", action="store_true"); ap.add_argument("--florence2tta2", action="store_true"); ap.add_argument("--florence2tta3", action="store_true")
ap.add_argument("--florence2", action="store_true"); ap.add_argument("--florence2dir", default="florence2_ft"); ap.add_argument("--florence2both", action="store_true")
ap.add_argument("--phi35v", action="store_true")   # Phi-3.5-vision-instruct LoRA (line-folded input), a genuinely different model family from Florence-2
ap.add_argument("--phi35vr2", action="store_true")  # SAME but run 2's adapter (2 epochs, val score 0.8612 vs run 1's 0.8252) -- stronger, separate candidate
ap.add_argument("--internvl35", action="store_true")  # InternVL3.5-2B LoRA (native transformers, line-folded), 4 epochs, val score 0.8660 (BEST
# standalone VLM this session, after sanitizing degenerate repeated-token/phrase decodes -- scripts/sanitize_degenerate_preds.py)
ap.add_argument("--base", default="submissions/vote4_compliant_rerank_ctc8_v41.csv")
a = ap.parse_args()

import rerank_lib10 as LR
if a.nomc:
    LR.NAMES.remove("mc")
for _c in a.dropcand:      # leave-one-out variants: drop a candidate (must be applied BEFORE anything imports word_reranker_lib)
    LR.NAMES.remove(_c)
if a.pp:
    d = ROOT / "notebooks/kaggle_output_ppmed_zs"
    LR.CRALL.append("ppmed_zs"); LR.CRDIR["ppmed_zs"] = d
    LR.VOC["ppmed_zs"] = {c: j for j, c in enumerate(json.load(open(d / "vocab.json", encoding="utf-8")))}
if a.ppsmall:   # zero-shot PP-OCRv6 SMALL (3.2M params), logits in our 82-class layout (scripts/extract_ppocr_logits.py)
    d = ROOT / "notebooks/kaggle_output_ppsmall_zs"
    LR.CRALL.append("ppsmall_zs"); LR.CRDIR["ppsmall_zs"] = d
    LR.VOC["ppsmall_zs"] = {c: j for j, c in enumerate(json.load(open(d / "vocab.json", encoding="utf-8")))}
if a.pptext:   # LM-decoded text of the fine-tuned PP-OCRv6 (scripts/decode_ppocr_lm.py) as an extra reranker CANDIDATE (text), not only a CTC voice
    import decode_test_vote_qwen_arbitrated_nway as _D
    _d = ROOT / f"notebooks/kaggle_output_{a.ftdir}"
    _D.ALL_CANDIDATES["ppft_lm"] = _d / "test_lm_preds.csv"
    LR.VAL["ppft_lm"] = str(_d / "val_lm_preds.csv")
    LR.NAMES.append("ppft_lm")
if a.ppft:   # fine-tuned PP-OCRv6 medium (Kaggle run 1, 8 epochs), logits already in our 82-class layout
    d = ROOT / f"notebooks/kaggle_output_{a.ftdir}"
    LR.CRALL.append(a.ftdir); LR.CRDIR[a.ftdir] = d
    LR.VOC[a.ftdir] = {c: j for j, c in enumerate(json.load(open(d / "vocab.json", encoding="utf-8")))}
if a.florence2:      # Florence-2 LoRA (line-folded 768x768 input); no CTC logits available. --florence2dir picks run 1 (val CER 0.0465) or _r2 (0.0434, 6 epochs)
    _fd = ROOT / f"notebooks/kaggle_output_{a.florence2dir}"
    LR.VAL["florence2"] = str(_fd / "val_preds.csv"); LR.NAMES.append("florence2")
    import decode_test_vote_qwen_arbitrated_nway as _D2
    _D2.ALL_CANDIDATES["florence2"] = _fd / "test_preds.csv"
if a.florence2both:  # run 1 AND run 2 as TWO independent candidates in the SAME reranker (not a post-hoc vote of two files: that failed for F8-family variants)
    _fd2 = ROOT / "notebooks/kaggle_output_florence2_ft_r2"
    LR.VAL["florence2b"] = str(_fd2 / "val_preds.csv"); LR.NAMES.append("florence2b")
    import decode_test_vote_qwen_arbitrated_nway as _D3
    _D3.ALL_CANDIDATES["florence2b"] = _fd2 / "test_preds.csv"
if a.florence2tta:   # run 1's SAME trained adapter, decoded with a different fold jitter -- fast inference-only decorrelation, no extra training
    _fd3 = ROOT / "notebooks/kaggle_output_florence2_tta"
    LR.VAL["florence2c"] = str(_fd3 / "val_preds.csv"); LR.NAMES.append("florence2c")
    import decode_test_vote_qwen_arbitrated_nway as _D4
    _D4.ALL_CANDIDATES["florence2c"] = _fd3 / "test_preds.csv"
if a.florence2r3:    # run 3 (TRAIN_ON_VAL) test output; it has NO honest val_preds.csv (would be leaked -- trained on those labels), so the
    # reranker's training-feature computation on val REUSES run 1's honest val_preds.csv as an approximate proxy for this candidate's text behavior
    _fd4 = ROOT / "notebooks/kaggle_output_florence2_ft_r3"; _fd1 = ROOT / "notebooks/kaggle_output_florence2_ft"
    LR.VAL["florence2d"] = str(_fd1 / "val_preds.csv"); LR.NAMES.append("florence2d")
    import decode_test_vote_qwen_arbitrated_nway as _D5
    _D5.ALL_CANDIDATES["florence2d"] = _fd4 / "test_preds.csv"
if a.florence2tta2:  # run 2's adapter, alt-fold decode (jitter 0.10, seed 13) -- HAS its own honest val preds (unlike florence2d/run3), val CER 0.0473
    _fd5 = ROOT / "notebooks/kaggle_output_florence2_tta2"
    LR.VAL["florence2e"] = str(_fd5 / "val_preds.csv"); LR.NAMES.append("florence2e")
    import decode_test_vote_qwen_arbitrated_nway as _D6
    _D6.ALL_CANDIDATES["florence2e"] = _fd5 / "test_preds.csv"
if a.florence2tta3:  # run 1's adapter again, a THIRD distinct jitter/seed (0.08/seed23) -- has honest val preds, val CER 0.0537
    _fd6 = ROOT / "notebooks/kaggle_output_florence2_tta3"
    LR.VAL["florence2f"] = str(_fd6 / "val_preds.csv"); LR.NAMES.append("florence2f")
    import decode_test_vote_qwen_arbitrated_nway as _D7
    _D7.ALL_CANDIDATES["florence2f"] = _fd6 / "test_preds.csv"
if a.phi35v:   # Phi-3.5-vision-instruct LoRA (line-folded, 1 epoch only -- 4.1B model, standalone val score 0.8252, weaker than Florence-2's ~0.90,
    # but a genuinely DIFFERENT model family/architecture, not another Florence-2 decode -- honest val preds, no leakage
    _fd7 = ROOT / "notebooks/kaggle_output_phi35vision_ft"
    LR.VAL["phi35v"] = str(_fd7 / "val_preds.csv"); LR.NAMES.append("phi35v")
    import decode_test_vote_qwen_arbitrated_nway as _D8
    _D8.ALL_CANDIDATES["phi35v"] = _fd7 / "test_preds.csv"
if a.phi35vr2:  # run 2's adapter (2 epochs, val score 0.8612 -- meaningfully stronger than run 1's 0.8252). Test/val predictions built via a
    # separate inference-only notebook (run 2's own kernel crashed mid-test-decode; training itself and val decode were salvaged intact)
    _fd8 = ROOT / "notebooks/kaggle_output_phi35vision_ft_r2_infer"
    LR.VAL["phi35vr2"] = str(_fd8 / "val_preds.csv"); LR.NAMES.append("phi35vr2")
    import decode_test_vote_qwen_arbitrated_nway as _D9
    _D9.ALL_CANDIDATES["phi35vr2"] = _fd8 / "test_preds.csv"
if a.internvl35:  # InternVL3.5-2B, 4 epochs, native transformers integration -- val/test sanitized (4 degenerate lines/1374 collapsed)
    _fd9 = ROOT / "notebooks/kaggle_output_internvl35_ft_infer"
    LR.VAL["internvl35"] = str(_fd9 / "val_preds.csv"); LR.NAMES.append("internvl35")
    import decode_test_vote_qwen_arbitrated_nway as _D10
    _D10.ALL_CANDIDATES["internvl35"] = _fd9 / "test_preds.csv"
for _v in a.dropvoice:     # leave-one-out variants: drop a CTC voice (before word_reranker_lib is imported: its CTC_ORDER is built from LR.CRALL)
    LR.CRALL.remove(_v)
if a.tuned:
    _G = LR.GradientBoostingRegressor
    LR.GradientBoostingRegressor = lambda **kw: _G(**({**kw, **dict(n_estimators=100, learning_rate=0.08, subsample=1.0, min_samples_leaf=5, max_features=0.5)} if kw.get("n_estimators") == 150 else kw))
if a.lseed:                # different random seeds for the line reranker's trees
    _G2 = LR.GradientBoostingRegressor
    LR.GradientBoostingRegressor = lambda **kw: _G2(**{**kw, "random_state": kw.get("random_state", 0) + a.lseed})
if a.stage == "word":
    import word_reranker_lib as W
    if a.tuned:
        _C = W.GradientBoostingClassifier
        W.GradientBoostingClassifier = lambda **kw: _C(**{**kw, **dict(n_estimators=200, max_depth=2, learning_rate=0.1, subsample=0.6, min_samples_leaf=10)})
        _apply = W.apply_line
        W.apply_line = lambda ld, models, vocab, margin=0.05, kinds=W.KINDS: _apply(ld, models, vocab, margin={"sub": 0.0, "ins": 0.1}, kinds=kinds)
    if a.wseed:            # different random seed for the word classifiers
        _C2 = W.GradientBoostingClassifier
        W.GradientBoostingClassifier = lambda **kw: _C2(**{**kw, "random_state": kw.get("random_state", 0) + a.wseed})
    sys.argv = ["decode_test_word_reranker.py", "--out", a.out, "--base", a.base]
    runpy.run_path(str(ROOT / "scripts/decode_test_word_reranker.py"), run_name="__main__")
else:
    sys.argv = ["decode_test_vote_compliant_rerank10.py", "--pool", ",".join(LR.NAMES), "--out", a.out]
    _p = ROOT / "scripts/decode_test_vote_compliant_rerank10.py"; _src = _p.read_text(encoding="utf-8")
    if a.pptext:     # this script keeps its OWN candidate registry: register the extra text candidate inside it
        _m = 'BASE7 = ['; assert _src.count(_m) == 1
        _src = _src.replace(_m, 'ALL_CANDIDATES["ppft_lm"] = ROOT / "notebooks/kaggle_output_' + a.ftdir + '/test_lm_preds.csv"\n' + _m)
    if a.florence2:  # same: this script's ALL_CANDIDATES is its own copy, separate from decode_test_vote_qwen_arbitrated_nway's
        _m = 'BASE7 = ['; assert _src.count(_m) == 1
        _src = _src.replace(_m, 'ALL_CANDIDATES["florence2"] = ROOT / "notebooks/kaggle_output_' + a.florence2dir + '/test_preds.csv"\n' + _m)
    if a.florence2both:
        _m = 'BASE7 = ['; assert _src.count(_m) == 1
        _src = _src.replace(_m, 'ALL_CANDIDATES["florence2b"] = ROOT / "notebooks/kaggle_output_florence2_ft_r2/test_preds.csv"\n' + _m)
    if a.florence2tta:
        _m = 'BASE7 = ['; assert _src.count(_m) == 1
        _src = _src.replace(_m, 'ALL_CANDIDATES["florence2c"] = ROOT / "notebooks/kaggle_output_florence2_tta/test_preds.csv"\n' + _m)
    if a.florence2r3:
        _m = 'BASE7 = ['; assert _src.count(_m) == 1
        _src = _src.replace(_m, 'ALL_CANDIDATES["florence2d"] = ROOT / "notebooks/kaggle_output_florence2_ft_r3/test_preds.csv"\n' + _m)
    if a.florence2tta2:
        _m = 'BASE7 = ['; assert _src.count(_m) == 1
        _src = _src.replace(_m, 'ALL_CANDIDATES["florence2e"] = ROOT / "notebooks/kaggle_output_florence2_tta2/test_preds.csv"\n' + _m)
    if a.florence2tta3:
        _m = 'BASE7 = ['; assert _src.count(_m) == 1
        _src = _src.replace(_m, 'ALL_CANDIDATES["florence2f"] = ROOT / "notebooks/kaggle_output_florence2_tta3/test_preds.csv"\n' + _m)
    if a.phi35v:
        _m = 'BASE7 = ['; assert _src.count(_m) == 1
        _src = _src.replace(_m, 'ALL_CANDIDATES["phi35v"] = ROOT / "notebooks/kaggle_output_phi35vision_ft/test_preds.csv"\n' + _m)
    if a.phi35vr2:
        _m = 'BASE7 = ['; assert _src.count(_m) == 1
        _src = _src.replace(_m, 'ALL_CANDIDATES["phi35vr2"] = ROOT / "notebooks/kaggle_output_phi35vision_ft_r2_infer/test_preds.csv"\n' + _m)
    if a.internvl35:
        _m = 'BASE7 = ['; assert _src.count(_m) == 1
        _src = _src.replace(_m, 'ALL_CANDIDATES["internvl35"] = ROOT / "notebooks/kaggle_output_internvl35_ft_infer/test_preds.csv"\n' + _m)
    exec(compile(_src, str(_p), "exec"), {"__name__": "__main__", "__file__": str(_p)})
