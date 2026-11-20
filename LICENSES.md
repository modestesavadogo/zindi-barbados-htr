# Licenses and attribution

This project only uses pretrained base models whose license permits commercial use and redistribution of derivative
(fine-tuned) weights, per the competition's compliance rule (see `RECORD_PIPELINE.md` section 2). All fine-tuning uses
competition data only. This file lists every third-party model/weight actually used in the FINAL submission (F15,
public LB 0.923644138) and its exact license, so weights can be shared with attribution, plus every other model that
was fine-tuned and evaluated but not shipped (participation ended at F15; see `README.md` "Project journey").

| Component | Base model | Publisher | License | Used as |
|---|---|---|---|---|
| `mc2` (multicentury) | Kansallisarkisto/multicentury-htr-model | National Archives of Finland | Apache 2.0 | candidate, fine-tuned |
| `trocr` | microsoft/trocr-large-handwritten | Microsoft | MIT | candidate, fine-tuned |
| `tridis` | TRIDIS pretrained encoder-decoder | magistermilitum | MIT | candidate, fine-tuned |
| `qwen7b`, `qwen7b_r2` | Qwen/Qwen2.5-VL-7B-Instruct | Alibaba/Qwen | Apache 2.0 | candidates, LoRA fine-tuned |
| `q3vl`, `q3full` | Qwen/Qwen3-VL-4B-Instruct | Alibaba/Qwen | Apache 2.0 | candidates, LoRA fine-tuned |
| `ppmed_zs`, `ppocr_ft_r1` | PP-OCRv6 medium (kraken 7.1 port), Zenodo record 21788410 | kraken / PaddleOCR port | Apache 2.0 | CTC voice, zero-shot and fine-tuned |
| `florence2`, `florence2b`, `florence2c`, `florence2e` | florence-community/Florence-2-large (converted from microsoft/Florence-2-large) | Microsoft (converted by the community for native `transformers` support) | MIT | candidates, LoRA fine-tuned (line-folded input); THE key lever behind the final score -- see `RECORD_PIPELINE.md` section 0.0. `florence2c`/`florence2e` reuse `florence2`/`florence2b`'s exact weights (alt-fold decode, no retraining), so they are not separate license/weight entries, just separate inference passes |
| CRNN x6 (`stackmix`, `h128`, `v13`, `v9`, `v8`, `xheight`) | none | own code | n/a | trained from scratch on competition data, no base weights |
| `byt5` character corrector (evaluated, NOT shipped) | google/byt5-small | Google | Apache 2.0 | character-level post-editor, tested and REJECTED as a final-output post-process (F12, -0.00093 vs F10) despite real validated gains on raw single-model outputs -- see `STRATEGY.md` 2026-09-28; not part of the record pipeline |
| MacBERTh (evaluated, not shipped) | emanjavacas/MacBERTh | Manjavacas & Fonteyn | MIT | line-level LM prior, tested and REJECTED (no measurable CV gain, see `STRATEGY.md` 2026-09-27); not part of the record pipeline, listed here only because its weights were downloaded and probed |
| McCATMuS (evaluated, not shipped) | Kansallisarkisto/multicentury-htr-model variant used as `mccatmus_zs` | — | CC-BY 4.0 | zero-shot voice, tested and REJECTED (worse candidate selection, see `STRATEGY.md`); not part of the record pipeline |
| GOT-OCR2.0 (evaluated, NOT shipped) | stepfun-ai/GOT-OCR-2.0-hf | StepFun | Apache 2.0 | zero-shot probe REJECTED: hallucinated fluent modern English on this historical cursive domain (see `STRATEGY.md` 2026-09-27); never fine-tuned |
| Kosmos-2.5 (evaluated, NOT shipped) | microsoft/kosmos-2.5 | Microsoft | MIT | zero-shot probe REJECTED: same hallucination failure mode as GOT-OCR2.0 (see `STRATEGY.md`); never fine-tuned |
| Moondream2 (evaluated, NOT shipped) | vikhyatk/moondream2 | vikhyatk | Apache 2.0 | zero-shot probe PROMISING (0.55 normalized char distance) but never fine-tuned -- no documented LoRA recipe, judged too risky to attempt unsupervised (see `STRATEGY.md` 2026-09-29/30) |
| Phi-3.5-vision-instruct, `phi35v`/`phi35vr2` (evaluated, fine-tuned, NOT shipped) | microsoft/Phi-3.5-vision-instruct | Microsoft | MIT | candidate, LoRA fine-tuned (1 and 2 epochs, two separate runs); added to the ensemble as a 5th/6th candidate in every tested configuration and MADE THE SCORE WORSE every time (F18-F21, see `SUBMISSIONS.md`) -- closed as a lever 2026-10-01 |
| InternVL3.5-2B, `internvl35` (evaluated, fine-tuned, NOT shipped) | OpenGVLab/InternVL3_5-2B-HF | OpenGVLab (Shanghai AI Lab) | Apache 2.0 | candidate, LoRA fine-tuned (4 epochs, native `transformers` integration); the BEST standalone candidate of the entire project (val score 0.866) yet STILL made the ensemble worse when added (F22, see `SUBMISSIONS.md`) -- the project's key late-stage finding, see `README.md` "Project journey" |

Rejected for license reasons (never trained, never shipped):
- Qwen2.5-VL-3B-Instruct: Qwen Research license (non-commercial) -- everything built on it in early exploration (v30, v33) was abandoned.
- CHURRO-3B: same lineage issue as above.

## Attribution text to include when distributing weights or a model card

> This work fine-tunes or uses zero-shot the following pretrained models, all under licenses permitting commercial use
> and redistribution of derivatives: Qwen2.5-VL-7B-Instruct and Qwen3-VL-4B-Instruct (Apache 2.0, Alibaba/Qwen),
> TrOCR-large-handwritten (MIT, Microsoft), the multicentury-htr-model (Apache 2.0, National Archives of Finland),
> TRIDIS (MIT, magistermilitum), PP-OCRv6 (Apache 2.0, kraken/PaddleOCR), and Florence-2 (MIT, Microsoft /
> florence-community). No modification was made to any base model's license terms; fine-tuning used only the
> competition's own training data.

## Pinning

- Base model weights are downloaded by Hugging Face repo ID (see `WEIGHTS_INVENTORY.md` for local fine-tuned checkpoints
  and their sha256; pin the exact HF revision hash in the release manifest before final freeze).
- PP-OCRv6 base weight: pinned by sha256 (Zenodo record 21788410, `medium.safetensors`), not by HF revision -- see
  `WEIGHTS_INVENTORY.md`.
