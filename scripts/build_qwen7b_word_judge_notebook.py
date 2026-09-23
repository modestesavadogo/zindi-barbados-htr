"""Word-level judge notebook: same 7B round-1 scorer as build_qwen7b_judge_notebook.py (imported, not modified),
but reads data/judge_word_inputs/word_variants.csv (built by build_word_judge_inputs.py) from its own dataset
`modestesavadogomaths/barbados-word-variants` and writes wordjudge_val.csv / wordjudge_test.csv.
Nothing is pushed here: after running, dataset create + kernels push are separate, explicit steps.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_qwen7b_judge_notebook as J   # noqa: E402


def sub(s):
    return (s.replace("cand_texts.csv", "word_variants.csv")
             .replace("judge_{split}.csv", "wordjudge_{split}.csv"))


def main():
    src = ROOT / "data/judge_inputs/word_variants.csv"
    d = ROOT / "data/judge_word_inputs"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, d / "word_variants.csv")
    (d / "dataset-metadata.json").write_text(json.dumps({
        "title": "Barbados Word Variants", "id": "modestesavadogomaths/barbados-word-variants",
        "licenses": [{"name": "CC0-1.0"}]}, indent=2), encoding="utf-8")
    cells = [J.cell("markdown", "# Word-level judge: -log P(variante | image) for single-word edits of the base line"),
             J.cell("code", J.SETUP), J.cell("code", J.IMPORTS), J.cell("code", J.MODEL), J.cell("code", J.SCORE),
             J.cell("code", sub(J.RUN))]
    assert "word_variants.csv" in sub(J.RUN) and "wordjudge_" in sub(J.RUN)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
          "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
    k = ROOT / "notebooks" / "qwen7b_word_judge"
    k.mkdir(parents=True, exist_ok=True)
    (k / "qwen7b_word_judge.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": "modestesavadogomaths/barbados-qwen7b-word-judge", "title": "Barbados Qwen7B Word Judge",
        "code_file": "qwen7b_word_judge.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["modestesavadogomaths/barbados-htr-data",
                            "modestesavadogomaths/barbados-qwen7b-round1-checkpoint",
                            "modestesavadogomaths/barbados-word-variants"],
        "competition_sources": [], "kernel_sources": []}, indent=2), encoding="utf-8")
    compile("\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code"), "nb", "exec")
    print("notebook + dataset prepares, syntaxe OK (rien pousse)")


if __name__ == "__main__":
    main()
