# Introduction to Generative Machine Intelligence Systems (IGMIS)

Systems-first lecture notes (in LaTeX) on Large Language Model (LLM) training and inference, video world models, and information retrieval systems, with appendices on GPU architecture and parallel and distributed computing.

> **Note**: This repository contains the author's personal lecture notes, shared publicly as-is. You are welcome to read and fork the repository, but the author has no obligation to respond to issues, review pull requests, or provide support.

## Contents

| Chapter | Topic | Lecture Notes | Lab Guide | Code | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | LLM Training Systems | [01-training/chap01.tex](01-training/chap01.tex) | [01-training/lab01.tex](01-training/lab01.tex) | [tiny_train.py](01-training/code/tiny_train.py) | Draft |
| **02** | LLM Inference Systems | [02-inference/chap02.tex](02-inference/chap02.tex) | Planned | Planned | Draft |
| **03** | World Model Systems | [03-world-model/chap03.tex](03-world-model/chap03.tex) | Planned | Planned | Draft |
| **04** | Information Retrieval Systems | [04-retrieval/chap04.tex](04-retrieval/chap04.tex) | Planned | Planned | Outline |
| **A** | GPU Architecture and Execution (appendix) | [A-gpu/chapA.tex](A-gpu/chapA.tex) | — | — | Draft |
| **B** | Parallel and Distributed Computing (appendix) | [B-parallel/chapB.tex](B-parallel/chapB.tex) | — | — | Draft |

*Lecture notes compile via [igmis.tex](igmis.tex) into [igmis.pdf](igmis.pdf); hands-on lab guides and H100/CPU benchmarks compile via [igmis-labs.tex](igmis-labs.tex) into [igmis-labs.pdf](igmis-labs.pdf).*

## Build PDFs

Requires TeX Live (`pdflatex`, `biber`, and `latexmk`).

```bash
make          # builds both igmis.pdf (lecture notes) and igmis-labs.pdf (lab manual)
make notes    # builds igmis.pdf only
make labs     # builds igmis-labs.pdf only
make clean    # removes auxiliary LaTeX files
```

## Run Toy Examples

Requires Python 3.10+ and PyTorch (`torch`).

```bash
# Default: auto-selects CUDA GPU (tested on NVIDIA H100) with BF16 autocast
python 01-training/code/tiny_train.py

# Force CPU execution (FP32)
python 01-training/code/tiny_train.py --device cpu
```

## Citation

If you find these lecture notes useful in your work, please cite them as:

```bibtex
@misc{zhao2026igmis,
  author       = {Dongfang Zhao},
  title        = {Introduction to Generative Machine Intelligence Systems},
  year         = {2026},
  howpublished = {Lecture notes, University of Washington},
  url          = {https://github.com/hpdic/igmis}
}
```
