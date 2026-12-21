#!/usr/bin/env python3
"""Generate Figure B.1: Amdahl's law (a), Gustafson's law (b), and the roofline model (c).

Output: B-parallel/figures/models.pdf
Run:    python3 B-parallel/figures/gen_models.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8})
NAVY = "#1B4F72"; TEXT = "#1C2833"; MUTED = "#566573"; GOLD = "#B7950B"
GREEN = "#117A65"; RED = "#A93226"; IDEAL = "#BFC9CA"
OUT = Path(__file__).resolve().parent

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.6))
p = np.logspace(0, np.log10(1024), 200)

# (a) Amdahl's law for several serial shares
for f, ls, c in [(0.01, "-", NAVY), (0.05, "--", GREEN), (0.10, "-.", GOLD),
                 (0.25, ":", RED), (0.50, (0, (5, 1, 1, 1)), MUTED)]:
    ax1.plot(p, 1.0 / (f + (1 - f) / p), ls=ls, color=c, lw=1.5, label=f"f = {int(f * 100)}%")
ax1.plot(p, p, color=IDEAL, lw=1.0, label="ideal, S = p")
ax1.set_title("(a) Amdahl's law", fontsize=8.5, fontweight="bold", color=TEXT)
ax1.legend(fontsize=6.5, frameon=False, loc="upper left")

# (b) Gustafson's law against Amdahl's law at a 5% serial share
ax2.plot(p, p, color=IDEAL, lw=1.0, label="ideal, S = p")
ax2.plot(p, 0.05 + p * 0.95, color=NAVY, lw=1.6, label="Gustafson, s = 5%")
ax2.plot(p, 1.0 / (0.05 + 0.95 / p), color=GREEN, ls="--", lw=1.6, label="Amdahl, f = 5%")
ax2.set_title("(b) Gustafson's law", fontsize=8.5, fontweight="bold", color=TEXT)
ax2.legend(fontsize=6.5, frameon=False, loc="upper left")

for ax in (ax1, ax2):
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=10)
    ax.set_xticks([1, 4, 16, 64, 256, 1024]); ax.set_xticklabels(["1", "4", "16", "64", "256", "1024"])
    ax.set_xlabel("Number of cores p"); ax.set_ylabel("Speedup S(p)")
    ax.set_ylim(0.8, 2000)
    ax.grid(True, which="major", color="#EAECEE", lw=0.6)

# (c) Roofline with P = 1000 GFLOPS and B = 80 GB/s
P, B = 1000.0, 80.0
I = np.logspace(-1.5, 3, 300)
ax3.plot(I, np.minimum(P, B * I), color=NAVY, lw=1.8)
ridge = P / B
ax3.axvline(ridge, color=MUTED, ls="--", lw=0.8)
LBL = dict(fc="white", ec="none", pad=0.6)
ax3.text(ridge * 1.2, 1.1, "ridge point\nI* = 12.5", fontsize=6.3, color=MUTED, va="bottom", bbox=LBL)
ax3.plot([0.25], [B * 0.25], "o", color=GOLD, ms=5, zorder=5)
ax3.annotate("array sum\nI = 0.25\n20 GFLOPS", (0.25, 20), xytext=(0.5, 1.15), fontsize=6.3,
             color=TEXT, bbox=LBL, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax3.plot([1000 / 6], [P], "o", color=GOLD, ms=5, zorder=5)
ax3.annotate("matrix mult.\nn = 1,000\nI = 167", (1000 / 6, P), xytext=(28, 18), fontsize=6.3,
             color=TEXT, bbox=LBL, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax3.text(0.04, 150, "memory-\nbound", fontsize=6.3, color=NAVY, bbox=LBL)
ax3.text(15, 1500, "compute-\nbound", fontsize=6.3, color=NAVY, va="bottom")
ax3.set_xscale("log"); ax3.set_yscale("log")
ax3.set_xlim(10 ** -1.5, 1000); ax3.set_ylim(0.8, 5000)
ax3.set_xlabel("FLOPs per byte I"); ax3.set_ylabel("Attainable GFLOPS")
ax3.set_title("(c) Roofline", fontsize=8.5, fontweight="bold", color=TEXT)
ax3.grid(True, which="major", color="#EAECEE", lw=0.6)

fig.tight_layout(w_pad=1.0)
fig.savefig(OUT / "models.pdf", bbox_inches="tight", pad_inches=0.02)
