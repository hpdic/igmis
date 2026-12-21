#!/usr/bin/env python3
"""Generate Figure B.1: Amdahl's law (a) and the roofline model (b).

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
                     "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9})
NAVY = "#1B4F72"; TEXT = "#1C2833"; MUTED = "#566573"; GOLD = "#B7950B"
OUT = Path(__file__).resolve().parent

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))

# (a) Amdahl's law
p = np.logspace(0, np.log10(1024), 200)
styles = [(0.01, "-", NAVY), (0.05, "--", "#117A65"), (0.10, "-.", GOLD),
          (0.25, ":", "#A93226"), (0.50, (0, (5, 1, 1, 1)), MUTED)]
for f, ls, c in styles:
    ax1.plot(p, 1.0 / (f + (1 - f) / p), ls=ls, color=c, lw=1.6, label=f"f = {int(f*100)}%")
ax1.plot(p, p, color="#BFC9CA", lw=1.0, label="ideal, S = p")
ax1.set_xscale("log", base=2); ax1.set_yscale("log", base=10)
ax1.set_xlabel("Number of cores p"); ax1.set_ylabel("Speedup S(p)")
ax1.set_title("(a) Amdahl's law", fontsize=9.5, fontweight="bold", color=TEXT)
ax1.legend(fontsize=7, frameon=False, loc="upper left")
ax1.grid(True, which="major", color="#EAECEE", lw=0.6)

# (b) Roofline: P = 1000 GFLOP/s, B = 80 GB/s
P, B = 1000.0, 80.0
I = np.logspace(-1.5, 3, 300)
ax2.plot(I, np.minimum(P, B * I), color=NAVY, lw=2.0)
ridge = P / B
ax2.axvline(ridge, color=MUTED, ls="--", lw=0.8)
ax2.text(ridge * 1.15, 1.2, f"ridge point\nI* = P / B = {ridge:g}", fontsize=7, color=MUTED)
ax2.plot([0.25], [B * 0.25], "o", color=GOLD, ms=6, zorder=5)
ax2.annotate("array sum\nI = 0.25, 20 GFLOPS", (0.25, 20), xytext=(0.06, 90),
             fontsize=7, color=TEXT, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax2.plot([1000 / 6], [P], "o", color=GOLD, ms=6, zorder=5)
ax2.annotate("matrix multiplication\nn = 1,000, I = 167", (1000 / 6, P),
             xytext=(16, 40), fontsize=7, color=TEXT,
             arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax2.text(0.04, 0.6, "memory-bound\nperf = I x B", fontsize=7, color=NAVY)
ax2.text(0.6, 1500, "compute-bound: perf = P", fontsize=7, color=NAVY)
ax2.set_xscale("log"); ax2.set_yscale("log")
ax2.set_xlim(10 ** -1.5, 1000); ax2.set_ylim(0.5, 3000)
ax2.set_xlabel("Arithmetic intensity I (FLOPs per byte)")
ax2.set_ylabel("Attainable GFLOPS")
ax2.set_title("(b) Roofline, P = 1,000 GFLOPS, B = 80 GB/s", fontsize=9.5,
              fontweight="bold", color=TEXT)
ax2.grid(True, which="major", color="#EAECEE", lw=0.6)

fig.tight_layout(w_pad=1.5)
fig.savefig(OUT / "models.pdf", bbox_inches="tight", pad_inches=0.02)
