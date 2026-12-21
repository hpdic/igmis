#!/usr/bin/env python3
"""Generate the two GPU architecture figures of Appendix A.

Outputs: A-gpu/figures/sm_a100.pdf, A-gpu/figures/memory_hierarchy.pdf,
         A-gpu/figures/coalescing.pdf
Run:     python3 A-gpu/figures/gen_gpu_arch.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
                     "pdf.fonttype": 42, "ps.fonttype": 42})

NAVY = "#1B4F72"; NAVY_LIGHT = "#D6EAF8"; TEXT = "#1C2833"; MUTED = "#566573"
SLATE_BG = "#F4F6F7"; SLATE_BD = "#85929E"; GOLD_BG = "#FCF3CF"; GOLD_BD = "#B7950B"
GREEN_BG = "#E8F6F3"; GREEN_BD = "#117A65"
OUT = Path(__file__).resolve().parent


def box(ax, x, y, w, h, text, fc=SLATE_BG, ec=SLATE_BD, size=8.5, bold=False,
        color=TEXT, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=fc, edgecolor=ec, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", color=color, linespacing=1.25)


def processing_block(ax, x, y, idx):
    w, h = 4.6, 3.3
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor="white", edgecolor=NAVY, linewidth=1.2))
    ax.text(x + 0.12, y + h - 0.2, f"Processing block {idx}", ha="left", va="center",
            fontsize=8.5, fontweight="bold", color=NAVY)
    box(ax, x + 0.12, y + 2.55, w - 0.24, 0.38, "Warp scheduler + dispatch unit",
        fc=GOLD_BG, ec=GOLD_BD, size=8)
    box(ax, x + 0.12, y + 2.05, w - 0.24, 0.38, "Register file (16,384 x 32-bit = 64 KB)", size=8)
    units = [("16", "INT32"), ("16", "FP32"), ("8", "FP64"), ("1", "Tensor\nCore")]
    uw = (w - 0.24 - 3 * 0.1) / 4
    for i, (n, name) in enumerate(units):
        ux = x + 0.12 + i * (uw + 0.1)
        fc, ec = (GREEN_BG, GREEN_BD) if name.startswith("Tensor") else (NAVY_LIGHT, NAVY)
        box(ax, ux, y + 0.62, uw, 1.3, f"{n}\n{name}", fc=fc, ec=ec, size=8.5, bold=True)
    box(ax, x + 0.12, y + 0.12, w - 0.24, 0.38, "8 load and store units", size=8)


def sm_figure():
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 8.4); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.05, 0.05), 9.9, 8.25, boxstyle="round,pad=0,rounding_size=0.1",
                                facecolor="#FAFCFD", edgecolor=TEXT, linewidth=1.3))
    ax.text(5, 8.0, "Streaming multiprocessor (SM) of the NVIDIA A100", ha="center",
            va="center", fontsize=10, fontweight="bold", color=TEXT)
    processing_block(ax, 0.3, 4.15, 0); processing_block(ax, 5.1, 4.15, 1)
    processing_block(ax, 0.3, 0.75, 2); processing_block(ax, 5.1, 0.75, 3)
    box(ax, 0.3, 0.2, 9.4, 0.42, "192 KB L1 cache and shared memory, shared by the 4 processing blocks",
        fc=NAVY, ec=NAVY, size=8.5, bold=True, color="white")
    fig.savefig(OUT / "sm_a100.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def arrow(ax, x0, y0, x1, y1, label=None, side="right"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="<|-|>", mutation_scale=11,
                                 color=TEXT, linewidth=1.1))
    if label:
        dx = 0.12 if side == "right" else -0.12
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2, label, ha="left" if side == "right" else "right",
                va="center", fontsize=8.5, color=GOLD_BD, fontweight="bold")


def hierarchy_figure():
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.3); ax.axis("off")
    # GPU chip boundary
    ax.add_patch(FancyBboxPatch((0.1, 2.55), 6.2, 3.65, boxstyle="round,pad=0,rounding_size=0.1",
                                facecolor="white", edgecolor=NAVY, linewidth=1.4))
    ax.text(3.2, 5.95, "GPU chip (NVIDIA A100 80 GB PCIe)", ha="center", va="center",
            fontsize=9, fontweight="bold", color=NAVY)
    cols, rows = 12, 3
    cw, ch, gx, gy = 0.42, 0.22, 0.06, 0.06
    x0, y0 = 0.45, 4.75
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(FancyBboxPatch((x0 + c * (cw + gx), y0 + r * (ch + gy)), cw, ch,
                                        boxstyle="round,pad=0,rounding_size=0.03",
                                        facecolor=NAVY_LIGHT, edgecolor=NAVY, linewidth=0.6))
    ax.text(3.2, 4.4, "108 SMs, each with registers, an L1 cache,\n"
            "and shared memory; L1 latency: 39 cycles (28 ns)", ha="center", va="center", fontsize=7.6, color=TEXT)
    arrow(ax, 3.2, 4.08, 3.2, 3.62)
    box(ax, 0.6, 2.75, 5.2, 0.85, "L2 cache: 40 MB, shared by all SMs\nlatency: 211 cycles (150 ns)",
        fc=NAVY, ec=NAVY, size=8.5, bold=True, color="white")
    arrow(ax, 3.2, 2.73, 3.2, 1.62, "1,594 GB/s")
    box(ax, 0.6, 0.55, 5.2, 1.05, "HBM (GPU memory): 80 GB\nlatency: 555 cycles (393 ns)",
        fc=GOLD_BG, ec=GOLD_BD, size=8.5, bold=True)
    ax.text(3.2, 0.3, "off the GPU chip, in the same package", ha="center", va="center",
            fontsize=7.5, color=MUTED)
    arrow(ax, 5.85, 1.07, 7.25, 1.07)
    ax.text(6.55, 1.33, "PCIe", ha="center", va="center", fontsize=8.5, color=TEXT, fontweight="bold")
    ax.text(6.55, 0.8, "13 GB/s", ha="center", va="center", fontsize=8.5, color=GOLD_BD, fontweight="bold")
    box(ax, 7.3, 0.55, 2.65, 1.05, "CPU and\nhost memory: 503 GB", size=8, bold=True)
    fig.savefig(OUT / "memory_hierarchy.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def cells(ax, x, y, n, w, h, used, fc_used="#F4D03F", ec=GOLD_BD):
    for i in range(n):
        ax.add_patch(FancyBboxPatch((x + i * w, y), w, h, boxstyle="square,pad=0",
                                    facecolor=fc_used if used(i) else "white",
                                    edgecolor=SLATE_BD, linewidth=0.5))
    ax.add_patch(FancyBboxPatch((x, y), n * w, h, boxstyle="square,pad=0",
                                facecolor="none", edgecolor=ec, linewidth=1.3))


def thread_box(ax, x, y, w, h, label):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.03",
                                facecolor=NAVY_LIGHT, edgecolor=NAVY, linewidth=0.6))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=5.6, color=NAVY)


def coalescing_figure():
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.6); ax.axis("off")
    # (a) coalesced: thread t reads float t
    w = 0.27; x0 = 1.2
    ax.text(0.05, 5.35, "(a) Thread t reads float t: 4 transactions, 128 of 128 bytes used",
            ha="left", va="center", fontsize=8.5, fontweight="bold", color=TEXT)
    ax.text(0.05, 4.72, "Warp", ha="left", va="center", fontsize=8, color=NAVY, fontweight="bold")
    ax.text(0.05, 3.62, "Memory", ha="left", va="center", fontsize=8, color=GOLD_BD, fontweight="bold")
    for t in range(32):
        thread_box(ax, x0 + t * w + 0.02, 4.55, w - 0.04, 0.34, str(t))
        ax.add_patch(FancyArrowPatch((x0 + t * w + w / 2, 4.53), (x0 + t * w + w / 2, 3.84),
                                     arrowstyle="-|>", mutation_scale=5, color=TEXT, linewidth=0.5))
    for seg in range(4):
        cells(ax, x0 + seg * 8 * w, 3.45, 8, w, 0.36, used=lambda i: True)
        ax.text(x0 + seg * 8 * w + 4 * w, 3.25, "32-byte segment", ha="center", va="center",
                fontsize=7, color=MUTED)
    # (b) strided: thread t reads float 32 t
    ax.text(0.05, 2.65, "(b) Thread t reads float 32t: 32 transactions, 128 of 1,024 bytes used",
            ha="left", va="center", fontsize=8.5, fontweight="bold", color=TEXT)
    ax.text(0.05, 2.02, "Warp", ha="left", va="center", fontsize=8, color=NAVY, fontweight="bold")
    ax.text(0.05, 0.92, "Memory", ha="left", va="center", fontsize=8, color=GOLD_BD, fontweight="bold")
    cw = 0.12; seg_w = 8 * cw; gap = 0.13
    for t in range(7):
        sx = x0 + t * (seg_w + gap)
        thread_box(ax, sx + 0.02, 1.85, w - 0.04, 0.34, str(t))
        ax.add_patch(FancyArrowPatch((sx + w / 2, 1.83), (sx + cw / 2, 1.14),
                                     arrowstyle="-|>", mutation_scale=5, color=TEXT, linewidth=0.5))
        cells(ax, sx, 0.75, 8, cw, 0.36, used=lambda i: i == 0)
        ax.text(sx + seg_w / 2, 0.55, "segment %d" % t, ha="center", va="center", fontsize=6.5,
                color=MUTED)
    ax.text(x0 + 7 * (seg_w + gap) + 0.25, 0.93, "... 32 segments", ha="left", va="center",
            fontsize=8, color=TEXT)
    ax.text(x0 + 7 * (seg_w + gap) + 0.25, 2.02, "... thread 31", ha="left", va="center",
            fontsize=8, color=TEXT)
    ax.text(x0, 0.2, "Shaded cells: floats that a thread needs. White cells: bytes that a 32-byte "
            "transaction moves without use.", ha="left", va="center", fontsize=7, color=MUTED)
    fig.savefig(OUT / "coalescing.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    sm_figure()
    hierarchy_figure()
    coalescing_figure()
