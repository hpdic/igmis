#!/usr/bin/env python3
"""Generate the generation-loop figure (Chapter 2 opening).

One request answers "What is the capital of France?" with "Paris." in one prefill pass and
two decode steps; the KV cache row underneath grows by one slot per decode step.
Visual style matches 01-training/figures/gen_transformer_block.py.

Output: 02-inference/figures/generation_loop.pdf
Run:    python3 02-inference/figures/gen_generation_loop.py
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#1B4F72"
NAVY_LIGHT = "#D6EAF8"
MUTED = "#566573"
TEXT = "#1C2833"
SLATE_BG = "#F4F6F7"
SLATE_BD = "#85929E"
CORE_BG = "#FFFFFF"
CORE_BD = "#2C3E50"
NEW_BG = "#E8F6F3"
NEW_BD = "#117A65"


def box(ax, x, y, w, h, fc, ec, lw=1.2, r=0.08, zorder=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))


def arrow(ax, x0, y0, x1, y1, color=TEXT, lw=1.2, ls="-", rad=0.0, zorder=4):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=5.0,head_width=2.8",
                                 color=color, linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}", zorder=zorder))


def token(ax, x, y, w, s, fc=SLATE_BG, ec=SLATE_BD):
    box(ax, x, y, w, 0.48, fc, ec, lw=1.0)
    ax.text(x + w / 2, y + 0.24, s, ha="center", va="center", fontsize=7.2,
            family="monospace", color=TEXT, zorder=5)


def main():
    fig, ax = plt.subplots(figsize=(8.6, 3.35))
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(0.05, 5.5)
    ax.axis("off")

    tw, gap = 0.92, 0.10                       # token width and gap
    prompt = ["What", "is", "the", "capital", "of", "France", "?"]
    x0 = 0.15
    px = [x0 + i * (tw + gap) for i in range(len(prompt))]
    p_right = px[-1] + tw
    dw = 1.60
    d1x = p_right + 1.00
    d2x = d1x + dw + 0.70
    stop_x = d2x + dw + 0.80
    slot1 = d1x + (dw - tw) / 2
    slot2 = d2x + (dw - tw) / 2

    tok_y, comp_y, comp_h, kv_y = 4.25, 2.70, 0.95, 1.40

    # ---- Row 1: tokens that enter each forward pass -------------------------
    ax.text(x0, 5.10, "Prompt tokens (question)", ha="left", va="center",
            fontsize=8.6, fontweight="bold", color=NAVY)
    for x, s in zip(px, prompt):
        token(ax, x, tok_y, tw, s)
    token(ax, slot1, tok_y, tw, "Paris", fc=NEW_BG, ec=NEW_BD)
    token(ax, slot2, tok_y, tw, ".", fc=NEW_BG, ec=NEW_BD)
    ax.text((d1x + d2x + dw) / 2, 5.10, "Newest answer token", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=NEW_BD)

    # ---- Row 2: forward passes ------------------------------------------------
    box(ax, x0, comp_y, p_right - x0, comp_h, CORE_BG, CORE_BD, lw=1.45)
    ax.text((x0 + p_right) / 2, comp_y + 0.64, "Prefill", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=TEXT, zorder=5)
    ax.text((x0 + p_right) / 2, comp_y + 0.28, "one forward pass over all 7 prompt tokens",
            ha="center", va="center", fontsize=7.8, color=MUTED, zorder=5)
    for x, label in ((d1x, "Decode 1"), (d2x, "Decode 2")):
        box(ax, x, comp_y, dw, comp_h, CORE_BG, CORE_BD, lw=1.45)
        ax.text(x + dw / 2, comp_y + 0.64, label, ha="center", va="center",
                fontsize=9.2, fontweight="bold", color=TEXT, zorder=5)
        ax.text(x + dw / 2, comp_y + 0.28, "1 token", ha="center", va="center",
                fontsize=7.8, color=MUTED, zorder=5)
    for x in px:
        arrow(ax, x + tw / 2, tok_y, x + tw / 2, comp_y + comp_h)
    for x in (d1x, d2x):
        arrow(ax, x + dw / 2, tok_y, x + dw / 2, comp_y + comp_h)

    # outputs: prefill -> Paris, decode 1 -> ".", decode 2 -> <eos>
    arrow(ax, p_right, comp_y + 0.62, slot1 - 0.02, tok_y + 0.12, color=NEW_BD, rad=0.28)
    arrow(ax, d1x + dw, comp_y + 0.62, slot2 - 0.02, tok_y + 0.12, color=NEW_BD, rad=0.28)
    token(ax, stop_x, tok_y, 0.95, "<eos>", fc=NEW_BG, ec=NEW_BD)
    arrow(ax, d2x + dw, comp_y + 0.62, stop_x - 0.02, tok_y + 0.12, color=NEW_BD, rad=0.28)
    ax.text(stop_x + 0.475, tok_y - 0.28, "stop", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=NEW_BD)

    # ---- Row 3: KV cache (container holds every slot) ------------------------
    kv_top = kv_y + 0.52
    box(ax, x0 - 0.08, kv_y - 0.10, slot2 + tw + 0.16 - x0, 0.62, "#FBFCFD", SLATE_BD, lw=0.9, zorder=2)
    for x in px:
        box(ax, x, kv_y, tw, 0.42, NAVY_LIGHT, NAVY, lw=1.0)
        arrow(ax, x + tw / 2, comp_y, x + tw / 2, kv_y + 0.42, color=NAVY, lw=0.9)
    for sx, x in ((slot1, d1x), (slot2, d2x)):
        box(ax, sx, kv_y, tw, 0.42, NEW_BG, NEW_BD, lw=1.0)
        arrow(ax, sx + tw * 0.72, comp_y, sx + tw * 0.72, kv_y + 0.42, color=NEW_BD, lw=0.9)
        # every decode step reads the whole KV cache
        arrow(ax, x + 0.14, kv_top, x + 0.14, comp_y, color=NAVY, lw=0.9, ls=(0, (3, 2)))
    ax.text(d1x + 0.02, (kv_top + comp_y) / 2, "reads all\ncached K, V", ha="right", va="center",
            fontsize=7.2, color=NAVY, linespacing=1.2)
    ax.text(x0, kv_y - 0.38, "KV cache: one key and one value per token per layer", ha="left",
            va="center", fontsize=8.4, fontweight="bold", color=NAVY)

    # ---- Row 4: phase properties --------------------------------------------
    ax.text((x0 + p_right) / 2, 0.42, "Prefill writes 7 slots;\ncompute-bound; sets TTFT",
            ha="center", va="center", fontsize=8.0, color=TEXT, linespacing=1.25)
    ax.text((d1x + d2x + dw) / 2, 0.42, "Each decode step reads all slots and\nwrites 1; memory-bound; sets TPOT",
            ha="center", va="center", fontsize=8.0, color=TEXT, linespacing=1.25)

    out_path = Path(__file__).resolve().parent / "generation_loop.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
