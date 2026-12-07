#!/usr/bin/env python3
"""Generate Figure 1 (Chapter 1): Full Decoder-Only LLM and Zoomed Transformer Block.

Uses only concepts introduced in Section 1.1 and the opening of Section 1.2
(no forward acronyms such as Q/K/V, RoPE, GQA, MLA, or SwiGLU).

Output: 01-training/figures/transformer_block.pdf
Run:    python3 01-training/figures/gen_transformer_block.py
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Palette matched to igmis preamble.tex
# Strict 1-to-1 visual encoding (zero decorative colors):
#   - Navy blue: ONLY the zoomed Transformer Block container (left stack + dashed frame)
#   - Green:     ONLY the two residual connections (+x, +h)
#   - White/ink: Core computation layers inside the block (Causal Attention, FFN/MoE)
#   - Light gray: Normalization, lookup, and projection layers (all RMSNorm identical)
#   - Monospace navy text (unboxed): All data tensors
NAVY = "#1B4F72"
NAVY_LIGHT = "#D6EAF8"
MUTED = "#566573"
TEXT = "#1C2833"
SLATE_BG = "#F4F6F7"
SLATE_BD = "#85929E"
CORE_BG = "#FFFFFF"
CORE_BD = "#2C3E50"
RES_COLOR = "#117A65"
RES_BG = "#E8F6F3"
PANEL_BG = "#FAFCFD"


def draw_box(ax, x, y, w, h, title, subtitle=None, fc=SLATE_BG, ec=SLATE_BD,
             lw=1.15, title_color=TEXT, title_size=9.4, sub_size=7.7,
             title_y_frac=0.66, sub_y_frac=0.28, zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.12",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(cx, y + h * title_y_frac, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)
        ax.text(cx, y + h * sub_y_frac, subtitle, ha="center", va="center",
                fontsize=sub_size, color=MUTED, linespacing=1.35, zorder=zorder + 1)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)


def draw_arrow(ax, x0, y0, x1, y1, color=TEXT, lw=1.25, zorder=4):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.2,head_width=2.9",
        color=color, linewidth=lw, shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(arr)


def draw_plus(ax, cx, cy, r=0.20, zorder=5):
    circ = Circle((cx, cy), r, facecolor=RES_BG, edgecolor=RES_COLOR, linewidth=1.45, zorder=zorder)
    ax.add_patch(circ)
    ax.text(cx, cy + 0.005, "+", ha="center", va="center",
            fontsize=13.5, fontweight="bold", color=RES_COLOR, zorder=zorder + 1)


def main():
    fig, ax = plt.subplots(figsize=(8.6, 6.5))
    ax.set_xlim(0.0, 12.8)
    ax.set_ylim(0.0, 10.75)
    ax.axis("off")

    # =========================================================================
    # LEFT PANEL: Full Decoder-Only LLM
    # =========================================================================
    lx, lw = 0.25, 3.75
    lcx = lx + lw / 2.0

    ax.text(lcx, 10.42, "Full Decoder-Only LLM", ha="center", va="center",
            fontsize=11.2, fontweight="bold", color=NAVY)

    # 1. Input Token IDs (unboxed monospace tensor, matching Logits / Block input / Block output)
    ax.text(lcx, 9.80, "Token IDs  [B, T]", ha="center", va="center",
            fontsize=8.9, fontweight="bold", family="monospace", color=NAVY)

    # Arrow 1 (0.98)
    draw_arrow(ax, lcx, 9.56, lcx, 8.58)

    # 2. Token Embedding
    draw_box(ax, lx, 7.72, lw, 0.86, "Token Embedding", "Lookup table  [V, D]",
             fc=SLATE_BG, ec=SLATE_BD)

    # Arrow 2 (0.90)
    draw_arrow(ax, lcx, 7.72, lcx, 6.82)
    ax.text(lcx + 0.16, 7.27, "[B, T, D]", ha="left", va="center",
            fontsize=8.3, family="monospace", color=NAVY)

    # 3. Stacked L x Transformer Block
    bx, by, bw, bh = lx, 5.02, lw, 1.76
    for offset in (0.20, 0.10):
        shadow = FancyBboxPatch(
            (bx + offset, by - offset), bw, bh,
            boxstyle="round,pad=0.0,rounding_size=0.12",
            facecolor="#EAF2F8", edgecolor="#7FB3D5", linewidth=0.95, zorder=2,
        )
        ax.add_patch(shadow)
    draw_box(ax, bx, by, bw, bh, "L \u00d7 Transformer Block",
             "Repeated L times in series\n(identical layout, distinct weights)",
             fc=NAVY_LIGHT, ec=NAVY, lw=1.65, title_color=NAVY,
             title_size=9.8, sub_size=7.6, title_y_frac=0.71, sub_y_frac=0.30, zorder=4)

    # Arrow 3 (1.00 from bottom shadow)
    draw_arrow(ax, lcx, by - 0.20, lcx, 3.82)
    ax.text(lcx + 0.16, 4.32, "[B, T, D]", ha="left", va="center",
            fontsize=8.3, family="monospace", color=NAVY)

    # 4. Final Normalization
    draw_box(ax, lx, 3.04, lw, 0.78, "Final Normalization", "RMSNorm",
             fc=SLATE_BG, ec=SLATE_BD, title_size=9.3, sub_size=7.8)

    # Arrow 4 (0.68)
    draw_arrow(ax, lcx, 3.04, lcx, 2.36)

    # 5. LM Head
    draw_box(ax, lx, 1.50, lw, 0.86, "LM Head", "Linear projection  [D, V]",
             fc=SLATE_BG, ec=SLATE_BD)

    # Arrow 5 (0.94)
    draw_arrow(ax, lcx, 1.50, lcx, 0.56)
    ax.text(lcx, 0.22, "Logits  [B, T, V]", ha="center", va="center",
            fontsize=9.0, fontweight="bold", family="monospace", color=NAVY)

    # =========================================================================
    # ZOOM CALLOUT GUIDES + RIGHT PANEL FRAME
    # =========================================================================
    rx, ry, rw, rh = 5.15, 0.86, 7.40, 8.40
    panel = FancyBboxPatch(
        (rx, ry), rw, rh,
        boxstyle="round,pad=0.0,rounding_size=0.16",
        facecolor=PANEL_BG, edgecolor=NAVY, linewidth=1.25, linestyle=(0, (5, 3)), zorder=1,
    )
    ax.add_patch(panel)
    ax.plot([bx + bw + 0.02, rx], [by + bh, ry + rh], color=NAVY, lw=0.95, ls="--", alpha=0.6, zorder=2)
    ax.plot([bx + bw + 0.20, rx], [by - 0.20, ry], color=NAVY, lw=0.95, ls="--", alpha=0.6, zorder=2)

    ax.text(rx + rw / 2.0, 10.42, "Inside One Transformer Block", ha="center", va="center",
            fontsize=11.2, fontweight="bold", color=NAVY)

    # =========================================================================
    # RIGHT PANEL: Inside One Transformer Block (uniform 0.56+ vertical shafts)
    # =========================================================================
    mx = 5.42          # main branch left edge
    mw = 4.58          # main branch box width
    mcx = mx + mw / 2.0
    skip_x = 10.68     # residual connection highway

    # Top entry tensor cleanly above dashed panel
    ax.text(mcx, 9.80, "Block input  x  [B, T, D]", ha="center", va="center",
            fontsize=8.9, fontweight="bold", family="monospace", color=NAVY)

    # ---- SUB-BLOCK 1: RMSNorm -> Causal Attention + Residual ----
    split1_y = 8.92
    draw_arrow(ax, mcx, 9.56, mcx, 8.36)
    ax.plot(mcx, split1_y, "o", markersize=5.2, color=RES_COLOR, zorder=6)

    # RMSNorm 1
    draw_box(ax, mx, 7.66, mw, 0.70, "RMSNorm",
             "Normalize each token vector (length D)",
             fc=SLATE_BG, ec=SLATE_BD, title_size=9.3, sub_size=7.6)

    # Arrow (0.56)
    draw_arrow(ax, mcx, 7.66, mcx, 7.10)

    # Causal Attention (core computation layer)
    draw_box(ax, mx, 6.22, mw, 0.88, "Causal Attention",
             "Combines information from earlier tokens",
             fc=CORE_BG, ec=CORE_BD, lw=1.45, title_color=TEXT,
             title_size=9.6, sub_size=7.8)

    # Arrow into Add 1 (0.56)
    add1_y = 5.46
    draw_arrow(ax, mcx, 6.22, mcx, add1_y + 0.20)
    draw_plus(ax, mcx, add1_y)

    # Residual connection 1
    ax.plot([mcx, skip_x, skip_x], [split1_y, split1_y, add1_y],
            color=RES_COLOR, lw=1.65, zorder=4)
    draw_arrow(ax, skip_x, add1_y, mcx + 0.21, add1_y, color=RES_COLOR, lw=1.65, zorder=4)
    ax.text(skip_x + 0.16, (split1_y + add1_y) / 2.0, "Residual\nconnection\n(+x)",
            ha="left", va="center", fontsize=8.3, fontweight="bold", color=RES_COLOR, linespacing=1.22)

    # Mid arrow from Add 1 to RMSNorm 2 (1.04 total: 0.48 above dot, 0.56 below dot)
    split2_y = 4.78
    draw_arrow(ax, mcx, add1_y - 0.20, mcx, 4.22)
    ax.text(mcx - 0.22, 5.02, "h  [B, T, D]", ha="right", va="center",
            fontsize=8.3, family="monospace", color=NAVY)
    ax.plot(mcx, split2_y, "o", markersize=5.2, color=RES_COLOR, zorder=6)

    # ---- SUB-BLOCK 2: RMSNorm -> FFN / MoE + Residual ----
    # RMSNorm 2
    draw_box(ax, mx, 3.52, mw, 0.70, "RMSNorm",
             "Normalize each token vector (length D)",
             fc=SLATE_BG, ec=SLATE_BD, title_size=9.3, sub_size=7.6)

    # Arrow (0.56)
    draw_arrow(ax, mcx, 3.52, mcx, 2.96)

    # FFN or MoE (core computation layer — same visual style as Causal Attention)
    draw_box(ax, mx, 2.08, mw, 0.88, "FFN (Dense)  or  MoE (Sparse)",
             "Per-token transform (holds most weights)",
             fc=CORE_BG, ec=CORE_BD, lw=1.45, title_color=TEXT,
             title_size=9.6, sub_size=7.8)

    # Arrow into Add 2 (0.56)
    add2_y = 1.32
    draw_arrow(ax, mcx, 2.08, mcx, add2_y + 0.20)
    draw_plus(ax, mcx, add2_y)

    # Residual connection 2
    ax.plot([mcx, skip_x, skip_x], [split2_y, split2_y, add2_y],
            color=RES_COLOR, lw=1.65, zorder=4)
    draw_arrow(ax, skip_x, add2_y, mcx + 0.21, add2_y, color=RES_COLOR, lw=1.65, zorder=4)
    ax.text(skip_x + 0.16, (split2_y + add2_y) / 2.0, "Residual\nconnection\n(+h)",
            ha="left", va="center", fontsize=8.3, fontweight="bold", color=RES_COLOR, linespacing=1.22)

    # Bottom exit arrow (0.66) cleanly crossing dashed panel with arrowhead fully below border
    draw_arrow(ax, mcx, add2_y - 0.20, mcx, 0.46)
    ax.text(mcx, 0.22, "Block output  out  [B, T, D]", ha="center", va="center",
            fontsize=8.9, fontweight="bold", family="monospace", color=NAVY)

    out_path = Path(__file__).resolve().parent / "transformer_block.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
