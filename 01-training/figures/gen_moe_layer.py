#!/usr/bin/env python3
"""Generate the Mixture-of-Experts figure (Chapter 1, Section 1.2.3).

Left panel: one DeepSeek-V3 MoE layer processing one token vector u_t.
Right panel: inside one routed expert (a two-layer SwiGLU FFN).
Visual style matches gen_transformer_block.py (Figure 1.1).

Output: 01-training/figures/moe_layer.pdf
Run:    python3 01-training/figures/gen_moe_layer.py
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Palette shared with gen_transformer_block.py
NAVY = "#1B4F72"
NAVY_LIGHT = "#D6EAF8"
MUTED = "#566573"
TEXT = "#1C2833"
SLATE_BG = "#F4F6F7"
SLATE_BD = "#85929E"
CORE_BG = "#FFFFFF"
CORE_BD = "#2C3E50"
PANEL_BG = "#FAFCFD"
SKIP_BG = "#EEF0F1"
SKIP_BD = "#C5CBD0"


def draw_box(ax, x, y, w, h, title, subtitle=None, fc=SLATE_BG, ec=SLATE_BD,
             lw=1.15, title_color=TEXT, title_size=9.2, sub_size=7.6,
             title_y_frac=0.66, sub_y_frac=0.28, zorder=3):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.10",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))
    cx = x + w / 2.0
    if subtitle:
        ax.text(cx, y + h * title_y_frac, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)
        ax.text(cx, y + h * sub_y_frac, subtitle, ha="center", va="center",
                fontsize=sub_size, color=MUTED, linespacing=1.3, zorder=zorder + 1)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=zorder + 1)


def draw_arrow(ax, x0, y0, x1, y1, color=TEXT, lw=1.2, ls="-", zorder=4):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>,head_length=5.0,head_width=2.8",
        color=color, linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=zorder))


def tensor(ax, x, y, s, ha="center", size=8.2, bold=False):
    ax.text(x, y, s, ha=ha, va="center", fontsize=size, family="monospace",
            fontweight="bold" if bold else "normal", color=NAVY)


def main():
    fig, ax = plt.subplots(figsize=(8.6, 6.15))
    ax.set_xlim(0.0, 12.8)
    ax.set_ylim(0.85, 10.0)
    ax.set_aspect("equal")
    ax.axis("off")

    # =========================================================================
    # LEFT PANEL: one MoE layer, one token
    # =========================================================================
    sh_x, sh_w = 0.10, 1.90            # shared expert column
    ro_x, ro_w = 2.30, 2.20            # router column
    gr_x, gr_w = 5.25, 2.20            # routed-expert container
    sh_c, ro_c, gr_c = sh_x + sh_w / 2, ro_x + ro_w / 2, gr_x + gr_w / 2
    left_c = (sh_x + gr_x + gr_w) / 2

    ax.text(left_c, 9.72, "One MoE Layer (One Token)", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color=NAVY)
    tensor(ax, ro_c, 9.18, r"Token vector  $u_t$  [D]", size=8.8, bold=True)

    # Fan-out of u_t to the three columns
    split_y, top_y = 8.58, 8.10
    ax.plot([ro_c, ro_c], [8.95, split_y], color=TEXT, lw=1.2, zorder=4)
    ax.plot([sh_c, gr_c], [split_y, split_y], color=TEXT, lw=1.2, zorder=4)
    ax.plot(ro_c, split_y, "o", markersize=4.6, color=TEXT, zorder=6)
    for cx in (sh_c, ro_c, gr_c):
        draw_arrow(ax, cx, split_y, cx, top_y)

    # Shared expert
    draw_box(ax, sh_x, 7.25, sh_w, 0.85, "Shared Expert", "always runs",
             fc=CORE_BG, ec=CORE_BD, lw=1.45, title_size=8.1)

    # Router -> Top-8 + normalize
    draw_box(ax, ro_x, 7.25, ro_w, 0.85, "Router", r"$W_{\mathrm{router}}$  [D, 256]")
    draw_arrow(ax, ro_c, 7.25, ro_c, 6.55)
    tensor(ax, ro_c - 0.10, 6.90, "256 scores", ha="right", size=7.6)
    draw_box(ax, ro_x, 5.55, ro_w, 1.00, "Top-8",
             "keep 8 largest scores,\nscale to sum to 1",
             title_size=8.9, sub_size=7.2, title_y_frac=0.72, sub_y_frac=0.32)

    # Routed experts: 16 x 16 grid, 8 selected
    ax.add_patch(FancyBboxPatch(
        (gr_x, 4.40), gr_w, 3.70, boxstyle="round,pad=0.0,rounding_size=0.10",
        facecolor=CORE_BG, edgecolor=CORE_BD, linewidth=1.45, zorder=3))
    ax.text(gr_c, 7.84, "Routed Experts", ha="center", va="center",
            fontsize=8.9, fontweight="bold", color=TEXT, zorder=4)
    cell, n = 0.125, 16
    g0x = gr_c - cell * n / 2
    g0y = 5.50
    selected = {(1, 15), (2, 6), (4, 11), (6, 2), (8, 13), (10, 7), (12, 0), (14, 9)}
    zoom_cell = (1, 15)
    for r in range(n):
        for c in range(n):
            x = g0x + c * cell
            y = g0y + (n - 1 - r) * cell
            on = (r, c) in selected
            ax.add_patch(Rectangle(
                (x + 0.012, y + 0.012), cell - 0.024, cell - 0.024,
                facecolor=NAVY if on else SKIP_BG, edgecolor=NAVY if on else SKIP_BD,
                linewidth=0.4, zorder=5 if on else 4))
    ax.text(gr_c, 4.92, "256 experts: 8 run,\n248 skipped", ha="center", va="center",
            fontsize=7.2, color=MUTED, linespacing=1.3, zorder=4)

    # Router selects the experts (dashed) and weights their outputs
    draw_arrow(ax, ro_x + ro_w, 6.05, gr_x, 6.05, color=NAVY, lw=1.1, ls=(0, (3, 2)))
    ax.text((ro_x + ro_w + gr_x) / 2, 5.86, "select", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=NAVY)

    # Weighted sum
    ws_y, ws_h = 2.10, 0.90
    draw_box(ax, sh_x, ws_y, gr_x + gr_w - sh_x, ws_h, "Weighted Sum",
             r"$\Sigma_i$ weight$_i$ $\times$ routed output$_i$  +  shared output",
             fc=CORE_BG, ec=CORE_BD, lw=1.45, title_size=9.2, sub_size=7.8,
             title_y_frac=0.70, sub_y_frac=0.30)
    draw_arrow(ax, sh_c, 7.25, sh_c, ws_y + ws_h)
    tensor(ax, sh_c + 0.10, 4.70, "[D]", ha="left", size=7.6)
    draw_arrow(ax, ro_c, 5.55, ro_c, ws_y + ws_h)
    tensor(ax, ro_c - 0.10, 4.20, "8 weights\n(sum to 1)", ha="right", size=7.6)
    draw_arrow(ax, gr_c, 4.40, gr_c, ws_y + ws_h)
    tensor(ax, gr_c + 0.10, 3.70, "8 outputs\n[D] each", ha="left", size=7.6)

    draw_arrow(ax, left_c, ws_y, left_c, 1.40)
    tensor(ax, left_c, 1.16, "MoE output  [D]", size=8.8, bold=True)

    # =========================================================================
    # ZOOM: one selected expert -> right panel
    # =========================================================================
    rx, ry, rw, rh = 7.95, 1.85, 4.75, 6.75
    ax.add_patch(FancyBboxPatch(
        (rx, ry), rw, rh, boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=PANEL_BG, edgecolor=NAVY, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1))
    zr, zc = zoom_cell
    zx = g0x + zc * cell + cell
    zy = g0y + (n - 1 - zr) * cell
    ax.plot([zx, rx], [zy + cell, ry + rh], color=NAVY, lw=0.9, ls="--", alpha=0.6, zorder=6)
    ax.plot([zx, rx], [zy, ry], color=NAVY, lw=0.9, ls="--", alpha=0.6, zorder=6)

    # =========================================================================
    # RIGHT PANEL: inside one expert (two-layer SwiGLU FFN)
    # =========================================================================
    rc = rx + rw / 2
    ax.text(rc, 9.72, "Inside One Expert (SwiGLU FFN)", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color=NAVY)
    tensor(ax, rc, 9.18, r"Expert input  $u_t$  [D]", size=8.8, bold=True)

    bw, bh = 1.45, 0.80
    b1x, b2x = rx + 0.25, rx + rw - 0.25 - bw
    b1c, b2c = b1x + bw / 2, b2x + bw / 2
    w_y = 6.85
    split2 = 7.95
    ax.plot([rc, rc], [8.95, split2], color=TEXT, lw=1.2, zorder=4)
    ax.plot([b1c, b2c], [split2, split2], color=TEXT, lw=1.2, zorder=4)
    ax.plot(rc, split2, "o", markersize=4.6, color=TEXT, zorder=6)
    draw_arrow(ax, b1c, split2, b1c, w_y + bh)
    draw_arrow(ax, b2c, split2, b2c, w_y + bh)

    draw_box(ax, b1x, w_y, bw, bh, r"$W_1$", "[D, D_ff]", fc=CORE_BG, ec=CORE_BD, lw=1.45)
    draw_box(ax, b2x, w_y, bw, bh, r"$W_2$", "[D, D_ff]", fc=CORE_BG, ec=CORE_BD, lw=1.45)
    ax.text(rc, w_y + bh / 2, "Layer 1\n(parallel)", ha="center", va="center",
            fontsize=7.6, fontstyle="italic", color=MUTED, linespacing=1.25)

    silu_y = 5.55
    draw_arrow(ax, b1c, w_y, b1c, silu_y + 0.62)
    draw_box(ax, b1x, silu_y, bw, 0.62, "SiLU", fc=SLATE_BG, ec=SLATE_BD, title_size=8.9)

    mul_y, r = 4.75, 0.22
    ax.plot([b1c, b1c], [silu_y, mul_y], color=TEXT, lw=1.2, zorder=4)
    draw_arrow(ax, b1c, mul_y, rc - r, mul_y)
    ax.plot([b2c, b2c], [w_y, mul_y], color=TEXT, lw=1.2, zorder=4)
    draw_arrow(ax, b2c, mul_y, rc + r, mul_y)
    ax.add_patch(Circle((rc, mul_y), r, facecolor=CORE_BG, edgecolor=CORE_BD, linewidth=1.4, zorder=5))
    ax.text(rc, mul_y, "⊙", ha="center", va="center", fontsize=14, color=TEXT, zorder=6)

    w3_y = 2.85
    draw_arrow(ax, rc, mul_y - r, rc, w3_y + bh)
    tensor(ax, rc + 0.12, 4.08, "intermediate\nlayer  [D_ff]", ha="left", size=7.6)
    w3x = rc - bw / 2
    draw_box(ax, w3x, w3_y, bw, bh, r"$W_3$", "[D_ff, D]", fc=CORE_BG, ec=CORE_BD, lw=1.45)
    ax.text(w3x - 0.15, w3_y + bh / 2, "Layer 2", ha="right", va="center",
            fontsize=7.6, fontstyle="italic", color=MUTED)

    draw_arrow(ax, rc, w3_y, rc, 1.40)
    tensor(ax, rc, 1.16, "Expert output  [D]", size=8.8, bold=True)

    out_path = Path(__file__).resolve().parent / "moe_layer.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
