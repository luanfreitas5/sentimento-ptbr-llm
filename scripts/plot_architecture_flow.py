"""Gera o fluxo das etapas do pipeline e das camadas de dados (arquitetura medalhão).

Uso: ``uv run python scripts/plot_architecture_flow.py``
Saída: ``reports/figures/diagrama_arquitetura_fluxo.{png,svg,pdf}``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
from plot_methodology_diagram import COLORS, INK, draw_arrow, draw_box

OUT_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"
# Camadas medalhão (preenchimento, borda) e saída de relatórios.
LAYERS = {
    "bronze": ("#EBC9A5", "#A9622B"),
    "silver": ("#DDE2E7", "#6B7785"),
    "gold": ("#F7DC7A", "#B8860B"),
    "reports": ("#CDEBD3", "#006633"),
}


def draw_cylinder(ax, cx, cy, w, h, layer, title, lines):
    """Desenha um cilindro (banco de dados) centrado em (cx, cy) com texto."""
    fc, ec = LAYERS[layer]
    eh = 0.045
    x, y = cx - w / 2, cy - h / 2
    ax.add_patch(Ellipse((cx, y + eh / 2), w, eh, fc=fc, ec=ec, lw=1.6, zorder=1))
    ax.add_patch(Rectangle((x, y + eh / 2), w, h - eh, fc=fc, ec="none", zorder=2))
    ax.plot([x, x], [y + eh / 2, y + h - eh / 2], color=ec, lw=1.6, zorder=3)
    ax.plot([x + w, x + w], [y + eh / 2, y + h - eh / 2], color=ec, lw=1.6, zorder=3)
    ax.add_patch(Ellipse((cx, y + h - eh / 2), w, eh, fc=fc, ec=ec, lw=1.6, zorder=4))
    ax.text(
        cx,
        y + h - eh - 0.012,
        title,
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        color=INK,
        zorder=5,
    )
    for i, line in enumerate(lines):
        ax.text(
            cx,
            y + h - eh - 0.060 - i * 0.034,
            line,
            ha="center",
            va="top",
            fontsize=8.2,
            color=INK,
            zorder=5,
        )


def draw_stage_box(ax, cx, cy, w, h, color, name, subtitle):
    draw_box(ax, cx - w / 2, cy - h / 2, w, h, "#FFFFFF", color, lw=2.0)
    ax.text(
        cx,
        cy + 0.020,
        name,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        family="monospace",
        color=color,
    )
    ax.text(cx, cy - 0.028, subtitle, ha="center", va="center", fontsize=8.4, color=INK)


def main() -> None:
    fig, ax = plt.subplots(figsize=(20, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 0.92)
    ax.axis("off")

    n, w = 6, 0.13
    gap = (0.976 - n * w) / (n - 1)
    cxs = [0.012 + w / 2 + i * (w + gap) for i in range(n)]
    y1 = 0.78
    sh, ch = 0.17, 0.25

    draw_cylinder(
        ax,
        cxs[0],
        y1,
        w,
        ch,
        "bronze",
        "BRONZE",
        ["tweets brutos por usuário", "catálogo (catalog.json)", "imutável"],
    )
    draw_stage_box(ax, cxs[1], y1, w, sh, COLORS[0], "ingestion", "coleta e catálogo")
    draw_stage_box(ax, cxs[2], y1, w, sh, COLORS[1], "preprocessing", "normalização e filtros")
    draw_cylinder(
        ax,
        cxs[3],
        y1,
        w,
        ch,
        "silver",
        "SILVER",
        ["corpus normalizado", "64.086 posts", "limpo, tipado, validado"],
    )
    draw_stage_box(ax, cxs[4], y1, w, sh, COLORS[2], "labeling", "8 BERT + 2 gold sets")
    draw_cylinder(
        ax,
        cxs[5],
        y1,
        w,
        ch,
        "gold",
        "GOLD",
        ["rótulos do Hugging Face", "gold sets (2.000 posts)", "corpus rotulado"],
    )
    for i in range(n - 1):
        draw_arrow(ax, (cxs[i] + w / 2 + 0.003, y1), (cxs[i + 1] - w / 2 - 0.003, y1), lw=1.8)

    # Etapas de análise: leem a camada gold e escrevem em reports/.
    y2, bw, bh = 0.455, 0.19, 0.17
    centers = [0.36, 0.56, 0.76]
    stages = [
        (COLORS[3], "label_consensus", "κ de Fleiss, α de Krippendorff"),
        (COLORS[3], "comparative_evaluation", "κ, Macro F1, McNemar, IC 95%"),
        (COLORS[4], "hypotheses", "HypotheSAEs: SAE + hipóteses"),
    ]
    bus_y = 0.625
    gx = cxs[5]
    ax.plot([gx, gx], [y1 - ch / 2 - 0.005, bus_y], color=INK, lw=1.8, zorder=1)
    ax.plot([min(centers), gx], [bus_y, bus_y], color=INK, lw=1.8, zorder=1)
    for c, (color, name, sub) in zip(centers, stages, strict=True):
        draw_arrow(ax, (c, bus_y), (c, y2 + bh / 2 + 0.004), lw=1.8)
        draw_stage_box(ax, c, y2, bw, bh, color, name, sub)

    yr = 0.17
    draw_cylinder(
        ax,
        0.56,
        yr,
        0.20,
        0.22,
        "reports",
        "reports/",
        ["tabelas, métricas, figuras", "hipóteses e evidências"],
    )
    for c in centers:
        tx = 0.56 + (c - 0.56) * 0.45
        draw_arrow(ax, (c, y2 - bh / 2 - 0.004), (tx, yr + 0.11 + 0.004), lw=1.8)

    ax.text(
        0.012,
        0.0,
        "Contratos de dados (Pandera) validam a entrada e a saída de cada etapa  •  "
        "data/ e models/ ficam fora do Git, versionados por DVC  •  "
        "cada etapa roda com  src/main.py --stage <etapa>",
        fontsize=9,
        color="#555555",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(
            OUT_DIR / f"diagrama_arquitetura_fluxo.{ext}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    print("ok")


if __name__ == "__main__":
    main()
