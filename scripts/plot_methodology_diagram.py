"""Gera o diagrama da metodologia da dissertação (PNG 300 dpi + SVG + PDF).

Uso: ``uv run python scripts/plot_methodology_diagram.py``
Saída: ``reports/figures/diagrama_metodologia.{png,svg,pdf}``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"
COLORS = ["#FF2400", "#E69F00", "#D2691E", "#003366", "#006633"]
INK = "#222222"


def draw_box(ax, x, y, w, h, fc, ec, lw=1.2, r=0.012):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw)
    )


def draw_arrow(ax, p0, p1, color=INK, lw=1.8):
    ax.add_patch(
        FancyArrowPatch(
            p0, p1, arrowstyle="-|>", mutation_scale=16, lw=lw, color=color, shrinkA=0, shrinkB=0
        )
    )


def draw_stage(ax, x, w, color, title, items, top=0.97, height=0.52):
    draw_box(ax, x, top - height, w, height, "#FFFFFF", color, lw=1.6)
    draw_box(ax, x, top - 0.085, w, 0.085, color, color)
    ax.text(
        x + 0.010, top - 0.0425, title, color="white", fontsize=10, fontweight="bold", va="center"
    )
    y = top - 0.125
    for head, body in items:
        ax.text(x + 0.011, y, head, fontsize=9.2, fontweight="bold", color=color, va="top")
        y -= 0.034
        for line in body:
            ax.text(x + 0.011, y, "• " + line, fontsize=8.3, color=INK, va="top")
            y -= 0.031
        y -= 0.016


def main() -> None:
    fig, ax = plt.subplots(figsize=(20, 8.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.08, 1)
    ax.axis("off")

    n, gap, x0 = 5, 0.0225, 0.012
    w = (0.976 - (n - 1) * gap) / n
    xs = [x0 + i * (w + gap) for i in range(n)]
    # Etapas numeradas como na Seção "Processos das etapas" da dissertação.
    stages = [
        (
            "Etapa 1 · Ingestão",
            [
                ("Corpus", ["Posts do X em pt-BR, 2020–2021", "71.995 posts, sem rótulos humanos"]),
                (
                    "Camada bronze",
                    ["Dados como recebidos (imutável)", "Contrato de dados (Pandera)"],
                ),
            ],
        ),
        (
            "Etapa 2 · Pré-processamento",
            [
                (
                    "Normalização do texto",
                    [
                        "URLs e menções viram tokens",
                        "Emojis viram tokens de polaridade",
                        "Repetições ortográficas colapsadas",
                    ],
                ),
                ("Camada silver", ["Filtros: retweets, spam, duplicatas", "64.086 posts (89,0%)"]),
                ("LGPD", ["Sem menções e URLs nas APIs externas"]),
            ],
        ),
        (
            "Etapa 3 · Rotulagem",
            [
                (
                    "8 classificadores BERT (HF)",
                    [
                        "Todo o corpus, revisão fixada por SHA",
                        "Primário: XLM-RoBERTa",
                        "Secundário: BERTweet-pt",
                    ],
                ),
                (
                    "2 gold sets de LLM",
                    [
                        "Amostra comum de 2.000 posts",
                        "gold_openai: gpt-6-luna",
                        "gold_unb: UnB-Llama-3.3-70B",
                    ],
                ),
            ],
        ),
        (
            "Etapa 4 · Avaliação e consenso",
            [
                (
                    "Par a par (23 comparações)",
                    ["κ de Cohen simples e ponderado", "Macro F1, MCC e McNemar"],
                ),
                ("Consenso (10 rotuladores)", ["κ de Fleiss, α de Krippendorff"]),
                ("Validação humana", ["n = 500, estratificada por confiança"]),
                ("Incerteza", ["IC 95% bootstrap (1.000)"]),
            ],
        ),
        (
            "Etapa 5 · Hipóteses (SAE)",
            [
                ("HypotheSAEs", ["Embeddings mpnet multilíngue", "SAE: 256 neurônios, 8 ativos"]),
                (
                    "32 alvos (16 pares × 2)",
                    ["Divergência e incerteza", "Gate de sanidade no holdout"],
                ),
                (
                    "Hipóteses",
                    ["LLM local descreve 20 por alvo", "Holdout + FDR (Benjamini–Hochberg)"],
                ),
            ],
        ),
    ]
    for x, color, (title, items) in zip(xs, COLORS, stages, strict=True):
        draw_stage(ax, x, w, color, title, items)
    for i in range(n - 1):
        draw_arrow(ax, (xs[i] + w + 0.002, 0.71), (xs[i + 1] - 0.002, 0.71), lw=1.6)

    # Faixa inferior: perguntas de pesquisa e etapas que as respondem.
    ax.text(
        x0,
        0.385,
        "Perguntas de pesquisa (PQ) e hipóteses (H)",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
    )
    pqs = [
        (
            3,
            "PQ1 · H1 (etapa 4)",
            "Os rótulos concordam entre si\ne com os gold sets?\nκ ≥ 0,6; divergência no neutro",
        ),
        (
            3,
            "PQ2 · H2 (etapas 4–5)",
            "Onde e por que os rotuladores\ndivergem?\nPadrões linguísticos recuperáveis",
        ),
        (
            4,
            "PQ3 · H3 (etapa 5)",
            "Padrões latentes se relacionam\ncom as decisões dos modelos?\nLigados à divergência e à incerteza",
        ),
        (
            4,
            "PQ4 · H4 (etapa 5)",
            "As hipóteses são estáveis entre\ngold sets diferentes?\nIncerteza sim; divergência depende do gold",
        ),
    ]
    pw = (0.976 - 3 * gap) / 4
    for i, (stage_idx, tag, text) in enumerate(pqs):
        x = x0 + i * (pw + gap)
        c = COLORS[stage_idx]
        draw_box(ax, x, 0.10, pw, 0.22, "#F7F7F7", c, lw=1.4)
        ax.text(x + 0.010, 0.305, tag, fontsize=10, fontweight="bold", color=c, va="top")
        ax.text(x + 0.010, 0.255, text, fontsize=8.8, color=INK, va="top", linespacing=1.5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(
            OUT_DIR / f"diagrama_metodologia.{ext}", dpi=300, bbox_inches="tight", facecolor="white"
        )
    print("ok")


if __name__ == "__main__":
    main()
