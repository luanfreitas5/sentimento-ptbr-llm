"""Paleta de cores e utilitários de estilo compartilhados por ``src/visualization/``.

Centraliza a identidade visual do projeto (CLAUDE.md, "Visualization"):
uma paleta única por classe de sentimento, reaproveitada em todos os
gráficos, e uma função de salvamento consistente (PNG 300dpi + SVG) em
``reports/figures/``.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from config.paths import load_project_paths
from constants.labels import NEGATIVE_LABEL, NEUTRAL_LABEL, POSITIVE_LABEL

logger = logging.getLogger(__name__)

# Paleta compatível com daltonismo (Okabe-Ito), reaproveitada em todo o projeto.
SENTIMENT_COLOR_PALETTE: dict[str, str] = {
    NEGATIVE_LABEL: "#D55E00",
    NEUTRAL_LABEL: "#999999",
    POSITIVE_LABEL: "#0072B2",
}

# Cor de cada fonte de rotulagem (modelo do Hugging Face vs. gold set via API; a chave
# `openai` representa o gold set), também Okabe-Ito.
MODEL_COLOR_PALETTE: dict[str, str] = {
    "huggingface": "#E69F00",
    "openai": "#009E73",
}

# Cor de cada categoria de modelo avaliado (chaves de `evaluation.predictions.CATEGORY_LABELS`).
CATEGORY_COLOR_PALETTE: dict[str, str] = {
    "classical": "#E69F00",
    "deep_learning": "#56B4E9",
    "transformer": "#009E73",
    "llm": "#CC79A7",
}

FIGURE_DPI = 300


def format_decimal(value: float, digits: int = 2) -> str:
    """Formata um número com vírgula decimal (padrão pt-BR), para rótulos e anotações.

    Parameters
    ----------
    value : float
        Valor a formatar.
    digits : int, optional
        Casas decimais, by default 2.

    Returns
    -------
    str
        Número com vírgula decimal (ex.: ``"0,79"``).

    Examples
    --------
    >>> format_decimal(0.789)
    '0,79'
    """
    return f"{value:.{digits}f}".replace(".", ",")


def build_decimal_comma_formatter(digits: int = 2) -> FuncFormatter:
    """Formatador de eixo que mostra os valores com vírgula decimal (padrão pt-BR).

    Parameters
    ----------
    digits : int, optional
        Casas decimais, by default 2.

    Returns
    -------
    matplotlib.ticker.FuncFormatter
        Para ``axis.xaxis.set_major_formatter`` ou ``axis.yaxis.set_major_formatter``.

    Examples
    --------
    >>> build_decimal_comma_formatter(1)(0.5, 0)
    '0,5'
    """
    return FuncFormatter(lambda value, _position: format_decimal(value, digits))


def apply_project_theme() -> None:
    """Aplica o tema visual padrão do projeto (``seaborn``) aos gráficos subsequentes.

    Returns
    -------
    None

    Examples
    --------
    >>> apply_project_theme()
    """
    sns.set_theme(
        style="whitegrid", context="notebook", palette=list(SENTIMENT_COLOR_PALETTE.values())
    )
    # grade discreta: não compete com os dados (grade padrão do seaborn é espessa e escura)
    plt.rcParams.update({"grid.color": "#DDDDDD", "grid.linewidth": 0.6})


def save_figure(
    figure: Figure, filename: str, *, directory: Path | None = None
) -> tuple[Path, Path]:
    """Salva uma figura em PNG (300dpi) e SVG, em um diretório consistente.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figura a ser salva.
    filename : str
        Nome-base do arquivo, sem extensão.
    directory : Path | None, optional
        Diretório de destino; usa ``reports/figures`` (``configs/paths.yaml``
        -> ``config.paths.ProjectPaths.reports_figures_dir``) quando
        ``None``, by default None.

    Returns
    -------
    tuple[Path, Path]
        Caminhos dos arquivos ``.png`` e ``.svg`` salvos, respectivamente.

    Examples
    --------
    >>> save_figure(figura, "distribuicao_sentimento")  # doctest: +SKIP
    """
    output_directory = directory or load_project_paths().reports_figures_dir
    output_directory.mkdir(parents=True, exist_ok=True)

    png_path = output_directory / f"{filename}.png"
    svg_path = output_directory / f"{filename}.svg"
    figure.savefig(png_path, dpi=FIGURE_DPI, bbox_inches="tight")
    figure.savefig(svg_path, bbox_inches="tight")
    plt.close(figure)

    logger.info("Figura salva em '%s' e '%s'.", png_path, svg_path)
    return png_path, svg_path
