"""Gráficos do consenso de rotulagem entre os rotuladores (modelos do Hugging Face e gold sets).

Desenham as tabelas de :mod:`evaluation.label_consensus` com a paleta do projeto
(:mod:`visualization.theme`). Cada função devolve uma :class:`matplotlib.figure.Figure` pronta
para :func:`visualization.theme.save_figure` (PNG 300 dpi + SVG).
"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from constants.labels import SENTIMENT_CLASSES
from evaluation.label_consensus import CONSENSUS_LEVELS, NO_CONSENSUS_LABEL
from exceptions.data import EmptyDatasetError
from visualization.theme import SENTIMENT_COLOR_PALETTE

_NO_CONSENSUS_COLOR = "#CC79A7"
_LEVEL_COLORS: dict[str, str] = {
    "unanimidade": "#0072B2",
    "maioria": "#56B4E9",
    "pluralidade": "#E69F00",
    "empate": "#D55E00",
}
_LEVEL_ALPHAS: dict[str, float] = {
    "unanimidade": 1.0,
    "maioria": 0.75,
    "pluralidade": 0.5,
    "empate": 0.3,
}


def _build_kappa_matrix(pairwise: pl.DataFrame, source_names: list[str]) -> np.ndarray:
    """Matriz simétrica de Kappa (diagonal 1; ``nan`` quando o Kappa é indefinido)."""
    index = {name: position for position, name in enumerate(source_names)}
    matrix = np.eye(len(source_names))
    for row in pairwise.iter_rows(named=True):
        kappa = np.nan if row["cohen_kappa"] is None else row["cohen_kappa"]
        matrix[index[row["source_a"]], index[row["source_b"]]] = kappa
        matrix[index[row["source_b"]], index[row["source_a"]]] = kappa
    return matrix


def _read_level_counts(by_class: pl.DataFrame, level: str, labels: list[str]) -> np.ndarray:
    """Tweets de um nível de consenso em cada classe, na ordem de ``labels``."""
    counts = dict(zip(by_class["consensus_label"], by_class[f"n_{level}"], strict=True))
    return np.array([counts[label] for label in labels])


def plot_pairwise_kappa_heatmap(pairwise: pl.DataFrame, source_names: list[str]) -> Figure:
    """Mapa de calor do Kappa de Cohen entre cada par de rotuladores.

    Parameters
    ----------
    pairwise : pl.DataFrame
        Saída de :func:`evaluation.label_consensus.calculate_pairwise_agreement`.
    source_names : list[str]
        Rotuladores, na ordem das linhas/colunas.

    Returns
    -------
    matplotlib.figure.Figure
        Matriz simétrica de Kappa (diagonal = 1).

    Raises
    ------
    EmptyDatasetError
        Se ``pairwise`` estiver vazio.

    Examples
    --------
    >>> plot_pairwise_kappa_heatmap(pairwise, ["a", "b"])  # doctest: +SKIP
    """
    if pairwise.is_empty():
        raise EmptyDatasetError("concordância par a par")
    # Matriz triangular inferior sem a diagonal: a simetria dobraria os números e a diagonal
    # (Kappa = 1) não informa nada. Descartam-se a primeira linha e a última coluna (vazias).
    matrix = _build_kappa_matrix(pairwise, source_names)
    n_sources = len(source_names)
    lower = matrix[1:, :-1]
    mask = np.triu(np.ones((n_sources - 1, n_sources - 1), dtype=bool), k=1)
    figure, axis = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        lower,
        mask=mask,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 12, "fontweight": "bold"},
        vmin=0.0,
        vmax=1.0,
        cmap="viridis",
        linewidths=1.5,
        linecolor="white",
        square=True,
        xticklabels=source_names[:-1],
        yticklabels=source_names[1:],
        cbar_kws={"label": "Kappa de Cohen", "shrink": 0.8},
        ax=axis,
    )
    axis.set_title("Concordância par a par entre os rotuladores (Kappa de Cohen)", fontsize=14)
    axis.set_xlabel("")
    axis.set_ylabel("")
    axis.tick_params(axis="both", labelsize=12, length=0)
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    axis.grid(False)
    figure.tight_layout()
    return figure


def _compute_error_bars(
    rows: dict[str, dict[str, Any]], names: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Proporções (%) e erros inferior/superior do IC de Wilson, sem valores negativos."""
    proportions = np.array([100 * rows[name]["proportion"] for name in names])
    # clip: arredondamento pode deixar a proporção fora do intervalo de Wilson (erro negativo)
    lower = np.clip(
        proportions - np.array([100 * rows[name]["ci_lower"] for name in names]), 0, None
    )
    upper = np.clip(
        np.array([100 * rows[name]["ci_upper"] for name in names]) - proportions, 0, None
    )
    return proportions, lower, upper


def _annotate_bars(axis: Axes, proportions: np.ndarray, upper: np.ndarray) -> None:
    """Anota a proporção (%) acima de cada barra."""
    for position, (value, error) in enumerate(zip(proportions, upper, strict=True)):
        axis.annotate(
            f"{value:.1f}%",
            (position, value + error),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )


def plot_consensus_levels(levels: pl.DataFrame, n_raters: int) -> Figure:
    """Barras da proporção de tweets em cada nível de consenso, com IC de 95%.

    Parameters
    ----------
    levels : pl.DataFrame
        Saída de :func:`evaluation.label_consensus.summarize_consensus_levels`
        (colunas ``consensus_level``, ``n_tweets``, ``proportion``, ``ci_lower``, ``ci_upper``).
    n_raters : int
        Número de rotuladores, apenas para o título.

    Returns
    -------
    matplotlib.figure.Figure
        Uma barra por nível de consenso, na ordem de ``CONSENSUS_LEVELS``, com a proporção
        (%) anotada e o intervalo de Wilson como barra de erro.

    Raises
    ------
    EmptyDatasetError
        Se ``levels`` estiver vazio.

    Examples
    --------
    >>> plot_consensus_levels(levels, n_raters=10)  # doctest: +SKIP
    """
    if levels.is_empty():
        raise EmptyDatasetError("níveis de consenso")
    rows = {row["consensus_level"]: row for row in levels.iter_rows(named=True)}
    names = [level for level in CONSENSUS_LEVELS if level in rows]
    proportions, lower, upper = _compute_error_bars(rows, names)
    n_tweets = sum(row["n_tweets"] for row in rows.values())
    figure, axis = plt.subplots(figsize=(7, 3.6))
    axis.bar(
        [name.capitalize() for name in names],
        proportions,
        yerr=np.vstack([lower, upper]),
        capsize=4,
        color=[_LEVEL_COLORS[name] for name in names],
        edgecolor="white",
    )
    _annotate_bars(axis, proportions, upper)
    axis.set_ylim(0, float(np.max(proportions + upper)) * 1.15)
    axis.set_title(
        f"Consenso entre {n_raters} rotuladores (n = {n_tweets:,}; IC 95%)".replace(",", ".")
    )
    axis.set_xlabel("Nível de consenso")
    axis.set_ylabel("Proporção de tweets (%)")
    figure.tight_layout()
    return figure


def plot_consensus_by_class(by_class: pl.DataFrame) -> Figure:
    """Barras empilhadas: nível de consenso dentro de cada classe de consenso.

    Parameters
    ----------
    by_class : pl.DataFrame
        Saída de :func:`evaluation.label_consensus.summarize_consensus_by_class`.

    Returns
    -------
    matplotlib.figure.Figure
        Número de tweets por classe de consenso, empilhado por nível de consenso.

    Raises
    ------
    EmptyDatasetError
        Se ``by_class`` estiver vazio.

    Examples
    --------
    >>> plot_consensus_by_class(by_class)  # doctest: +SKIP
    """
    if by_class.is_empty():
        raise EmptyDatasetError("consenso por classe")
    labels = [*SENTIMENT_CLASSES, NO_CONSENSUS_LABEL]
    colors = {**SENTIMENT_COLOR_PALETTE, NO_CONSENSUS_LABEL: _NO_CONSENSUS_COLOR}
    figure, axis = plt.subplots(figsize=(9, 5))
    bottoms = np.zeros(len(labels))
    for level in CONSENSUS_LEVELS:
        values = _read_level_counts(by_class, level, labels)
        axis.bar(
            labels,
            values,
            bottom=bottoms,
            color=[colors[label] for label in labels],
            alpha=_LEVEL_ALPHAS[level],
            edgecolor="white",
            label=level,
        )
        bottoms += values
    axis.set_title("Nível de consenso por classe de consenso")
    axis.set_xlabel("Classe de consenso")
    axis.set_ylabel("Tweets (n)")
    axis.legend(title="Nível (transparência)")
    figure.tight_layout()
    return figure
