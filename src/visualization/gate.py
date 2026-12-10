"""Gráfico-resumo do gate de sanidade do HypotheSAEs, por rotulador e *gold set*.

Desenha a tabela produzida por :func:`diagnostics.gate_figure.read_gate_summaries` com a paleta
do projeto (:mod:`visualization.theme`). A função devolve uma
:class:`matplotlib.figure.Figure` pronta para :func:`visualization.theme.save_figure`.
"""

from typing import Any

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from exceptions.data import DataValidationError, EmptyDatasetError

_GOLD_COLORS = ("#0072B2", "#D55E00")
_PANELS: tuple[tuple[str, str, float, str], ...] = (
    ("disagreement", "Divergência (ROC-AUC no holdout)", 0.5, "ROC-AUC"),
    ("uncertainty", "Incerteza (Spearman no holdout)", 0.0, "Correlação de Spearman"),
)
_REQUIRED_COLUMNS = {"model", "gold", "target", "holdout_score", "ci_lower", "ci_upper"}


def plot_sanity_gate_summary(gate: pl.DataFrame, models: list[str], golds: list[str]) -> Figure:
    """Pontos e IC de 95% da métrica do gate no *holdout*, um painel por alvo.

    Parameters
    ----------
    gate : pl.DataFrame
        Uma linha por (modelo, gold, alvo), com ``model``, ``gold``, ``target``
        (``disagreement`` ou ``uncertainty``), ``holdout_score``, ``ci_lower`` e ``ci_upper``.
    models : list[str]
        Rotuladores do Hugging Face, de cima para baixo.
    golds : list[str]
        *Gold sets* comparados (um ponto de cor distinta por gold, no máximo dois).

    Returns
    -------
    matplotlib.figure.Figure
        Dois painéis (divergência e incerteza) com a linha tracejada do nível do acaso
        (0,5 para a AUC; 0 para o Spearman).

    Raises
    ------
    EmptyDatasetError
        Se ``gate`` estiver vazio.
    DataValidationError
        Se faltarem colunas ou houver mais de dois *gold sets*.

    Examples
    --------
    >>> plot_sanity_gate_summary(gate, ["XLM-R"], ["GPT-6", "UnB-Llama"])  # doctest: +SKIP
    """
    if gate.is_empty():
        raise EmptyDatasetError("resultados do gate de sanidade")
    missing = _REQUIRED_COLUMNS - set(gate.columns)
    if missing:
        raise DataValidationError("resumo do gate", f"colunas ausentes: {sorted(missing)}")
    if len(golds) > len(_GOLD_COLORS):
        raise DataValidationError(
            "resumo do gate", f"no máximo {len(_GOLD_COLORS)} gold sets são suportados"
        )
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for axis, (target, title, chance, xlabel) in zip(axes, _PANELS, strict=True):
        _draw_panel(axis, gate.filter(pl.col("target") == target), models, golds)
        axis.axvline(chance, color="gray", linestyle="--", linewidth=1.5)
        axis.set_title(title)
        axis.set_xlabel(xlabel)
    axes[0].set_ylabel("Rotulador HF")
    axes[0].set_yticks(range(len(models)), labels=models)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        [f"gold: {label}" for label in labels],
        loc="lower center",
        ncol=len(golds),
        frameon=True,
    )
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    return figure


def _draw_panel(axis: Axes, panel: pl.DataFrame, models: list[str], golds: list[str]) -> None:
    """Desenha os pontos com IC de cada gold em um painel (deslocados verticalmente)."""
    offsets = [(index - (len(golds) - 1) / 2) * 0.28 for index in range(len(golds))]
    for gold, color, offset in zip(golds, _GOLD_COLORS, offsets, strict=False):
        present = _collect_present_rows(panel, gold, models)
        if present:
            _draw_gold_series(axis, present, gold, color, offset)


def _collect_present_rows(
    panel: pl.DataFrame, gold: str, models: list[str]
) -> list[tuple[int, dict[str, Any]]]:
    """Devolve (posição, linha) dos modelos presentes no painel para o gold."""
    rows = {row["model"]: row for row in panel.filter(pl.col("gold") == gold).iter_rows(named=True)}
    return [(position, rows[model]) for position, model in enumerate(models) if model in rows]


def _draw_gold_series(
    axis: Axes, present: list[tuple[int, dict[str, Any]]], gold: str, color: str, offset: float
) -> None:
    """Desenha os pontos com barras de erro de um gold."""
    axis.errorbar(
        [row["holdout_score"] for _, row in present],
        [position + offset for position, _ in present],
        xerr=[
            [row["holdout_score"] - row["ci_lower"] for _, row in present],
            [row["ci_upper"] - row["holdout_score"] for _, row in present],
        ],
        fmt="o",
        color=color,
        capsize=4,
        label=gold,
    )
