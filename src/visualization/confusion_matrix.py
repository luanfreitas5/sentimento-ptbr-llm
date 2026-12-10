"""Visualização da matriz de confusão.

Complementa ``src/metrics/classification.py``: representa graficamente a
matriz calculada por
:func:`metrics.classification.calculate_confusion_matrix`, em contagens
absolutas ou normalizada por linha (equivalente ao recall por classe).
"""

import logging
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from constants.labels import SENTIMENT_CLASSES
from exceptions.data import EmptyDatasetError
from visualization.theme import build_decimal_comma_formatter, format_decimal

logger = logging.getLogger(__name__)


def _prepare_matrix(
    confusion_matrix: np.ndarray, normalize: bool
) -> tuple[np.ndarray, np.ndarray | bool, str, float | None]:
    """Devolve matriz, anotações, formato e ``vmax`` do mapa de calor."""
    if not normalize:
        return confusion_matrix, True, "d", None
    row_sums = confusion_matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        confusion_matrix.astype(float),
        row_sums,
        out=np.zeros(confusion_matrix.shape, dtype=float),
        where=row_sums != 0,
    )
    annotations = np.array([[format_decimal(value) for value in row] for row in normalized])
    return normalized, annotations, "", 1.0


def _format_colorbar(axis: Axes) -> None:
    """Formata a barra de cores com vírgula decimal."""
    colorbar = axis.collections[0].colorbar
    if colorbar is not None:
        colorbar.ax.yaxis.set_major_formatter(build_decimal_comma_formatter(1))


def plot_confusion_matrix_heatmap(
    confusion_matrix: np.ndarray,
    *,
    labels: Sequence[str] = SENTIMENT_CLASSES,
    normalize: bool = False,
    title: str = "Matriz de Confusão",
    x_label: str = "Classe predita",
    y_label: str = "Classe verdadeira",
) -> Figure:
    """Plota a matriz de confusão como um mapa de calor anotado.

    Parameters
    ----------
    confusion_matrix : np.ndarray
        Matriz ``(n_classes, n_classes)``, ver
        :func:`metrics.classification.calculate_confusion_matrix`.
    labels : Sequence[str], optional
        Rótulos das classes, na ordem das linhas/colunas, by default
        :data:`constants.labels.SENTIMENT_CLASSES`.
    normalize : bool, optional
        Se ``True``, normaliza cada linha pelo total (equivalente ao
        recall por classe), by default False.
    title : str, optional
        Título do gráfico, by default "Matriz de Confusão".
    x_label : str, optional
        Rótulo do eixo das colunas, by default "Classe predita".
    y_label : str, optional
        Rótulo do eixo das linhas, by default "Classe verdadeira" (use nomes dos
        modelos ao comparar dois rotuladores em vez de predição vs. verdade).

    Returns
    -------
    matplotlib.figure.Figure
        Figura pronta para ser salva com
        :func:`visualization.theme.save_figure`.

    Raises
    ------
    EmptyDatasetError
        Se ``confusion_matrix`` estiver vazia.

    Examples
    --------
    >>> import numpy as np
    >>> matriz = np.array([[5, 1], [2, 8]])
    >>> figura = plot_confusion_matrix_heatmap(matriz, labels=["negativo", "positivo"])
    >>> figura.axes[0].get_title()
    'Matriz de Confusão'
    """
    if confusion_matrix.size == 0:
        raise EmptyDatasetError("confusion_matrix")

    matrix_to_plot, annotations, value_format, vmax = _prepare_matrix(confusion_matrix, normalize)

    figure, axis = plt.subplots(figsize=(7, 5.8))
    sns.heatmap(
        matrix_to_plot,
        annot=annotations,
        fmt=value_format,
        annot_kws={"fontsize": 14, "fontweight": "bold"},
        cmap="Blues",
        square=True,
        linewidths=1.5,
        linecolor="white",
        xticklabels=list(labels),
        yticklabels=list(labels),
        cbar_kws={"label": "Proporção da linha" if normalize else "Tweets", "shrink": 0.8},
        ax=axis,
        vmin=0.0,
        vmax=vmax,
    )
    if normalize:
        _format_colorbar(axis)
    axis.tick_params(axis="both", labelsize=12, length=0)
    plt.setp(axis.get_yticklabels(), rotation=0)
    axis.grid(False)
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    figure.tight_layout()
    return figure
