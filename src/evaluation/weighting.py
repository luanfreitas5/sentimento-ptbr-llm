"""Pesos amostrais das métricas de concordância sobre a amostra híbrida dos gold sets.

A amostra dos gold sets mistura uma parte aleatória simples e outra estratificada por rótulo ×
confiança (ver :func:`pipelines.labeling.select_gold_sample`). Estimar a concordância no corpus
exige ponderar cada tweet pelo inverso da probabilidade de inclusão, gravada em
``<gold>.sample.csv`` (coluna ``sample_weight``). Este módulo reúne o que as etapas
``comparative_evaluation`` e ``label_consensus`` compartilham: anexar os pesos a um quadro,
lê-los de volta e calcular estatísticas ponderadas.

Sem a coluna ``sample_weight`` (amostra aleatória simples) todas as funções se comportam como as
versões sem peso. Os IC por bootstrap reamostram os tweets com reposição e recalculam a estatística
ponderada: uma aproximação que não modela o desenho estratificado (não é um estimador de variância
exato). ``n_efetivo`` (Kish) resume a perda de precisão causada pela ponderação.
"""

import logging
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import stats
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import cohen_kappa_score

from constants.labels import SENTIMENT_CLASSES
from exceptions.data import DataValidationError

logger = logging.getLogger(__name__)

WEIGHT_COLUMN = "sample_weight"
SAMPLE_MANIFEST_SUFFIX = ".sample.csv"


def build_sample_manifest_path(labeled_source_path: Path) -> Path:
    """Caminho do manifesto da amostra (``<base>.sample.csv``) ao lado da base rotulada.

    Parameters
    ----------
    labeled_source_path : Path
        Arquivo da base rotulada (ex.: ``paths.gold_openai_file``).

    Returns
    -------
    Path
        Caminho do manifesto, com ``id``, ``sampling_part``, ``stratum`` e ``sample_weight``.

    Examples
    --------
    >>> build_sample_manifest_path(Path("gold_x.parquet")).name
    'gold_x.sample.csv'
    """
    return labeled_source_path.with_suffix(SAMPLE_MANIFEST_SUFFIX)


def read_sample_weights(labeled_source_path: Path) -> pl.DataFrame | None:
    """Lê os pesos amostrais gravados ao lado de uma base gold.

    Parameters
    ----------
    labeled_source_path : Path
        Arquivo da base gold (``gold_openai``/``gold_unb``).

    Returns
    -------
    pl.DataFrame | None
        Colunas ``id`` e ``sample_weight``; ``None`` se não houver manifesto (amostra aleatória
        simples, sem ponderação).

    Examples
    --------
    >>> read_sample_weights(Path("inexistente.parquet")) is None
    True
    """
    manifest_path = build_sample_manifest_path(labeled_source_path)
    if not manifest_path.is_file():
        return None
    return pl.read_csv(manifest_path, schema_overrides={"id": pl.String}).select(
        "id", WEIGHT_COLUMN
    )


def attach_sample_weights(frame: pl.DataFrame, weights: pl.DataFrame | None) -> pl.DataFrame:
    """Acrescenta ``sample_weight`` ao quadro, pelo ``id``.

    Parameters
    ----------
    frame : pl.DataFrame
        Quadro com a coluna ``id``.
    weights : pl.DataFrame | None
        Saída de :func:`read_sample_weights`; ``None`` devolve ``frame`` sem alteração.

    Returns
    -------
    pl.DataFrame
        ``frame`` com a coluna ``sample_weight``.

    Raises
    ------
    DataValidationError
        Se algum tweet do quadro não tiver peso (manifesto de outra amostra, desatualizado).

    Examples
    --------
    >>> frame = pl.DataFrame({"id": ["1", "2"]})
    >>> weights = pl.DataFrame({"id": ["1", "2"], "sample_weight": [1.0, 3.0]})
    >>> attach_sample_weights(frame, weights)["sample_weight"].to_list()
    [1.0, 3.0]
    """
    if weights is None:
        return frame
    weighted = frame.join(weights, on="id", how="left")
    n_missing = weighted[WEIGHT_COLUMN].null_count()
    if n_missing:
        raise DataValidationError(
            schema_name="sample_weights",
            detail=(
                f"{n_missing} tweet(s) sem peso amostral: o manifesto `.sample.csv` não "
                "corresponde à amostra do gold set; rode a rotulagem de novo"
            ),
        )
    return weighted


def get_weights(frame: pl.DataFrame) -> np.ndarray | None:
    """Pesos amostrais do quadro, ou ``None`` quando ele não é ponderado.

    Examples
    --------
    >>> get_weights(pl.DataFrame({"id": ["1"]})) is None
    True
    """
    if WEIGHT_COLUMN not in frame.columns:
        return None
    return frame[WEIGHT_COLUMN].to_numpy().astype(float)


def calculate_effective_sample_size(weights: np.ndarray) -> float:
    """Tamanho efetivo de amostra de Kish: ``(Σw)² / Σw²``.

    Examples
    --------
    >>> calculate_effective_sample_size(np.array([1.0, 1.0, 1.0, 1.0]))
    4.0
    """
    return float(weights.sum() ** 2 / np.sum(weights**2))


def calculate_weighted_rate(values: np.ndarray, weights: np.ndarray | None) -> float:
    """Média (ponderada, se houver pesos) de um vetor de 0/1.

    Examples
    --------
    >>> calculate_weighted_rate(np.array([1, 0]), np.array([3.0, 1.0]))
    0.75
    """
    if weights is None:
        return float(np.mean(values))
    return float(np.sum(values * weights) / np.sum(weights))


def calculate_weighted_cohen_kappa(
    labels_a: np.ndarray,
    labels_b: np.ndarray,
    weights: np.ndarray | None,
    *,
    quadratic: bool = False,
) -> float | None:
    """Kappa de Cohen (opcionalmente quadrático) ponderado pelos pesos amostrais.

    Parameters
    ----------
    labels_a, labels_b : np.ndarray
        Rótulos pareados dos dois rotuladores.
    weights : np.ndarray | None
        Pesos por tweet; ``None`` não pondera.
    quadratic : bool, optional
        Usa pesos quadráticos entre as classes (ordinais), by default False.

    Returns
    -------
    float | None
        Kappa; ``None`` quando indefinido (ex.: sem variação nas classes).

    Examples
    --------
    >>> a = np.array(["positivo", "negativo", "neutro", "positivo"])
    >>> b = np.array(["positivo", "negativo", "positivo", "positivo"])
    >>> round(calculate_weighted_cohen_kappa(a, b, None), 4)
    0.5
    """
    with warnings.catch_warnings():
        # reamostras com uma única classe em comum são esperadas no bootstrap
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        kappa = float(
            cohen_kappa_score(
                labels_a,
                labels_b,
                labels=list(SENTIMENT_CLASSES),
                weights="quadratic" if quadratic else None,
                sample_weight=weights,
            )
        )
    return None if np.isnan(kappa) else kappa


def calculate_weighted_fleiss_kappa(votes: np.ndarray, weights: np.ndarray | None) -> float | None:
    """Kappa de Fleiss ponderado, sobre a tabela tweets × classes (votos por classe).

    Com ``weights=None`` ou pesos iguais, coincide com
    :func:`statsmodels.stats.inter_rater.fleiss_kappa`.

    Parameters
    ----------
    votes : np.ndarray
        Matriz ``(n_tweets, n_classes)`` com os votos; a soma de cada linha é o nº de rotuladores.
    weights : np.ndarray | None
        Peso de cada tweet.

    Returns
    -------
    float | None
        Kappa de Fleiss; ``None`` quando indefinido.

    Examples
    --------
    >>> votes = np.array([[2, 0, 0], [0, 2, 0], [1, 1, 0]])
    >>> round(calculate_weighted_fleiss_kappa(votes, None), 4)
    0.4545
    """
    votes = votes.astype(float)
    n_raters = votes.sum(axis=1)[0]
    row_weights = np.ones(len(votes)) if weights is None else weights
    class_share = (votes * row_weights[:, None]).sum(axis=0) / (row_weights.sum() * n_raters)
    tweet_agreement = ((votes**2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    observed = float(np.sum(row_weights * tweet_agreement) / row_weights.sum())
    expected = float(np.sum(class_share**2))
    if expected >= 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def calculate_weighted_wilson_interval(
    rate: float, weights: np.ndarray | None, n_tweets: int, confidence_level: float
) -> tuple[float, float]:
    """Intervalo de Wilson de uma taxa, usando o tamanho efetivo de amostra se houver pesos.

    Parameters
    ----------
    rate : float
        Taxa (ponderada) estimada.
    weights : np.ndarray | None
        Pesos dos tweets da taxa; ``None`` usa ``n_tweets``.
    n_tweets : int
        Número de tweets (sem peso) usados na taxa.
    confidence_level : float
        Nível de confiança.

    Returns
    -------
    tuple[float, float]
        Limites inferior e superior.

    Examples
    --------
    >>> calculate_weighted_wilson_interval(0.5, None, 100, 0.95)[0] < 0.5
    True
    """
    n_effective = n_tweets if weights is None else calculate_effective_sample_size(weights)
    z_value = float(stats.norm.ppf(1 - (1 - confidence_level) / 2))
    denominator = 1 + z_value**2 / n_effective
    center = (rate + z_value**2 / (2 * n_effective)) / denominator
    margin = (
        z_value
        * np.sqrt(rate * (1 - rate) / n_effective + z_value**2 / (4 * n_effective**2))
        / denominator
    )
    return float(center - margin), float(center + margin)


def describe_weighting(
    weights: Sequence[float] | np.ndarray | None, n_tweets: int
) -> dict[str, Any]:
    """Resumo da ponderação para os relatórios (``weighted`` e ``n_efetivo``).

    Examples
    --------
    >>> describe_weighting(None, 10)
    {'weighted': False, 'effective_sample_size': 10.0}
    """
    if weights is None:
        return {"weighted": False, "effective_sample_size": float(n_tweets)}
    return {
        "weighted": True,
        "effective_sample_size": calculate_effective_sample_size(np.asarray(weights, dtype=float)),
    }
