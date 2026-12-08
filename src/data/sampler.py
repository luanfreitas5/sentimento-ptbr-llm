"""Amostragem para validação humana do pipeline de rotulagem.

Implementa a Seção 4.3 do documento mestre: amostragem de subconjuntos do
corpus (aleatória ou estratificada por classe) para estimar a taxa de erro
da rotulagem automática antes do uso em treinamento.
"""

import logging
from operator import itemgetter

import polars as pl

from constants.defaults import DEFAULT_RANDOM_SEED
from utils.validation import validate_not_empty_collection

logger = logging.getLogger(__name__)


def sample_random_subset(
    dataframe: pl.DataFrame,
    *,
    sample_size: int,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> pl.DataFrame:
    """Amostra aleatoriamente um subconjunto do DataFrame, com semente fixa.

    Parameters
    ----------
    dataframe : pl.DataFrame
        DataFrame de origem, não vazio.
    sample_size : int
        Número de exemplos desejados na amostra. Se maior que o número de
        linhas disponíveis, a amostra é limitada ao tamanho do DataFrame.
    random_seed : int, optional
        Semente do gerador aleatório, garantindo reprodutibilidade, by
        default :data:`constants.defaults.DEFAULT_RANDOM_SEED`.

    Returns
    -------
    pl.DataFrame
        Subconjunto amostrado, sem reposição.

    Raises
    ------
    EmptyDatasetError
        Se ``dataframe`` estiver vazio.
    ValueError
        Se ``sample_size`` não for positivo.

    Examples
    --------
    >>> df = pl.DataFrame({"id": [str(i) for i in range(10)]})
    >>> sample_random_subset(df, sample_size=3).height
    3
    """
    validate_not_empty_collection(dataframe, collection_name="dataframe")
    if sample_size <= 0:
        raise ValueError(f"sample_size deve ser positivo, recebido: {sample_size}")

    sampled_size = min(sample_size, dataframe.height)
    sampled_df = dataframe.sample(n=sampled_size, seed=random_seed, shuffle=True)
    logger.info(
        "Amostra aleatória de %d/%d exemplo(s) selecionada.", sampled_size, dataframe.height
    )
    return sampled_df


def sample_stratified_subset(
    dataframe: pl.DataFrame,
    *,
    stratify_column: str,
    sample_size: int,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> pl.DataFrame:
    """Amostra um subconjunto do DataFrame, mantendo a proporção entre classes.

    Cada valor distinto de ``stratify_column`` contribui com uma fração da
    amostra proporcional ao seu tamanho no DataFrame original, garantindo
    pelo menos um exemplo por classe presente.

    Parameters
    ----------
    dataframe : pl.DataFrame
        DataFrame de origem, não vazio.
    stratify_column : str
        Nome da coluna usada para estratificação (ex.: rótulo de sentimento).
    sample_size : int
        Número aproximado de exemplos desejados na amostra total. O
        tamanho final pode diferir levemente devido ao arredondamento por
        estrato.
    random_seed : int, optional
        Semente do gerador aleatório, garantindo reprodutibilidade, by
        default :data:`constants.defaults.DEFAULT_RANDOM_SEED`.

    Returns
    -------
    pl.DataFrame
        Subconjunto amostrado, com todas as classes de ``stratify_column``
        representadas.

    Raises
    ------
    EmptyDatasetError
        Se ``dataframe`` estiver vazio.
    ValueError
        Se ``sample_size`` não for positivo.

    Examples
    --------
    >>> df = pl.DataFrame(
    ...     {
    ...         "id": [str(i) for i in range(20)],
    ...         "sentiment_label": ["positivo"] * 10 + ["negativo"] * 10,
    ...     }
    ... )
    >>> resultado = sample_stratified_subset(df, stratify_column="sentiment_label", sample_size=10)
    >>> sorted(resultado["sentiment_label"].unique().to_list())
    ['negativo', 'positivo']
    """
    validate_not_empty_collection(dataframe, collection_name="dataframe")
    if sample_size <= 0:
        raise ValueError(f"sample_size deve ser positivo, recebido: {sample_size}")

    sampled_size = min(sample_size, dataframe.height)
    fraction = sampled_size / dataframe.height

    sampled_groups: list[pl.DataFrame] = []
    for grupo in dataframe.partition_by(stratify_column, maintain_order=True):
        grupo_amostra_size = min(max(1, round(grupo.height * fraction)), grupo.height)
        sampled_groups.append(grupo.sample(n=grupo_amostra_size, seed=random_seed, shuffle=True))

    stratified_subset = pl.concat(sampled_groups)
    logger.info(
        "Amostra estratificada de %d exemplo(s) selecionada (alvo: %d).",
        stratified_subset.height,
        sample_size,
    )
    return stratified_subset


def _allocate_equally(capacities: dict[str, int], total: int) -> dict[str, int]:
    """Reparte ``total`` igualmente entre estratos, limitado pela capacidade de cada um.

    Estratos pequenos entram inteiros e a sobra é redistribuída entre os maiores (determinístico:
    percorre os estratos em ordem crescente de capacidade e, no empate, de nome).

    Parameters
    ----------
    capacities : dict[str, int]
        Quantidade de tweets disponíveis em cada estrato.
    total : int
        Total a alocar; limitado à soma das capacidades.

    Returns
    -------
    dict[str, int]
        Quantidade a sortear em cada estrato.

    Examples
    --------
    >>> _allocate_equally({"a": 1, "b": 10, "c": 10}, 7)
    {'a': 1, 'b': 3, 'c': 3}
    """
    allocation: dict[str, int] = {}
    remaining = min(total, sum(capacities.values()))
    ordered = sorted(capacities.items(), key=itemgetter(1, 0))
    for position, (stratum, capacity) in enumerate(ordered):
        quota = remaining // (len(ordered) - position)
        allocation[stratum] = min(capacity, quota)
        remaining -= allocation[stratum]
    return allocation


def sample_hybrid_subset(
    dataframe: pl.DataFrame,
    *,
    stratum_column: str,
    sample_size: int,
    random_fraction: float = 0.5,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> pl.DataFrame:
    """Amostra híbrida: uma parte aleatória simples e outra estratificada com alocação igual.

    1. ``round(sample_size * random_fraction)`` tweets saem por sorteio aleatório simples
       (parte ``"random"``), que permite estimativas não enviesadas sem ponderar.
    2. O restante sai do que sobrou, com o mesmo número de tweets em cada estrato (parte
       ``"stratified"``), o que garante exemplos de classes e faixas de confiança raras.

    Cada linha recebe ``sample_weight``, o inverso da probabilidade de inclusão condicional ao
    sorteio da parte aleatória: ``1`` para a parte aleatória (já observada) e
    ``(N_h - r_h) / n_h`` para um tweet do estrato ``h`` (``N_h`` do corpus, ``r_h`` já
    tomados pela parte aleatória, ``n_h`` sorteados). Os pesos somam o tamanho do corpus, e
    ``sum(w * y) / sum(w)`` é um estimador não enviesado da média de ``y`` no corpus.

    Parameters
    ----------
    dataframe : pl.DataFrame
        Corpus de origem, não vazio e com ``stratum_column``.
    stratum_column : str
        Coluna com o estrato de cada tweet.
    sample_size : int
        Tamanho total da amostra; limitado ao tamanho do corpus.
    random_fraction : float, optional
        Fração da amostra sorteada de forma aleatória simples, em ``[0, 1]``; ``1`` equivale
        a uma amostra aleatória simples, by default 0.5.
    random_seed : int, optional
        Semente do sorteio, by default :data:`constants.defaults.DEFAULT_RANDOM_SEED`.

    Returns
    -------
    pl.DataFrame
        Linhas amostradas, com as colunas extras ``sampling_part`` e ``sample_weight``.

    Raises
    ------
    EmptyDatasetError
        Se ``dataframe`` estiver vazio.
    ValueError
        Se ``sample_size`` não for positivo ou ``random_fraction`` estiver fora de ``[0, 1]``.

    Examples
    --------
    >>> df = pl.DataFrame({"id": list("abcdefgh"), "s": ["x"] * 6 + ["y"] * 2})
    >>> out = sample_hybrid_subset(df, stratum_column="s", sample_size=4, random_fraction=0.5)
    >>> out.height, out["sample_weight"].sum()
    (4, 8.0)
    """
    validate_not_empty_collection(dataframe, collection_name="dataframe")
    if sample_size <= 0:
        raise ValueError(f"sample_size deve ser positivo, recebido: {sample_size}")
    if not 0.0 <= random_fraction <= 1.0:
        raise ValueError(f"random_fraction deve estar em [0, 1], recebido: {random_fraction}")

    total_size = min(sample_size, dataframe.height)
    random_size = round(total_size * random_fraction)
    shuffled = dataframe.sample(fraction=1.0, seed=random_seed, shuffle=True)
    random_part = shuffled.head(random_size).with_columns(
        pl.lit("random").alias("sampling_part"), pl.lit(1.0).alias("sample_weight")
    )
    remainder = shuffled.slice(random_size)

    stratified_parts: list[pl.DataFrame] = []
    stratified_size = total_size - random_size
    if stratified_size > 0:
        remainder_groups = {
            str(group[stratum_column][0]): group for group in remainder.partition_by(stratum_column)
        }
        allocation = _allocate_equally(
            {stratum: group.height for stratum, group in remainder_groups.items()},
            stratified_size,
        )
        for stratum, group in remainder_groups.items():
            n_take = allocation[stratum]
            if n_take == 0:
                continue
            weight = group.height / n_take  # tamanho do estrato restante / sorteados
            stratified_parts.append(
                group.head(n_take).with_columns(
                    pl.lit("stratified").alias("sampling_part"),
                    pl.lit(float(weight)).alias("sample_weight"),
                )
            )

    sampled = pl.concat([random_part, *stratified_parts])
    logger.info(
        "Amostra híbrida de %d/%d tweet(s): %d aleatório(s) + %d estratificado(s) (%d estrato(s)).",
        sampled.height,
        dataframe.height,
        random_part.height,
        sampled.height - random_part.height,
        len(stratified_parts),
    )
    return sampled
