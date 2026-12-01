"""Catálogo e ranqueamento dos arquivos Parquet de ``data/bronze`` (um por usuário coletado).

O lote bruto tem dezenas de milhares de arquivos pequenos. Em vez de processar todos
indiscriminadamente, este módulo perfila cada arquivo (volume, rendimento útil, qualidade do
texto, duplicatas entre arquivos), calcula um escore de ranqueamento e marca os arquivos
selecionados segundo critérios explícitos e reprodutíveis.

Privacidade (LGPD): o nome do arquivo é o *screen name* do usuário. O catálogo expõe apenas um
``file_key`` pseudonimizado (hash do nome) para logs e relatórios; o caminho completo fica na
coluna ``path``, usada só para carregar os dados, e o catálogo é gravado em ``data/silver``
(ignorado pelo Git), nunca em ``data/bronze`` (cujo ``*.parquet`` é lido pelo pré-processamento).
"""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import polars as pl
from polars.exceptions import PolarsError

from constants.columns import (
    IS_RETWEET_COLUMN,
    LANGUAGE_COLUMN,
    TWEET_ID_COLUMN,
)
from io_utils.parquet import read_parquet, write_parquet
from parallel.core import execute_parallel_tasks
from utils.hashing import calculate_text_hash

logger = logging.getLogger(__name__)

BRONZE_CATALOG_FILE_NAME = "bronze_catalog.parquet"

_RAW_TEXT_COLUMN = "text"
_CREATED_AT_COLUMN = "created_at"
_USER_ID_COLUMN = "user_id"
_REQUIRED_COLUMNS: tuple[str, ...] = (
    _USER_ID_COLUMN,
    TWEET_ID_COLUMN,
    _RAW_TEXT_COLUMN,
    _CREATED_AT_COLUMN,
    LANGUAGE_COLUMN,
    IS_RETWEET_COLUMN,
)
_PATH_COLUMN = "path"
_FILE_KEY_LENGTH = 12

CATALOG_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "file_key": pl.String,
    _PATH_COLUMN: pl.String,
    "size_bytes": pl.Int64,
    "read_ok": pl.Boolean,
    "schema_ok": pl.Boolean,
    "n_rows": pl.Int64,
    "n_usable_rows": pl.Int64,
    "usable_ratio": pl.Float64,
    "language_ratio": pl.Float64,
    "retweet_ratio": pl.Float64,
    "unique_text_ratio": pl.Float64,
    "mean_text_chars": pl.Float64,
    "n_users": pl.Int64,
    "created_at_min": pl.Datetime("us"),
    "created_at_max": pl.Datetime("us"),
}


@dataclass(frozen=True)
class BronzeSelectionCriteria:
    """Critérios de perfilamento, elegibilidade, ranqueamento e seleção dos arquivos bronze.

    Parameters
    ----------
    required_language : str, optional
        Idioma exigido de um tweet "útil" (metadado ``language``), by default ``"pt"``.
    minimum_characters : int, optional
        Mínimo de caracteres de um texto útil, by default 5 (igual ao pré-processamento).
    minimum_words : int, optional
        Mínimo de palavras de um texto útil, by default 2.
    minimum_usable_rows : int, optional
        Mínimo de tweets úteis (não retweet, no idioma, texto mínimo) para o arquivo ser
        elegível, by default 20.
    minimum_usable_ratio : float, optional
        Mínimo de ``n_usable_rows / n_rows`` para ser elegível, by default 0.3.
    maximum_cross_file_duplicate_ratio : float, optional
        Máximo da fração de linhas de um arquivo cujo ``tweet_id`` já pertence a um arquivo
        de melhor escore; acima disso o arquivo é redundante, by default 0.2.
    volume_weight : float, optional
        Peso do volume (0 a 1) no escore; o complemento pesa a qualidade, by default 0.5.
    top_k : int | None, optional
        Se informado, seleciona no máximo os ``top_k`` melhores arquivos elegíveis.
    max_total_usable_rows : int | None, optional
        Se informado, para de selecionar ao atingir esse total de tweets úteis (orçamento,
        ex.: custo de rotulagem por API).
    """

    required_language: str = "pt"
    minimum_characters: int = 5
    minimum_words: int = 2
    minimum_usable_rows: int = 20
    minimum_usable_ratio: float = 0.3
    maximum_cross_file_duplicate_ratio: float = 0.2
    volume_weight: float = 0.5
    top_k: int | None = None
    max_total_usable_rows: int | None = None

    def __post_init__(self) -> None:
        """Valida os limites dos critérios.

        Raises
        ------
        ValueError
            Se algum parâmetro estiver fora do intervalo permitido.
        """
        if not 0.0 <= self.volume_weight <= 1.0:
            raise ValueError("volume_weight deve estar entre 0 e 1")
        if not 0.0 <= self.minimum_usable_ratio <= 1.0:
            raise ValueError("minimum_usable_ratio deve estar entre 0 e 1")
        if not 0.0 <= self.maximum_cross_file_duplicate_ratio <= 1.0:
            raise ValueError("maximum_cross_file_duplicate_ratio deve estar entre 0 e 1")
        for name in ("top_k", "max_total_usable_rows"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} deve ser >= 1 quando informado")


def _mean_or_zero(series: pl.Series) -> float:
    """Média da série como ``float``; 0.0 quando não há valores."""
    return float(cast("float | None", series.mean()) or 0.0)


def _build_file_key(file_path: Path) -> str:
    """Pseudonimiza o nome do arquivo (screen name) em uma chave curta e estável."""
    return calculate_text_hash(file_path.stem)[:_FILE_KEY_LENGTH]


def _build_failed_profile(file_path: Path, *, read_ok: bool) -> dict[str, Any]:
    """Cria a linha de perfil de um arquivo ilegível ou com schema incompatível."""
    profile: dict[str, Any] = dict.fromkeys(CATALOG_SCHEMA)
    profile.update(
        file_key=_build_file_key(file_path),
        path=str(file_path),
        size_bytes=file_path.stat().st_size if file_path.exists() else 0,
        read_ok=read_ok,
        schema_ok=False,
    )
    return profile


def profile_bronze_file(file_path: Path, criteria: BronzeSelectionCriteria) -> dict[str, object]:
    """Perfila um arquivo bronze, sem nunca propagar falha de leitura.

    Parameters
    ----------
    file_path : Path
        Arquivo Parquet de um usuário.
    criteria : BronzeSelectionCriteria
        Critérios que definem um tweet "útil".

    Returns
    -------
    dict[str, object]
        Linha do catálogo (chaves de :data:`CATALOG_SCHEMA`). Arquivos ilegíveis têm
        ``read_ok=False``; com colunas faltando, ``schema_ok=False``.

    Examples
    --------
    >>> profile_bronze_file(
    ...     Path("data/bronze/x.parquet"), BronzeSelectionCriteria()
    ... )  # doctest: +SKIP
    """
    try:
        schema = pl.read_parquet_schema(file_path)
        if not set(_REQUIRED_COLUMNS) <= set(schema):
            return _build_failed_profile(file_path, read_ok=True)
        frame = read_parquet(file_path, columns=list(_REQUIRED_COLUMNS))
    except (PolarsError, OSError, ValueError) as exception:
        logger.debug("Arquivo bronze ilegível (%s): %s", _build_file_key(file_path), exception)
        return _build_failed_profile(file_path, read_ok=False)

    text = pl.col(_RAW_TEXT_COLUMN)
    is_usable = (
        ~pl.col(IS_RETWEET_COLUMN).fill_null(False)
        & (pl.col(LANGUAGE_COLUMN) == criteria.required_language)
        & (text.str.len_chars() >= criteria.minimum_characters)
        & (text.str.count_matches(r"\S+") >= criteria.minimum_words)
    ).fill_null(False)

    usable_texts = frame.filter(is_usable)[_RAW_TEXT_COLUMN]
    n_rows = frame.height
    n_usable = usable_texts.len()
    profile = _build_failed_profile(file_path, read_ok=True)
    profile.update(
        schema_ok=True,
        n_rows=n_rows,
        n_usable_rows=n_usable,
        usable_ratio=n_usable / n_rows if n_rows else 0.0,
        language_ratio=(
            _mean_or_zero(frame[LANGUAGE_COLUMN] == criteria.required_language) if n_rows else 0.0
        ),
        retweet_ratio=_mean_or_zero(frame[IS_RETWEET_COLUMN].cast(pl.Float64)) if n_rows else 0.0,
        unique_text_ratio=usable_texts.n_unique() / n_usable if n_usable else 0.0,
        mean_text_chars=_mean_or_zero(usable_texts.str.len_chars()) if n_usable else 0.0,
        n_users=frame[_USER_ID_COLUMN].n_unique(),
        created_at_min=frame[_CREATED_AT_COLUMN].min(),
        created_at_max=frame[_CREATED_AT_COLUMN].max(),
    )
    return profile


def build_bronze_catalog(
    directory: Path,
    criteria: BronzeSelectionCriteria | None = None,
    *,
    max_workers: int | None = None,
    show_progress: bool = True,
) -> pl.DataFrame:
    """Perfila em paralelo todos os ``*.parquet`` de um diretório bronze.

    Parameters
    ----------
    directory : Path
        Diretório com os Parquets por usuário (``paths.data_bronze_dir``).
    criteria : BronzeSelectionCriteria | None, optional
        Critérios de utilidade do tweet, by default ``BronzeSelectionCriteria()``.
    max_workers : int | None, optional
        Número de threads, by default None (automático).
    show_progress : bool, optional
        Exibe barra de progresso, by default True.

    Returns
    -------
    pl.DataFrame
        Um registro por arquivo, ordenado por ``path``, com as colunas de
        :data:`CATALOG_SCHEMA`.

    Raises
    ------
    FileNotFoundError
        Se o diretório não contiver arquivos ``*.parquet``.

    Examples
    --------
    >>> build_bronze_catalog(Path("data/bronze")).height  # doctest: +SKIP
    40333
    """
    criteria = criteria or BronzeSelectionCriteria()
    file_paths = sorted(directory.glob("*.parquet"))
    if not file_paths:
        raise FileNotFoundError(f"Nenhum arquivo *.parquet encontrado em: {directory}")

    result = execute_parallel_tasks(
        lambda path: profile_bronze_file(path, criteria),
        file_paths,
        max_workers=max_workers,
        task_description="Perfilando arquivos bronze",
        show_progress=show_progress,
    )
    for failure in result.failures:
        logger.error("Falha inesperada ao perfilar um arquivo bronze: %s", failure.error)
    catalog = pl.DataFrame(result.successes, schema=CATALOG_SCHEMA).sort(_PATH_COLUMN)
    logger.info(
        "Catálogo bronze: %d arquivo(s), %d legível(is), %d com schema válido.",
        catalog.height,
        catalog["read_ok"].sum(),
        catalog["schema_ok"].sum(),
    )
    return catalog


def _compute_exclusion_reason(criteria: BronzeSelectionCriteria) -> pl.Expr:
    """Expressão com o primeiro motivo de inelegibilidade individual (nulo se elegível)."""
    return (
        pl.when(~pl.col("read_ok"))
        .then(pl.lit("ilegivel"))
        .when(~pl.col("schema_ok"))
        .then(pl.lit("schema_incompativel"))
        .when(pl.col("n_usable_rows") < criteria.minimum_usable_rows)
        .then(pl.lit("poucos_tweets_uteis"))
        .when(pl.col("usable_ratio") < criteria.minimum_usable_ratio)
        .then(pl.lit("baixo_rendimento_util"))
        .otherwise(None)
    )


def _normalize_path_expression(column: str) -> pl.Expr:
    """Normaliza separadores de caminho (vetorizado) para comparar caminhos do polars."""
    return pl.col(column).str.replace_all("\\", "/", literal=True)


def _compute_owned_rows(ranked_candidates: pl.DataFrame) -> pl.DataFrame:
    """Conta, por posição no ranking, as linhas cujo ``tweet_id`` pertence a esse arquivo.

    Cada ``tweet_id`` pertence ao arquivo de melhor posição (menor ``rank``) que o contém;
    nos demais, a linha é apenas duplicata. Usa o hash do ``tweet_id`` para reduzir memória.

    Returns
    -------
    pl.DataFrame
        Colunas ``rank`` e ``n_owned_rows``.
    """
    if ranked_candidates.is_empty():
        return pl.DataFrame(schema={"rank": pl.Int64, "n_owned_rows": pl.Int64})
    rank_table = ranked_candidates.select(
        _normalize_path_expression(_PATH_COLUMN).alias("_source_path"), "rank"
    )
    return (
        pl.scan_parquet(
            ranked_candidates[_PATH_COLUMN].to_list(), include_file_paths="_source_path"
        )
        .select(pl.col(TWEET_ID_COLUMN).hash().alias("_tweet_hash"), "_source_path")
        .with_columns(_normalize_path_expression("_source_path"))
        .join(rank_table.lazy(), on="_source_path")
        .filter(pl.col("rank") == pl.col("rank").min().over("_tweet_hash"))
        .group_by("rank")
        .agg(pl.len().cast(pl.Int64).alias("n_owned_rows"))
        .collect()
    )


def rank_bronze_files(
    catalog: pl.DataFrame, criteria: BronzeSelectionCriteria | None = None
) -> pl.DataFrame:
    """Calcula elegibilidade, escore, posição e seleção de cada arquivo do catálogo.

    O escore (0 a 1) combina volume e qualidade::

        volume = log1p(n_usable_rows) / log1p(max(n_usable_rows))
        qualidade = usable_ratio * unique_text_ratio
        escore = w * volume + (1 - w) * qualidade  # w = criteria.volume_weight

    O log evita que poucos usuários muito prolíficos dominem o ranking.

    Duplicatas entre arquivos não excluem os dois arquivos: cada ``tweet_id`` pertence ao
    arquivo candidato de melhor escore que o contém. Só é marcado como redundante
    (``duplicado_entre_arquivos``) o arquivo cuja fração de linhas já pertencentes a arquivos
    melhores excede ``maximum_cross_file_duplicate_ratio``. Os demais permanecem elegíveis e o
    carregamento (``drop_duplicate_tweet_ids=True``, arquivos na ordem do ranking) descarta
    as linhas repetidas. A seleção percorre os elegíveis do maior ao menor escore,
    respeitando ``top_k`` e ``max_total_usable_rows`` (contado em tweets úteis *novos*).

    Parameters
    ----------
    catalog : pl.DataFrame
        Saída de :func:`build_bronze_catalog`.
    criteria : BronzeSelectionCriteria | None, optional
        Critérios de elegibilidade/seleção, by default ``BronzeSelectionCriteria()``.

    Returns
    -------
    pl.DataFrame
        Catálogo com ``exclusion_reason``, ``eligible``, ``score``, ``rank`` (só elegíveis),
        ``n_owned_rows``, ``cross_file_duplicate_ratio``, ``n_new_usable_rows`` e
        ``selected``, com os elegíveis primeiro, por ``rank``.

    Examples
    --------
    >>> rank_bronze_files(catalog).filter(pl.col("selected")).height  # doctest: +SKIP
    """
    criteria = criteria or BronzeSelectionCriteria()
    max_usable = cast("int | None", catalog["n_usable_rows"].max())
    volume_norm = math.log1p(max_usable or 0) or 1.0
    scored = catalog.with_columns(
        _compute_exclusion_reason(criteria).alias("exclusion_reason"),
        (
            criteria.volume_weight * (pl.col("n_usable_rows").fill_null(0).log1p() / volume_norm)
            + (1 - criteria.volume_weight)
            * pl.col("usable_ratio").fill_null(0.0)
            * pl.col("unique_text_ratio").fill_null(0.0)
        ).alias("score"),
    )
    individually_rejected = scored.filter(pl.col("exclusion_reason").is_not_null()).with_columns(
        pl.lit(None, dtype=pl.Int64).alias("n_owned_rows"),
        pl.lit(None, dtype=pl.Float64).alias("cross_file_duplicate_ratio"),
    )
    candidates = (
        scored.filter(pl.col("exclusion_reason").is_null())
        .sort(["score", "file_key"], descending=[True, False])
        .with_row_index("rank", offset=1)
        .with_columns(pl.col("rank").cast(pl.Int64))
    )
    candidates = (
        candidates.join(_compute_owned_rows(candidates), on="rank", how="left")
        .with_columns(pl.col("n_owned_rows").fill_null(0))
        .with_columns(
            (1 - pl.col("n_owned_rows") / pl.col("n_rows")).alias("cross_file_duplicate_ratio")
        )
    )
    is_redundant = (
        pl.col("cross_file_duplicate_ratio") > criteria.maximum_cross_file_duplicate_ratio
    )
    redundant = candidates.filter(is_redundant).with_columns(
        pl.lit("duplicado_entre_arquivos").alias("exclusion_reason")
    )
    eligible = (
        candidates.filter(~is_redundant)
        .drop("rank")
        .with_row_index("rank", offset=1)
        .with_columns(
            pl.col("rank").cast(pl.Int64),
            (pl.col("n_usable_rows") * (1 - pl.col("cross_file_duplicate_ratio")))
            .round()
            .cast(pl.Int64)
            .alias("n_new_usable_rows"),
        )
    )
    selected = pl.Series([True] * eligible.height, dtype=pl.Boolean)
    if criteria.max_total_usable_rows:
        previous_total = eligible["n_new_usable_rows"].cum_sum() - eligible["n_new_usable_rows"]
        selected &= previous_total < criteria.max_total_usable_rows
    if criteria.top_k:
        selected &= eligible["rank"] <= criteria.top_k
    eligible = eligible.with_columns(selected.alias("selected"), pl.lit(True).alias("eligible"))

    rejected = pl.concat(
        [individually_rejected, redundant.drop("rank")], how="diagonal_relaxed"
    ).with_columns(
        pl.lit(None, dtype=pl.Int64).alias("rank"),
        pl.lit(None, dtype=pl.Int64).alias("n_new_usable_rows"),
        pl.lit(False).alias("selected"),
        pl.lit(False).alias("eligible"),
    )
    ranked = pl.concat([eligible, rejected.select(eligible.columns)], how="vertical")
    logger.info(
        "Ranqueamento bronze: %d elegível(is), %d selecionado(s), %d tweet(s) útil(is) novo(s).",
        ranked["eligible"].sum(),
        ranked["selected"].sum(),
        ranked.filter(pl.col("selected"))["n_new_usable_rows"].sum(),
    )
    return ranked


def write_bronze_catalog(catalog: pl.DataFrame, file_path: Path) -> None:
    """Grava o catálogo ranqueado em Parquet (fora de ``data/bronze``).

    Parameters
    ----------
    catalog : pl.DataFrame
        Saída de :func:`rank_bronze_files`.
    file_path : Path
        Destino (ex.: ``data/silver/bronze_catalog.parquet``).

    Raises
    ------
    ValueError
        Se o destino estiver dentro de um diretório chamado ``bronze`` — colidiria com o
        ``glob("*.parquet")`` do carregamento do lote bruto.

    Examples
    --------
    >>> write_bronze_catalog(catalog, Path("data/silver/bronze_catalog.parquet"))  # doctest: +SKIP
    """
    if file_path.parent.name == "bronze":
        raise ValueError(f"O catálogo não pode ser gravado em data/bronze: {file_path}")
    write_parquet(catalog, file_path)
    logger.info("Catálogo bronze gravado em: %s", file_path)


def read_selected_bronze_paths(catalog_path: Path) -> list[Path]:
    """Lê o catálogo gravado e devolve os caminhos dos arquivos selecionados.

    Parameters
    ----------
    catalog_path : Path
        Catálogo produzido por :func:`write_bronze_catalog`.

    Returns
    -------
    list[Path]
        Caminhos dos arquivos com ``selected=True``, do melhor ao pior escore; pode ser
        passada a ``load_raw_tweet_batch(..., file_paths=...)``.

    Examples
    --------
    >>> read_selected_bronze_paths(Path("data/silver/bronze_catalog.parquet"))  # doctest: +SKIP
    """
    selected = read_parquet(catalog_path).filter(pl.col("selected")).sort("rank")
    return [Path(value) for value in selected[_PATH_COLUMN].to_list()]
