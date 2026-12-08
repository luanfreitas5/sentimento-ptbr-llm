"""Converte os ``dataset_labeled_*.parquet`` externos em gold sets no formato do pipeline.

Os arquivos ``data/gold/dataset_labeled_gpt-6-luna_effort-low.parquet`` e
``data/gold/dataset_labeled_UnB-Llama-3.3-70B-Instruct.parquet`` trazem o corpus inteiro
rotulado pelos dois LLMs, com o contrato ``id_screen_name``/``text``/``sentiment``/``score``
(``Positivo``/``Negativo``/``Neutro``/``Indefinido``, ``id_screen_name`` = id do **usuário**,
repetido entre tweets). Já os gold sets do pipeline (``paths.gold_openai_file`` e
``paths.gold_unb_file``) têm o contrato ``LabeledSourceSchema`` (``id``, ``text``,
``text_normalized``, ``sentiment_label``, ``confidence_score``) e cobrem só a amostra
determinística de ``configs/labeling.yaml -> gold_sets``.

Este script alinha cada arquivo externo ao corpus normalizado (silver) por
``(id_screen_name, text)``, restringe à mesma amostra dos gold sets e grava os resultados
nos caminhos dos gold sets, mais o ``.meta.json`` ao lado. Os arquivos de entrada nunca são
modificados. O ``id_screen_name`` do CSV bronze só é usado para o alinhamento e não é
gravado (minimização, LGPD).

Uso
---
    uv run python scripts/adjust_labeled_datasets_to_gold.py
    uv run python scripts/adjust_labeled_datasets_to_gold.py --full-corpus
"""

import argparse
import logging
import re
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config.logging import configure_logging
from config.paths import ProjectPaths, load_project_paths
from constants.labels import UNDEFINED_LABEL
from data.gold import normalize_gold_label
from data.writer import write_dataset
from exceptions.data import DataNotFoundError, DataValidationError
from io_utils.csv import read_csv
from io_utils.json import write_json
from io_utils.yaml import read_yaml
from pipelines.labeling import select_gold_sample_for
from schemas.labeling import validate_labeled_source
from utils.hashing import calculate_file_hash

logger = logging.getLogger(__name__)

CSV_PATH = ROOT / "data" / "bronze" / "tweets_data.csv"
LABELING_CONFIG_PATH = ROOT / "configs" / "labeling.yaml"
CSV_SEPARATOR = ";"
# entrada externa -> (nome da fonte no pipeline, chave em `labeling.yaml -> gold_sets`)
INPUT_FILE_NAMES: dict[str, tuple[str, str]] = {
    "dataset_labeled_gpt-6-luna_effort-low.parquet": ("gold_openai", "openai"),
    "dataset_labeled_UnB-Llama-3.3-70B-Instruct.parquet": ("gold_unb", "unb"),
}


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Interpreta os argumentos de linha de comando do script.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        Argumentos a interpretar, by default None (usa ``sys.argv[1:]``).

    Returns
    -------
    argparse.Namespace
        Argumentos interpretados.

    Examples
    --------
    >>> parse_arguments(["--full-corpus"]).full_corpus
    True
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-f",
        "--full-corpus",
        action="store_true",
        help="Não restringe à amostra dos gold sets (mantém todos os tweets alinhados).",
    )
    return parser.parse_args(argv)


def build_corpus_with_user_id(paths: ProjectPaths, csv_path: Path) -> pl.DataFrame:
    """Anexa ``id_screen_name`` ao corpus normalizado pela posição da linha no CSV bronze.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    csv_path : Path
        Caminho do ``tweets_data.csv``.

    Returns
    -------
    pl.DataFrame
        Colunas ``id``, ``text``, ``text_normalized`` e ``id_screen_name``.

    Raises
    ------
    DataNotFoundError
        Se o corpus normalizado ou o CSV não existir.

    Examples
    --------
    >>> build_corpus_with_user_id(paths, CSV_PATH)  # doctest: +SKIP
    """
    if not paths.normalized_corpus_file.is_file():
        raise DataNotFoundError(str(paths.normalized_corpus_file))
    corpus = pl.read_parquet(paths.normalized_corpus_file)
    raw = (
        read_csv(csv_path, separator=CSV_SEPARATOR)
        .select(pl.col("id_screen_name").cast(pl.Int64))
        .with_row_index("row_number", offset=1)
        .with_columns(
            id=pl.format("t{}", pl.col("row_number").cast(pl.String).str.zfill(7)),
        )
        .select("id", "id_screen_name")
    )
    return corpus.join(raw, on="id", how="left")


_URL_OR_MENTION_PATTERN = re.compile(r"https?://\S+|@\w+")
_NON_WORD_PATTERN = re.compile(r"[\W_]+")
_REPEATED_CHARACTER_PATTERN = re.compile(r"(.)\1+")


def build_match_key(text: str) -> str:
    """Reduz um texto à chave de alinhamento, tolerante à limpeza do dataset externo.

    O dataset externo removeu URLs, menções, ``#``, quebras de linha e espaços extras e
    colapsou letras repetidas (``KKKK`` -> ``KK``). A chave descarta tudo isso para que o
    mesmo tweet case dos dois lados.

    Parameters
    ----------
    text : str
        Texto do tweet.

    Returns
    -------
    str
        Texto em minúsculas, sem URLs/menções/pontuação/espaços e sem letras repetidas.

    Examples
    --------
    >>> build_match_key("Ótimo!! KKKK @fulano https://t.co/x")
    'ótimok'
    """
    without_links = _URL_OR_MENTION_PATTERN.sub("", text.lower())
    return _REPEATED_CHARACTER_PATTERN.sub(r"\1", _NON_WORD_PATTERN.sub("", without_links))


def _add_occurrence(dataframe: pl.DataFrame) -> pl.DataFrame:
    """Cria ``match_key`` e numera repetições de ``(id_screen_name, match_key)`` por ordem."""
    return dataframe.with_columns(
        match_key=pl.col("text").map_elements(build_match_key, return_dtype=pl.String)
    ).with_columns(occurrence=pl.int_range(pl.len()).over(["id_screen_name", "match_key"]))


def adjust_labeled_dataset(
    labeled: pl.DataFrame, corpus: pl.DataFrame, *, sample_ids: pl.Series | None
) -> pl.DataFrame:
    """Alinha um dataset rotulado externo ao corpus e o converte ao contrato do gold set.

    Parameters
    ----------
    labeled : pl.DataFrame
        Dataset externo (``id_screen_name``, ``text``, ``sentiment``, ``score``).
    corpus : pl.DataFrame
        Saída de :func:`build_corpus_with_user_id`.
    sample_ids : pl.Series | None
        ``id`` da amostra dos gold sets; ``None`` mantém todos os tweets alinhados.

    Returns
    -------
    pl.DataFrame
        Base validada por ``LabeledSourceSchema``, ordenada por ``id``. Tweets da amostra
        ausentes no dataset externo não aparecem (o aviso é emitido pelo chamador).

    Raises
    ------
    DataValidationError
        Se houver rótulo não reconhecido ou o resultado violar o contrato.

    Examples
    --------
    >>> adjust_labeled_dataset(labeled, corpus, sample_ids=None)  # doctest: +SKIP
    """
    labels = labeled.select(
        "id_screen_name",
        "text",
        pl.col("sentiment")
        .str.to_lowercase()
        .map_elements(
            lambda value: (
                UNDEFINED_LABEL if value == UNDEFINED_LABEL else normalize_gold_label(value)
            ),
            return_dtype=pl.String,
        )
        .alias("sentiment_label"),
        pl.col("score").alias("confidence_score"),
    )
    unknown = labels.filter(pl.col("sentiment_label").is_null()).height
    if unknown:
        raise DataValidationError(
            schema_name="DatasetLabeled", detail=f"{unknown} rótulo(s) não reconhecidos"
        )
    base = corpus if sample_ids is None else corpus.filter(pl.col("id").is_in(sample_ids.implode()))
    joined = _add_occurrence(base).join(
        _add_occurrence(labels).drop("text"),
        on=["id_screen_name", "match_key", "occurrence"],
        how="inner",
    )
    return validate_labeled_source(
        joined.select("id", "text", "text_normalized", "sentiment_label", "confidence_score").sort(
            "id"
        )
    )


def run_adjustment(paths: ProjectPaths, *, full_corpus: bool = False) -> list[Path]:
    """Gera os dois gold sets a partir dos ``dataset_labeled_*.parquet``.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    full_corpus : bool, optional
        Se ``True``, não restringe à amostra dos gold sets, by default False.

    Returns
    -------
    list[Path]
        Gold sets gravados.

    Raises
    ------
    DataNotFoundError
        Se algum dataset de entrada, o corpus ou o CSV não existir.

    Examples
    --------
    >>> run_adjustment(load_project_paths())  # doctest: +SKIP
    """
    labeling_config = read_yaml(LABELING_CONFIG_PATH)
    gold_config = labeling_config["gold_sets"]
    corpus = build_corpus_with_user_id(paths, CSV_PATH)
    if corpus["id_screen_name"].null_count():
        raise DataValidationError(
            schema_name="Corpus", detail="há tweets do corpus sem linha correspondente no CSV"
        )
    sample_ids = (
        None
        if full_corpus
        else select_gold_sample_for(
            paths,
            corpus,
            sample_size=gold_config["sample_size"],
            random_seed=gold_config["random_state"],
            random_fraction=gold_config.get("sampling", {}).get("random_fraction", 1.0),
            confidence_bins=gold_config.get("sampling", {}).get("confidence_bins", 3),
        )["id"]
    )
    corpus_hash = calculate_file_hash(paths.normalized_corpus_file)
    output_paths = {"gold_openai": paths.gold_openai_file, "gold_unb": paths.gold_unb_file}

    written: list[Path] = []
    for file_name, (source_name, config_key) in INPUT_FILE_NAMES.items():
        input_path = paths.data_gold_dir / file_name
        if not input_path.is_file():
            raise DataNotFoundError(str(input_path))
        adjusted = adjust_labeled_dataset(
            pl.read_parquet(input_path), corpus, sample_ids=sample_ids
        )
        expected = corpus.height if sample_ids is None else sample_ids.len()
        if adjusted.height < expected:
            logger.warning(
                "%s: %d de %d tweets sem correspondência no dataset externo.",
                file_name,
                expected - adjusted.height,
                expected,
            )
        output_path = output_paths[source_name]
        write_dataset(adjusted, output_path)
        model_config = gold_config[config_key]
        write_json(
            {
                "source": source_name,
                "model": model_config["model"],
                "reasoning_effort": model_config["reasoning_effort"],
                "origin_file": file_name,
                "origin_sha256": calculate_file_hash(input_path),
                "sample_size": None if full_corpus else gold_config["sample_size"],
                "n_tweets": adjusted.height,
                "normalized_corpus_sha256": corpus_hash,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            output_path.with_suffix(".meta.json"),
        )
        logger.info(
            "Gold set '%s' gravado em %s (%d tweets).", source_name, output_path, adjusted.height
        )
        written.append(output_path)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    """Ponto de entrada do script."""
    arguments = parse_arguments(argv)
    configure_logging()
    run_adjustment(load_project_paths(), full_corpus=arguments.full_corpus)


if __name__ == "__main__":
    main()
