"""Executa preprocess, label-hf, label-hf-secondary e label-hf-extra sobre ``data/bronze/tweets_data.csv``.

A etapa ``preprocessing`` do pipeline (``src/main.py --stage preprocessing``) lê o lote
Parquet de tweets coletados por usuário em ``data/bronze/*.parquet``. Já o
``tweets_data.csv`` é um CSV simples (separador ``;``, colunas ``id_screen_name`` e
``full_text``), sem metadados de coleta (retweet/idioma). Por isso este script:

1. lê o CSV (bronze, somente leitura) e monta o contrato mínimo do pipeline: ``id`` único
   por tweet e ``text``. ``id_screen_name`` identifica o **usuário** (há repetições), não o
   tweet; é descartado (minimização, LGPD) e o ``id`` é derivado da posição da linha no CSV;
2. normaliza o texto e aplica os filtros de inclusão (``preprocess``), gravando o corpus
   em ``paths.normalized_corpus_file`` (silver);
3. rotula todos os tweets com o modelo do Hugging Face primário (``label-hf``), com o
   secundário (``label-hf-secondary``) e com os modelos adicionais configurados em
   ``configs/labeling.yaml -> huggingface_extra`` (``label-hf-extra``), via
   ``src/main.py --stage labeling``.

Atenção: o corpus normalizado e as bases ``tweets_data_huggingface*`` são sobrescritos. A
rotulagem retoma do checkpoint (``data/silver/labeling_checkpoints``).

Uso
---
    uv run python scripts/run_tweets_data_pipeline.py
    uv run python scripts/run_tweets_data_pipeline.py --steps label-hf --max-workers 4
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config.environment import configure_environment_variables
from config.logging import configure_logging
from config.paths import ProjectPaths, load_project_paths
from data.authors import build_author_key_table, build_row_id_expression, write_author_key_table
from data.writer import write_dataset
from io_utils.csv import read_csv
from main import main as run_pipeline
from preprocessing.pipeline import run_preprocessing_pipeline
from utils.privacy import resolve_pseudonymization_key

logger = logging.getLogger(__name__)

DEFAULT_CSV_PATH = ROOT / "data" / "bronze" / "tweets_data.csv"
CSV_SEPARATOR = ";"
USER_ID_COLUMN = "id_screen_name"
RAW_TEXT_COLUMN = "full_text"
STEPS: tuple[str, ...] = (
    "preprocess",
    "label-hf",
    "label-hf-secondary",
    "label-hf-extra",
    "pseudonymize-authors",
)
# `pseudonymize-authors` exige PSEUDONYMIZATION_KEY no .env, então fica fora do padrão.
DEFAULT_STEPS: tuple[str, ...] = ("preprocess", "label-hf", "label-hf-secondary", "label-hf-extra")
_LABEL_SOURCE_BY_STEP = {
    "label-hf": "huggingface",
    "label-hf-secondary": "huggingface_secondary",
    "label-hf-extra": "huggingface_extra",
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
    >>> parse_arguments(["--steps", "label-hf"]).steps
    ['label-hf']
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-c", "--csv", type=Path, default=DEFAULT_CSV_PATH, help="CSV bronze de entrada."
    )
    parser.add_argument(
        "-s",
        "--steps",
        nargs="+",
        choices=STEPS,
        default=list(DEFAULT_STEPS),
        help=(
            "Etapas a executar, na ordem informada (padrão: preprocess, label-hf, "
            "label-hf-secondary e label-hf-extra). `pseudonymize-authors` grava data/silver/"
            "autores_pseudonimizados.parquet e exige PSEUDONYMIZATION_KEY no .env."
        ),
    )
    parser.add_argument("-w", "--max-workers", type=int, default=None, help="Máximo de processos.")
    parser.add_argument(
        "-p",
        "--portuguese-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Aplica (padrão) ou desliga (--no-portuguese-filter) o filtro heurístico de "
            "idioma por stopwords no preprocess. Desligado, mantém textos em pt e não pt."
        ),
    )
    parser.add_argument(
        "-n",
        "--label-sample-size",
        default=None,
        metavar="N|all",
        help=(
            "Tweets rotulados em label-hf-secondary e label-hf-extra: `all` (corpus inteiro) "
            "ou um inteiro N (amostra). Omitido, usa labeling.yaml -> gold_sets.sample_size. "
            "Não afeta o label-hf primário."
        ),
    )
    return parser.parse_args(argv)


def load_tweets_csv(csv_path: Path) -> pl.DataFrame:
    """Lê o CSV bronze e monta o contrato mínimo (``id`` único e ``text``).

    Parameters
    ----------
    csv_path : Path
        Caminho do ``tweets_data.csv``.

    Returns
    -------
    pl.DataFrame
        Colunas ``id`` (``t0000001``, ``t0000002``, ... pela ordem do CSV) e ``text``,
        sem textos vazios.

    Raises
    ------
    DataNotFoundError
        Se o arquivo não existir.
    KeyError
        Se o CSV não tiver a coluna ``full_text``.

    Examples
    --------
    >>> load_tweets_csv(Path("data/bronze/tweets_data.csv"))  # doctest: +SKIP
    """
    raw = read_csv(csv_path, separator=CSV_SEPARATOR)
    return (
        raw.select(pl.col(RAW_TEXT_COLUMN).alias("text"))
        .with_row_index("row_number", offset=1)
        .with_columns(build_row_id_expression())
        .filter(pl.col("text").str.strip_chars().str.len_chars() > 0)
        .select("id", "text")
    )


def run_preprocess_step(
    paths: ProjectPaths,
    csv_path: Path,
    *,
    max_workers: int | None = None,
    apply_portuguese_filter: bool = True,
) -> Path:
    """Normaliza o CSV bronze e grava o corpus normalizado (silver).

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    csv_path : Path
        Caminho do ``tweets_data.csv``.
    max_workers : int | None, optional
        Repassado a :func:`preprocessing.pipeline.run_preprocessing_pipeline`, by default None.
    apply_portuguese_filter : bool, optional
        Se ``False``, desliga o filtro heurístico de idioma, by default True.

    Returns
    -------
    Path
        Caminho do corpus normalizado gravado.

    Examples
    --------
    >>> run_preprocess_step(paths, DEFAULT_CSV_PATH)  # doctest: +SKIP
    """
    tweets = load_tweets_csv(csv_path)
    normalized = run_preprocessing_pipeline(
        tweets, max_workers=max_workers, apply_portuguese_filter=apply_portuguese_filter
    )
    write_dataset(normalized, paths.normalized_corpus_file)
    logger.info(
        "preprocess concluído: %d/%d tweet(s) mantido(s) -> %s",
        normalized.height,
        tweets.height,
        paths.normalized_corpus_file,
    )
    return paths.normalized_corpus_file


def run_pseudonymize_authors_step(paths: ProjectPaths, csv_path: Path) -> Path:
    """Grava a tabela ``id -> author_key`` (HMAC do usuário) a partir do CSV bronze.

    O CSV bronze é somente leitura. O identificador original do usuário não é gravado:
    só o pseudônimo, que permite agrupar por autor no split sem reidentificá-lo.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto (usa ``data/silver``).
    csv_path : Path
        Caminho do ``tweets_data.csv``.

    Returns
    -------
    Path
        Caminho da tabela gravada.

    Raises
    ------
    MissingEnvironmentVariableError
        Se ``PSEUDONYMIZATION_KEY`` não estiver definida no ambiente/.env.

    Examples
    --------
    >>> run_pseudonymize_authors_step(paths, DEFAULT_CSV_PATH)  # doctest: +SKIP
    """
    key = resolve_pseudonymization_key()
    raw = read_csv(csv_path, separator=CSV_SEPARATOR)
    table = build_author_key_table(raw, key=key, author_column=USER_ID_COLUMN)
    return write_author_key_table(table, paths.data_silver_dir)


def run_tweets_data_pipeline(argv: Sequence[str] | None = None) -> None:
    """Executa as etapas escolhidas sobre ``data/bronze/tweets_data.csv``.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        Argumentos de linha de comando, by default None (usa ``sys.argv[1:]``).

    Examples
    --------
    >>> run_tweets_data_pipeline(["--steps", "preprocess"])  # doctest: +SKIP
    """
    args = parse_arguments(argv)
    configure_environment_variables()
    configure_logging()

    for step in args.steps:
        logger.info("Executando etapa '%s'...", step)
        if step == "preprocess":
            run_preprocess_step(
                load_project_paths(),
                args.csv,
                max_workers=args.max_workers,
                apply_portuguese_filter=args.portuguese_filter,
            )
            continue
        if step == "pseudonymize-authors":
            run_pseudonymize_authors_step(load_project_paths(), args.csv)
            continue
        pipeline_args = ["--stage", "labeling", "--label-source", _LABEL_SOURCE_BY_STEP[step]]
        if args.label_sample_size is not None and step != "label-hf":
            pipeline_args += ["--label-sample-size", args.label_sample_size]
        run_pipeline(pipeline_args)


if __name__ == "__main__":
    run_tweets_data_pipeline()
