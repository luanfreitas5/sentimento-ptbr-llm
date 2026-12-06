"""Perfila e ranqueia os Parquets por usuário de ``data/bronze`` e marca os melhores.

Grava o catálogo ranqueado em ``data/silver/bronze_catalog.parquet`` (nunca em ``data/bronze``) e
imprime um resumo agregado, sem nomes de usuários (LGPD). Os arquivos de entrada não são
modificados. Para processar só a seleção, use
``load_raw_tweet_batch(dir, file_paths=read_selected_bronze_paths(catalogo))``.

Uso
---
    uv run python scripts/rank_bronze_files.py
    uv run python scripts/rank_bronze_files.py --top-k 5000
    uv run python scripts/rank_bronze_files.py --max-total-usable-rows 500000
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config.logging import configure_logging
from config.paths import load_project_paths
from data.bronze_catalog import (
    BRONZE_CATALOG_FILE_NAME,
    BronzeSelectionCriteria,
    build_bronze_catalog,
    rank_bronze_files,
    write_bronze_catalog,
)

logger = logging.getLogger(__name__)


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
    >>> parse_arguments(["--top-k", "10"]).top_k
    10
    """
    defaults = BronzeSelectionCriteria()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-l", "--language", default=defaults.required_language)
    parser.add_argument("-r", "--min-usable-rows", type=int, default=defaults.minimum_usable_rows)
    parser.add_argument(
        "-u", "--min-usable-ratio", type=float, default=defaults.minimum_usable_ratio
    )
    parser.add_argument(
        "-d",
        "--max-duplicate-ratio",
        type=float,
        default=defaults.maximum_cross_file_duplicate_ratio,
    )
    parser.add_argument("-v", "--volume-weight", type=float, default=defaults.volume_weight)
    parser.add_argument("-k", "--top-k", type=int, default=None)
    parser.add_argument("-m", "--max-total-usable-rows", type=int, default=None)
    parser.add_argument("-w", "--max-workers", type=int, default=None)
    return parser.parse_args(argv)


def run_ranking(arguments: argparse.Namespace) -> Path:
    """Executa perfilamento, ranqueamento e gravação do catálogo.

    Parameters
    ----------
    arguments : argparse.Namespace
        Argumentos de :func:`parse_arguments`.

    Returns
    -------
    Path
        Caminho do catálogo gravado.

    Examples
    --------
    >>> run_ranking(parse_arguments([]))  # doctest: +SKIP
    """
    paths = load_project_paths()
    criteria = BronzeSelectionCriteria(
        required_language=arguments.language,
        minimum_usable_rows=arguments.min_usable_rows,
        minimum_usable_ratio=arguments.min_usable_ratio,
        maximum_cross_file_duplicate_ratio=arguments.max_duplicate_ratio,
        volume_weight=arguments.volume_weight,
        top_k=arguments.top_k,
        max_total_usable_rows=arguments.max_total_usable_rows,
    )
    catalog = rank_bronze_files(
        build_bronze_catalog(paths.data_bronze_dir, criteria, max_workers=arguments.max_workers),
        criteria,
    )
    output_path = paths.data_silver_dir / BRONZE_CATALOG_FILE_NAME
    write_bronze_catalog(catalog, output_path)

    reasons = (
        catalog.filter(~pl.col("eligible"))
        .group_by("exclusion_reason")
        .len()
        .sort("len", descending=True)
    )
    logger.info("Motivos de exclusão:\n%s", reasons)
    logger.info(
        "Total: %d arquivos | %d linhas | %d úteis | selecionados: %d arquivos, %d úteis novos",
        catalog.height,
        catalog["n_rows"].sum(),
        catalog["n_usable_rows"].sum(),
        catalog["selected"].sum(),
        catalog.filter(pl.col("selected"))["n_new_usable_rows"].sum(),
    )
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada do script.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        Argumentos de linha de comando, by default None.

    Returns
    -------
    int
        Código de saída (0 em sucesso).

    Examples
    --------
    >>> main(["--top-k", "10"])  # doctest: +SKIP
    0
    """
    configure_logging()
    run_ranking(parse_arguments(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
