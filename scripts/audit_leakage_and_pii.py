"""Audita vazamento de autores/duplicatas no split e dados pessoais nas saídas.

Somente leitura. Não imprime nem grava texto de tweet nem identificador de autor: só
contagens e proporções.

1. **Vazamento do split atual** (``data/gold/{treino,validacao,teste}.parquet``): fração
   dos tweets de cada partição cujo autor também está em outra e fração de textos
   duplicados entre partições. Usa a tabela de pseudônimos de ``data/silver`` se existir;
   caso contrário, pseudonimiza em memória com uma chave descartável (nada é gravado).
2. **Dados pessoais nas saídas** (``reports/`` e ``data/silver``/``data/gold``): quantos
   registros contêm @menção, URL, e-mail, CPF válido ou telefone, por arquivo.

Saída: ``reports/statistics/auditoria_vazamento_atual.json`` e
``reports/statistics/auditoria_dados_pessoais.json``.

Uso
---
    PYTHONPATH=src python scripts/audit_leakage_and_pii.py
    PYTHONPATH=src python scripts/audit_leakage_and_pii.py --skip-pii
"""

import argparse
import logging
import secrets
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config.logging import configure_logging
from config.paths import ProjectPaths, load_project_paths
from data.authors import (
    AUTHOR_KEY_COLUMN,
    AUTHOR_KEYS_FILE_NAME,
    build_author_key_table,
    load_author_key_table,
)
from data.leakage import audit_split_leakage
from io_utils.csv import read_csv
from io_utils.json import write_json
from io_utils.parquet import read_parquet
from utils.privacy import count_personal_data

logger = logging.getLogger(__name__)

RAW_CSV_NAME = "tweets_data.csv"
CSV_SEPARATOR = ";"
TEXT_COLUMNS: tuple[str, ...] = ("text", "text_normalized", "texto", "texto_normalizado")
REPORT_SUFFIXES: frozenset[str] = frozenset({".csv", ".md", ".json", ".txt", ".html"})
EXCLUDED_REPORT_PREFIX = "auditoria_"


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Interpreta os argumentos de linha de comando.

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
    >>> parse_arguments(["--skip-pii"]).skip_pii
    True
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "-l", "--skip-leakage", action="store_true", help="Dispensa a auditoria do split."
    )
    parser.add_argument(
        "-p", "--skip-pii", action="store_true", help="Dispensa a auditoria de dados pessoais."
    )
    return parser.parse_args(argv)


def load_split_with_authors(paths: ProjectPaths) -> tuple[pl.DataFrame, str]:
    """Junta treino/validação/teste atuais com o pseudônimo do autor de cada tweet.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos do projeto.

    Returns
    -------
    tuple[pl.DataFrame, str]
        Colunas ``text``, ``split`` e ``author_key``; e a origem dos pseudônimos
        (``"tabela_silver"`` ou ``"memoria_chave_descartavel"``).

    Raises
    ------
    FileNotFoundError
        Se o CSV bronze for necessário e não existir.

    Examples
    --------
    >>> load_split_with_authors(load_project_paths())  # doctest: +SKIP
    """
    split = pl.concat(
        [
            read_parquet(path).select("id", "text", "split")
            for path in (
                paths.training_corpus_file,
                paths.validation_corpus_file,
                paths.test_corpus_file,
            )
        ]
    )
    if (paths.data_silver_dir / AUTHOR_KEYS_FILE_NAME).is_file():
        authors = load_author_key_table(paths.data_silver_dir)
        origin = "tabela_silver"
    else:
        csv_path = paths.data_bronze_dir / RAW_CSV_NAME
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        authors = build_author_key_table(
            read_csv(csv_path, separator=CSV_SEPARATOR), key=secrets.token_hex(32)
        )
        origin = "memoria_chave_descartavel"
    return split.join(authors, on="id", how="left"), origin


def audit_current_split(paths: ProjectPaths) -> Path:
    """Mede o vazamento do split atual e grava o relatório (só proporções).

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos do projeto.

    Returns
    -------
    Path
        Caminho do JSON gravado.

    Examples
    --------
    >>> audit_current_split(load_project_paths())  # doctest: +SKIP
    """
    frame, origin = load_split_with_authors(paths)
    report = {
        "author_source": origin,
        "n_rows": frame.height,
        "n_authors": frame[AUTHOR_KEY_COLUMN].n_unique(),
        "pairs": audit_split_leakage(frame, text_column="text", group_column=AUTHOR_KEY_COLUMN),
    }
    output = paths.reports_statistics_dir / "auditoria_vazamento_atual.json"
    write_json(report, output)
    return output


def _audit_text_file(path: Path) -> dict[str, int]:
    """Conta, por categoria, as linhas de um arquivo de texto com dados pessoais."""
    with path.open(encoding="utf-8", errors="replace") as handle:
        return count_personal_data(line for line in handle)


def _audit_parquet_file(path: Path) -> dict[str, int]:
    """Conta, por categoria, os registros das colunas de texto de um Parquet."""
    frame = read_parquet(path)
    columns = [column for column in TEXT_COLUMNS if column in frame.columns]
    totals: dict[str, int] = {}
    for column in columns:
        counts = count_personal_data(value for value in frame[column].to_list() if value)
        for category, value in counts.items():
            totals[f"{column}:{category}"] = value
    return totals


def audit_personal_data(paths: ProjectPaths) -> Path:
    """Procura dados pessoais em ``reports/`` e nas camadas silver/gold e grava as contagens.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos do projeto.

    Returns
    -------
    Path
        Caminho do JSON gravado, com ``arquivo -> categoria -> contagem`` (sem conteúdo).

    Examples
    --------
    >>> audit_personal_data(load_project_paths())  # doctest: +SKIP
    """
    findings: dict[str, Any] = {}
    reports_root = paths.reports_statistics_dir.parent
    for path in sorted(reports_root.rglob("*")):
        if (
            path.is_file()
            and path.suffix in REPORT_SUFFIXES
            and not path.name.startswith(EXCLUDED_REPORT_PREFIX)
        ):
            counts = _audit_text_file(path)
            if any(counts[category] for category in counts if category != "total"):
                findings[str(path.relative_to(ROOT))] = counts
    for directory in (paths.data_silver_dir, paths.data_gold_dir):
        for path in sorted(directory.glob("*.parquet")):
            counts = _audit_parquet_file(path)
            if any(value for key, value in counts.items() if not key.endswith(":total")):
                findings[str(path.relative_to(ROOT))] = counts
    output = paths.reports_statistics_dir / "auditoria_dados_pessoais.json"
    write_json({"files_with_personal_data": findings, "n_files": len(findings)}, output)
    return output


def run_audit(argv: Sequence[str] | None = None) -> None:
    """Executa as auditorias escolhidas.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        Argumentos de linha de comando, by default None.

    Examples
    --------
    >>> run_audit(["--skip-pii"])  # doctest: +SKIP
    """
    args = parse_arguments(argv)
    configure_logging()
    paths = load_project_paths()
    if not args.skip_leakage:
        logger.info("Relatório de vazamento: %s", audit_current_split(paths))
    if not args.skip_pii:
        logger.info("Relatório de dados pessoais: %s", audit_personal_data(paths))


if __name__ == "__main__":
    run_audit()
