"""Gera ``prompts/v2.md`` a partir das hipóteses que sobreviveram à validação no holdout.

Lê ``<alvo>_validacao.parquet`` (saída de ``make diag-validate``), mantém só as hipóteses com
``survives == True``, pede ao LLM regras curtas ``condição -> classe`` (1 chamada, com cache em
disco) e grava o v2 (v1 intacto + bloco de regras antes de ``{{TEXTO}}``) e o
``v2.meta.json`` de proveniência.

As regras são propostas por um LLM e DEVEM ser revisadas por uma pessoa: uma hipótese descreve
*onde* há incerteza ou divergência, não *qual* é o rótulo correto. Por isso o fluxo recomendado é
em duas passadas:

1. ``--dry-run`` mostra as hipóteses e as regras propostas, sem gravar nada;
2. edite as regras num arquivo (uma por linha, ``condição -> classe``) e rode com
   ``--rules-file`` para gerar o v2 a partir das regras revisadas, sem chamar o LLM.

Uso
---
    uv run python scripts/generate_prompt_v2.py --dry-run
    uv run python scripts/generate_prompt_v2.py --targets uncertainty
    uv run python scripts/generate_prompt_v2.py --rules-file regras_revisadas.txt --overwrite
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
from config.paths import load_project_paths, resolve_project_path
from diagnostics.prompt_synthesis import parse_rules, synthesize_rules, write_prompt_v2
from diagnostics.settings import DEFAULT_DIAGNOSTICS_CONFIG_FILE, load_diagnostics_settings
from exceptions.data import DataNotFoundError, DataValidationError

logger = logging.getLogger(__name__)

DEFAULT_TARGETS: tuple[str, ...] = ("uncertainty",)
DEFAULT_MAX_RULES = 8
HYPOTHESIS_COLUMN = "hypothesis"
SURVIVES_COLUMN = "survives"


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
    >>> parse_arguments(["--max-rules", "4"]).max_rules
    4
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "-t",
        "--targets",
        nargs="+",
        default=list(DEFAULT_TARGETS),
        help="Alvos cujas hipóteses sobreviventes alimentam o v2 (padrão: uncertainty).",
    )
    parser.add_argument(
        "-i",
        "--validation-dir",
        type=Path,
        help="Pasta com <alvo>_validacao.parquet (padrão: reports/interpretability/<output_dir>).",
    )
    parser.add_argument("-m", "--max-rules", type=int, default=DEFAULT_MAX_RULES)
    parser.add_argument(
        "-r",
        "--rules-file",
        type=Path,
        help="Regras já revisadas (uma por linha, 'condição -> classe'); dispensa o LLM.",
    )
    parser.add_argument("-C", "--config", type=Path, default=DEFAULT_DIAGNOSTICS_CONFIG_FILE)
    parser.add_argument(
        "-o", "--overwrite", action="store_true", help="Sobrescreve um v2 existente."
    )
    parser.add_argument(
        "-d",
        "--dry-run",
        action="store_true",
        help="Mostra hipóteses e regras sem gravar o v2 (ainda chama o LLM, com cache).",
    )
    return parser.parse_args(argv)


def load_surviving_hypotheses(validation_dir: Path, targets: Sequence[str]) -> list[str]:
    """Lê as hipóteses sobreviventes de cada alvo, na ordem dada e sem repetições.

    Parameters
    ----------
    validation_dir : Path
        Pasta com os ``<alvo>_validacao.parquet``.
    targets : Sequence[str]
        Alvos a ler.

    Returns
    -------
    list[str]
        Hipóteses com ``survives == True``, únicas, na ordem em que aparecem.

    Raises
    ------
    DataNotFoundError
        Se o parquet de validação de algum alvo não existir.
    DataValidationError
        Se o parquet não tiver as colunas esperadas.

    Examples
    --------
    >>> load_surviving_hypotheses(Path("reports/interpretability/diagnostics"), ["uncertainty"])
    ... # doctest: +SKIP
    ['menciona rejeição ou desapontamento em relação a alguém ou algo']
    """
    hypotheses: list[str] = []
    for target in targets:
        path = validation_dir / f"{target}_validacao.parquet"
        if not path.is_file():
            raise DataNotFoundError(f"{path} — rode 'make diag-validate TARGET={target}' antes")
        table = pl.read_parquet(path)
        missing = {HYPOTHESIS_COLUMN, SURVIVES_COLUMN} - set(table.columns)
        if missing:
            raise DataValidationError(
                schema_name="ValidationTable", detail=f"{path.name} sem colunas: {sorted(missing)}"
            )
        survivors = table.filter(pl.col(SURVIVES_COLUMN))[HYPOTHESIS_COLUMN].to_list()
        logger.info("Alvo '%s': %d hipótese(s) sobrevivente(s).", target, len(survivors))
        hypotheses.extend(str(item).strip() for item in survivors if str(item).strip())
    return list(dict.fromkeys(hypotheses))


def load_reviewed_rules(rules_file: Path, max_rules: int) -> list[str]:
    """Lê as regras revisadas por humano de um arquivo de texto.

    Parameters
    ----------
    rules_file : Path
        Arquivo com uma regra ``condição -> classe`` por linha.
    max_rules : int
        Máximo de regras a manter.

    Returns
    -------
    list[str]
        Regras normalizadas.

    Raises
    ------
    DataNotFoundError
        Se o arquivo não existir.
    DataValidationError
        Se nenhuma linha estiver no formato ``condição -> classe``.

    Examples
    --------
    >>> load_reviewed_rules(Path("regras.txt"), 8)  # doctest: +SKIP
    ['ironia elogiosa -> negativo']
    """
    if not rules_file.is_file():
        raise DataNotFoundError(str(rules_file))
    rules = parse_rules(rules_file.read_text(encoding="utf-8"), max_rules=max_rules)
    if not rules:
        raise DataValidationError(
            schema_name="PromptV2Rules",
            detail=f"nenhuma linha 'condição -> classe' em {rules_file.name}",
        )
    return rules


def run_generation(arguments: argparse.Namespace) -> Path | None:
    """Gera (ou, em ``--dry-run``, apenas mostra) o ``prompts/v2.md``.

    Parameters
    ----------
    arguments : argparse.Namespace
        Argumentos já interpretados.

    Returns
    -------
    Path | None
        Caminho do v2 gravado; ``None`` em ``--dry-run``.

    Raises
    ------
    DataValidationError
        Se não houver hipótese sobrevivente ou o LLM não devolver regras no formato esperado.

    Examples
    --------
    >>> run_generation(parse_arguments(["--dry-run"]))  # doctest: +SKIP
    """
    settings = load_diagnostics_settings(arguments.config)
    paths = load_project_paths()
    validation_dir = arguments.validation_dir or (
        paths.reports_interpretability_dir / settings.data.output_dir
    )
    hypotheses = load_surviving_hypotheses(validation_dir, arguments.targets)
    if not hypotheses:
        raise DataValidationError(
            schema_name="PromptV2",
            detail=f"nenhuma hipótese sobreviveu à validação para {arguments.targets}",
        )
    print(f"Hipóteses sobreviventes ({len(hypotheses)}):")
    for hypothesis in hypotheses:
        print(f"  - {hypothesis}")

    if arguments.rules_file:
        rules = load_reviewed_rules(arguments.rules_file, arguments.max_rules)
        rules_source = f"revisão humana ({arguments.rules_file.name})"
    else:
        logger.info("Pedindo regras ao modelo '%s'.", settings.llm.interpreter_model)
        rules = synthesize_rules(settings, hypotheses, max_rules=arguments.max_rules)
        rules_source = settings.llm.interpreter_model
    if not rules:
        raise DataValidationError(
            schema_name="PromptV2Rules",
            detail="o LLM não devolveu regras 'condição -> classe'; tente um modelo maior",
        )
    print(f"\nRegras ({len(rules)}), origem: {rules_source}:")
    for rule in rules:
        print(f"  - {rule}")

    if arguments.dry_run:
        print("\n--dry-run: nada foi gravado.")
        return None
    prompts_dir = resolve_project_path(settings.prompts.directory)
    v2_path = write_prompt_v2(
        prompts_dir / settings.prompts.v1,
        prompts_dir / settings.prompts.v2,
        rules,
        hypotheses=hypotheses,
        model=rules_source,
        overwrite=arguments.overwrite,
    )
    print(f"\nv2 gravado em '{v2_path}'. REVISE as regras antes de rodar 'make diag-compare'.")
    return v2_path


def main(argv: Sequence[str] | None = None) -> None:
    """Ponto de entrada do script.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        Argumentos (``None`` usa ``sys.argv``), by default None.

    Examples
    --------
    >>> main(["--dry-run"])  # doctest: +SKIP
    """
    arguments = parse_arguments(argv)
    configure_environment_variables()
    configure_logging()
    run_generation(arguments)


if __name__ == "__main__":
    main()
