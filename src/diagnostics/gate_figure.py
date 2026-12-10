"""Figura-resumo do gate de sanidade do HypotheSAEs (todos os pares modelo × gold).

O gate de cada alvo é gravado em ``resumo_hipoteses_<alvo>.txt`` dentro de
``reports/interpretability/diagnostics/comparativo_<modelo>_vs_<gold>/`` (ver
:func:`diagnostics.summary.format_hypotheses_summary`). Este módulo lê esses resumos, monta uma
tabela (uma linha por modelo, gold e alvo) e a desenha com
:func:`visualization.gate.plot_sanity_gate_summary`.

Uso::

    PYTHONPATH=src python -m diagnostics.gate_figure
"""

import argparse
import logging
import re
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from config.environment import configure_environment_variables
from config.logging import configure_logging
from config.paths import ProjectPaths, load_project_paths
from exceptions.data import DataNotFoundError, DataValidationError
from labeling.extra_sources import load_extra_display_names
from labeling.model_names import load_source_model_names
from visualization.gate import plot_sanity_gate_summary
from visualization.theme import apply_project_theme, save_figure

logger = logging.getLogger(__name__)

DIAGNOSTICS_DIR_NAME = "diagnostics"
FIGURE_NAME = "gate_hipoteses"
_PAIR_DIRECTORY = re.compile(r"^comparativo_(?P<model>.+)_vs_(?P<gold>.+)$")
_SUMMARY_FILE = re.compile(r"^resumo_hipoteses_(?P<target>\w+)\.txt$")
_GATE_LINE = re.compile(
    r"métrica=(?P<metric>\w+) holdout=(?P<score>\S+) IC=\[(?P<lower>\S+); (?P<upper>\S+)\] "
    r"p_perm=(?P<pvalue>\S+) n_descoberta=(?P<n_train>\d+) n_holdout=(?P<n_holdout>\d+)"
)
_APPROVED_MARKER = "Gate de sanidade: APROVADO"


def parse_gate_summary(text: str) -> dict[str, float | int | str | bool]:
    """Extrai a decisão e as métricas do gate de um ``resumo_hipoteses_<alvo>.txt``.

    Parameters
    ----------
    text : str
        Conteúdo do arquivo de resumo.

    Returns
    -------
    dict[str, float | int | str | bool]
        ``metric``, ``holdout_score``, ``ci_lower``, ``ci_upper``, ``permutation_pvalue``,
        ``n_train``, ``n_holdout`` e ``approved``.

    Raises
    ------
    DataValidationError
        Se a linha de métricas do gate não for encontrada.

    Examples
    --------
    >>> parse_gate_summary(
    ...     "Gate de sanidade: APROVADO — ok\\n  métrica=roc_auc holdout=0.6 "
    ...     "IC=[0.5; 0.7] p_perm=0.001 n_descoberta=10 n_holdout=5"
    ... )["approved"]
    True
    """
    match = _GATE_LINE.search(text)
    if match is None:
        raise DataValidationError("resumo do gate", "linha de métricas não encontrada")
    return {
        "metric": match["metric"],
        "holdout_score": float(match["score"]),
        "ci_lower": float(match["lower"]),
        "ci_upper": float(match["upper"]),
        "permutation_pvalue": float(match["pvalue"]),
        "n_train": int(match["n_train"]),
        "n_holdout": int(match["n_holdout"]),
        "approved": _APPROVED_MARKER in text,
    }


def read_gate_summaries(diagnostics_dir: Path, golds: Sequence[str]) -> pl.DataFrame:
    """Lê o gate de todos os pares ``comparativo_<modelo>_vs_<gold>`` dos *gold sets* dados.

    Parameters
    ----------
    diagnostics_dir : Path
        Pasta ``reports/interpretability/diagnostics``.
    golds : Sequence[str]
        Nomes de exibição dos *gold sets* (ex.: ``GPT-6``); pares com outro sufixo (comparações
        entre modelos do Hugging Face) são ignorados.

    Returns
    -------
    pl.DataFrame
        Uma linha por (modelo, gold, alvo), com as colunas de :func:`parse_gate_summary` mais
        ``model``, ``gold`` e ``target``.

    Raises
    ------
    DataNotFoundError
        Se a pasta não existir ou não tiver nenhum resumo dos *gold sets*.

    Examples
    --------
    >>> read_gate_summaries(
    ...     Path("reports/interpretability/diagnostics"), ["GPT-6"]
    ... )  # doctest: +SKIP
    """
    if not diagnostics_dir.is_dir():
        raise DataNotFoundError(str(diagnostics_dir))
    rows: list[dict[str, float | int | str | bool]] = []
    for pair_dir in sorted(diagnostics_dir.iterdir()):
        pair = _PAIR_DIRECTORY.match(pair_dir.name)
        if pair is None or pair["gold"] not in golds or not pair_dir.is_dir():
            continue
        for summary_file in sorted(pair_dir.glob("resumo_hipoteses_*.txt")):
            target = _SUMMARY_FILE.match(summary_file.name)
            if target is None:
                continue
            gate = parse_gate_summary(summary_file.read_text(encoding="utf-8"))
            rows.append(
                {"model": pair["model"]}
                | {"gold": pair["gold"]}
                | {"target": target["target"]}
                | gate
            )
    if not rows:
        raise DataNotFoundError(f"resumos do gate em {diagnostics_dir}")
    return pl.DataFrame(rows)


def run_gate_figure(paths: ProjectPaths) -> tuple[Path, Path]:
    """Lê os resumos do gate e grava ``gate_hipoteses`` (PNG 300 dpi + SVG).

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos do projeto.

    Returns
    -------
    tuple[Path, Path]
        Caminhos do PNG e do SVG.

    Raises
    ------
    DataNotFoundError
        Se não houver resumos do gate (rode antes ``make diag-hypotheses``).

    Examples
    --------
    >>> run_gate_figure(load_project_paths())  # doctest: +SKIP
    """
    names = {**load_source_model_names(), **load_extra_display_names(paths)}
    golds = [names["gold_openai"], names["gold_unb"]]
    gate = read_gate_summaries(paths.reports_interpretability_dir / DIAGNOSTICS_DIR_NAME, golds)
    present = set(gate["model"].to_list())
    models = [name for name in names.values() if name in present]
    apply_project_theme()
    figure = plot_sanity_gate_summary(gate, models, golds)
    saved = save_figure(figure, FIGURE_NAME, directory=paths.reports_figures_dir / "diagnostico")
    approved = int(gate["approved"].sum())
    logger.info(
        "Figura do gate gravada em %s (%d de %d alvos aprovados).", saved[0], approved, gate.height
    )
    return saved


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada da CLI.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        Argumentos (``None`` usa ``sys.argv``), by default None.

    Returns
    -------
    int
        Código de saída (0 = sucesso).

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    0
    """
    argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None).parse_args(
        argv
    )
    configure_environment_variables()
    configure_logging()
    run_gate_figure(load_project_paths())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
