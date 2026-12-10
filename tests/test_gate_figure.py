"""Testes da figura-resumo do gate de sanidade (``diagnostics.gate_figure``)."""

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import pytest

from diagnostics.gate_figure import parse_gate_summary, read_gate_summaries
from exceptions.data import DataNotFoundError, DataValidationError, EmptyDatasetError
from visualization.gate import plot_sanity_gate_summary

_SUMMARY = (
    "RESUMO das hipóteses do alvo '{target}'\n"
    "Gate de sanidade: {status} — motivo\n"
    "  métrica={metric} holdout={score} IC=[{lower}; {upper}] p_perm=0.000999 "
    "n_descoberta=1354 n_holdout=387\n"
)


def _write_summary(
    root: Path, pair: str, target: str, *, status: str = "APROVADO", score: float = 0.68
) -> None:
    folder = root / f"comparativo_{pair}"
    folder.mkdir(parents=True, exist_ok=True)
    metric = "roc_auc" if target == "disagreement" else "spearman"
    (folder / f"resumo_hipoteses_{target}.txt").write_text(
        _SUMMARY.format(
            target=target,
            status=status,
            metric=metric,
            score=score,
            lower=score - 0.05,
            upper=score + 0.05,
        ),
        encoding="utf-8",
    )


class TestParseGateSummary:
    """Testes de :func:`diagnostics.gate_figure.parse_gate_summary`."""

    def test_extracts_metrics_and_decision(self) -> None:
        """Lê métrica, IC, tamanhos e a aprovação."""
        text = _SUMMARY.format(
            target="disagreement",
            status="APROVADO",
            metric="roc_auc",
            score="0.6796",
            lower="0.6223",
            upper="0.7362",
        )
        result = parse_gate_summary(text)
        assert result["holdout_score"] == pytest.approx(0.6796)
        assert (result["ci_lower"], result["ci_upper"]) == (0.6223, 0.7362)
        assert result["n_holdout"] == 387
        assert result["approved"] is True

    def test_flags_rejected_gate(self) -> None:
        """Um gate reprovado é marcado como não aprovado."""
        text = _SUMMARY.format(
            target="uncertainty",
            status="REPROVADO",
            metric="spearman",
            score="-0.02",
            lower="-0.1",
            upper="0.06",
        )
        assert parse_gate_summary(text)["approved"] is False

    def test_raises_without_gate_line(self) -> None:
        """Texto sem a linha de métricas levanta :class:`DataValidationError`."""
        with pytest.raises(DataValidationError):
            parse_gate_summary("conteúdo qualquer")


class TestReadGateSummaries:
    """Testes de :func:`diagnostics.gate_figure.read_gate_summaries`."""

    def test_reads_only_gold_pairs(self, tmp_path: Path) -> None:
        """Pares entre modelos do HF (sufixo não-gold) são ignorados."""
        for target in ("disagreement", "uncertainty"):
            _write_summary(tmp_path, "XLM-R_vs_GPT-6", target)
            _write_summary(tmp_path, "XLM-R_vs_BERTweet-pt", target)
        result = read_gate_summaries(tmp_path, ["GPT-6", "UnB-Llama"])
        assert result.height == 2
        assert set(result["gold"]) == {"GPT-6"}
        assert set(result["target"]) == {"disagreement", "uncertainty"}

    def test_raises_when_directory_is_missing(self, tmp_path: Path) -> None:
        """Pasta inexistente levanta :class:`DataNotFoundError`."""
        with pytest.raises(DataNotFoundError):
            read_gate_summaries(tmp_path / "ausente", ["GPT-6"])

    def test_raises_when_no_summary_matches(self, tmp_path: Path) -> None:
        """Sem resumos dos gold sets, levanta :class:`DataNotFoundError`."""
        _write_summary(tmp_path, "XLM-R_vs_BERTweet-pt", "disagreement")
        with pytest.raises(DataNotFoundError):
            read_gate_summaries(tmp_path, ["GPT-6"])


class TestPlotSanityGateSummary:
    """Testes de :func:`visualization.gate.plot_sanity_gate_summary`."""

    @staticmethod
    def _gate() -> pl.DataFrame:
        rows = [
            {
                "model": model,
                "gold": gold,
                "target": target,
                "holdout_score": 0.6,
                "ci_lower": 0.55,
                "ci_upper": 0.65,
            }
            for model in ("XLM-R", "BERTweet-pt")
            for gold in ("GPT-6", "UnB-Llama")
            for target in ("disagreement", "uncertainty")
        ]
        return pl.DataFrame(rows)

    def test_draws_two_panels(self) -> None:
        """A figura tem um painel por alvo."""
        figure = plot_sanity_gate_summary(
            self._gate(), ["XLM-R", "BERTweet-pt"], ["GPT-6", "UnB-Llama"]
        )
        assert len(figure.axes) == 2
        plt.close(figure)

    def test_raises_on_empty_input(self) -> None:
        """Tabela vazia levanta :class:`EmptyDatasetError`."""
        with pytest.raises(EmptyDatasetError):
            plot_sanity_gate_summary(self._gate().clear(), ["XLM-R"], ["GPT-6"])

    def test_raises_on_missing_columns(self) -> None:
        """Tabela sem colunas obrigatórias levanta :class:`DataValidationError`."""
        with pytest.raises(DataValidationError):
            plot_sanity_gate_summary(self._gate().drop("ci_upper"), ["XLM-R"], ["GPT-6"])
