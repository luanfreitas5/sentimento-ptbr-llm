"""Testes dos pesos amostrais da amostra híbrida (``evaluation.weighting`` e métricas)."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from statsmodels.stats.inter_rater import fleiss_kappa

from evaluation.label_consensus import (
    build_consensus_frame,
    calculate_multi_rater_agreement,
    calculate_pairwise_agreement,
    summarize_consensus_by_class,
    summarize_consensus_levels,
)
from evaluation.llm_comparison import (
    analyze_by_text_length,
    build_comparison_frame,
    calculate_agreement_summary,
    calculate_class_distribution,
)
from evaluation.reference_agreement import (
    analyze_agreement_by_confidence,
    analyze_agreement_by_confidence_pair,
    calculate_per_class_metrics,
)
from evaluation.weighting import (
    WEIGHT_COLUMN,
    attach_sample_weights,
    build_sample_manifest_path,
    calculate_effective_sample_size,
    calculate_weighted_cohen_kappa,
    calculate_weighted_fleiss_kappa,
    read_sample_weights,
)
from exceptions.data import DataValidationError

_LABELS_A = [
    "positivo",
    "negativo",
    "neutro",
    "positivo",
    "negativo",
    "neutro",
    "positivo",
    "neutro",
]
_LABELS_B = [
    "positivo",
    "negativo",
    "positivo",
    "neutro",
    "negativo",
    "neutro",
    "negativo",
    "neutro",
]
_LABELS_C = [
    "positivo",
    "neutro",
    "neutro",
    "positivo",
    "negativo",
    "neutro",
    "positivo",
    "positivo",
]
_WEIGHTS = [1, 3, 2, 1, 4, 1, 2, 3]


def _base(labels: list[str]) -> pl.DataFrame:
    """Base rotulada sintética com ids ``"0"``, ``"1"``..."""
    n_tweets = len(labels)
    return pl.DataFrame(
        {
            "id": [str(index) for index in range(n_tweets)],
            "text": [f"tweet {index}" for index in range(n_tweets)],
            "text_normalized": [f"tweet numero {index}" for index in range(n_tweets)],
            "sentiment_label": labels,
            "confidence_score": [0.5 + 0.06 * index for index in range(n_tweets)],
        }
    )


def _weighted(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(pl.Series(WEIGHT_COLUMN, _WEIGHTS, dtype=pl.Float64))


def _replicated(frame: pl.DataFrame) -> pl.DataFrame:
    """Repete cada linha ``peso`` vezes: ponderar por inteiros equivale a replicar a linha."""
    return pl.concat([frame.slice(i, 1) for i, w in enumerate(_WEIGHTS) for _ in range(w)])


@pytest.fixture
def comparison_frame() -> pl.DataFrame:
    return build_comparison_frame(_base(_LABELS_A), _base(_LABELS_B))


class TestWeightingHelpers:
    """Funções auxiliares de ponderação."""

    def test_effective_sample_size_is_n_for_equal_weights_and_smaller_otherwise(self) -> None:
        assert calculate_effective_sample_size(np.ones(10)) == pytest.approx(10)
        assert calculate_effective_sample_size(np.array([1.0, 1.0, 10.0])) < 3

    def test_weighted_fleiss_matches_statsmodels_without_weights(self) -> None:
        votes = np.array([[3, 0, 0], [0, 2, 1], [1, 1, 1], [0, 3, 0], [2, 1, 0]])
        assert calculate_weighted_fleiss_kappa(votes, None) == pytest.approx(
            fleiss_kappa(votes, method="fleiss")
        )
        assert calculate_weighted_fleiss_kappa(votes, np.full(5, 2.5)) == pytest.approx(
            fleiss_kappa(votes, method="fleiss")
        )

    def test_weighted_kappa_equals_kappa_of_replicated_rows(self) -> None:
        a, b = np.array(_LABELS_A), np.array(_LABELS_B)
        replicated_a, replicated_b = np.repeat(a, _WEIGHTS), np.repeat(b, _WEIGHTS)
        assert calculate_weighted_cohen_kappa(a, b, np.array(_WEIGHTS, dtype=float)) == (
            pytest.approx(calculate_weighted_cohen_kappa(replicated_a, replicated_b, None))
        )

    def test_attach_sample_weights_is_a_noop_without_weights(self) -> None:
        frame = pl.DataFrame({"id": ["1"]})
        assert attach_sample_weights(frame, None).equals(frame)

    def test_attach_sample_weights_rejects_a_stale_manifest(self) -> None:
        frame = pl.DataFrame({"id": ["1", "2"]})
        manifest = pl.DataFrame({"id": ["1"], WEIGHT_COLUMN: [2.0]})
        with pytest.raises(DataValidationError, match="sem peso amostral"):
            attach_sample_weights(frame, manifest)

    def test_read_sample_weights_roundtrip_and_missing_manifest(self, tmp_path: Path) -> None:
        gold_path = tmp_path / "gold_x.parquet"
        assert read_sample_weights(gold_path) is None
        pl.DataFrame(
            {"id": ["1", "2"], "sampling_part": ["random", "stratified"], "stratum": ["a", "b"]}
            | {WEIGHT_COLUMN: [1.0, 5.0]}
        ).write_csv(build_sample_manifest_path(gold_path))
        weights = read_sample_weights(gold_path)
        assert weights is not None
        assert weights[WEIGHT_COLUMN].to_list() == [1.0, 5.0]


class TestWeightedComparison:
    """As métricas de ``comparative_evaluation`` com ``sample_weight``."""

    def test_agreement_rate_and_kappa_equal_those_of_replicated_rows(
        self, comparison_frame: pl.DataFrame
    ) -> None:
        weighted = calculate_agreement_summary(_weighted(comparison_frame), n_bootstrap=20)
        replicated = calculate_agreement_summary(_replicated(comparison_frame), n_bootstrap=20)
        for key in ("agreement_rate", "divergence_rate", "cohen_kappa", "opposite_polarity_rate"):
            assert weighted[key] == pytest.approx(replicated[key])
        assert weighted["weighted_kappa_quadratic"] == pytest.approx(
            replicated["weighted_kappa_quadratic"]
        )

    def test_weights_change_the_estimate_and_are_reported(
        self, comparison_frame: pl.DataFrame
    ) -> None:
        plain = calculate_agreement_summary(comparison_frame, n_bootstrap=20)
        weighted = calculate_agreement_summary(_weighted(comparison_frame), n_bootstrap=20)
        assert plain["weighting"]["weighted"] is False
        assert weighted["weighting"]["weighted"] is True
        assert weighted["weighting"]["effective_sample_size"] < comparison_frame.height
        assert weighted["agreement_rate"] != pytest.approx(plain["agreement_rate"])
        assert weighted["n_tweets"] == comparison_frame.height  # contagem da amostra, sem peso

    def test_class_distribution_is_weighted_but_counts_are_not(
        self, comparison_frame: pl.DataFrame
    ) -> None:
        table = calculate_class_distribution(_weighted(comparison_frame))
        replicated = calculate_class_distribution(_replicated(comparison_frame))
        assert table["proportion"].to_list() == pytest.approx(replicated["proportion"].to_list())
        assert table["count"].sum() == 2 * comparison_frame.height

    def test_per_class_metrics_equal_those_of_replicated_rows(
        self, comparison_frame: pl.DataFrame
    ) -> None:
        weighted = calculate_per_class_metrics(_weighted(comparison_frame), n_bootstrap=20)
        replicated = calculate_per_class_metrics(_replicated(comparison_frame), n_bootstrap=20)
        for column in ("precision", "recall", "f1"):
            assert weighted[column].to_list() == pytest.approx(replicated[column].to_list())
        assert weighted["support"].to_list() != replicated["support"].to_list()

    def test_confidence_and_length_slices_use_weighted_rates(
        self, comparison_frame: pl.DataFrame
    ) -> None:
        weighted = _weighted(comparison_frame)
        by_confidence = analyze_agreement_by_confidence(weighted, band_edges=(0.0, 0.8, 1.0))
        replicated = analyze_agreement_by_confidence(
            _replicated(comparison_frame), band_edges=(0.0, 0.8, 1.0)
        )
        assert by_confidence["agreement_rate"].to_list() == pytest.approx(
            replicated["agreement_rate"].to_list()
        )
        pair = analyze_agreement_by_confidence_pair(weighted, band_edges=(0.0, 0.8, 1.0))
        assert pair["agreement_rate"].is_between(0, 1).all()
        assert analyze_by_text_length(weighted, n_bins=2)["agreement_rate"].is_between(0, 1).all()

    def test_unweighted_frame_keeps_previous_behavior(self, comparison_frame: pl.DataFrame) -> None:
        summary = calculate_agreement_summary(comparison_frame, n_bootstrap=20)
        n_agree = int((comparison_frame["agree"]).sum())
        assert summary["agreement_rate"] == pytest.approx(n_agree / comparison_frame.height)


class TestWeightedConsensus:
    """As métricas de ``label_consensus`` com ``sample_weight``."""

    @staticmethod
    def _sources() -> dict[str, pl.DataFrame]:
        return {"a": _base(_LABELS_A), "b": _base(_LABELS_B), "c": _base(_LABELS_C)}

    @staticmethod
    def _weights() -> pl.DataFrame:
        return pl.DataFrame({"id": [str(i) for i in range(8)], WEIGHT_COLUMN: _WEIGHTS}).cast(
            {WEIGHT_COLUMN: pl.Float64}
        )

    def test_frame_gets_the_weight_column(self) -> None:
        frame = build_consensus_frame(self._sources(), self._weights())
        assert frame[WEIGHT_COLUMN].sum() == sum(_WEIGHTS)

    def test_levels_proportions_equal_those_of_replicated_rows(self) -> None:
        weighted = build_consensus_frame(self._sources(), self._weights())
        replicated_sources = {
            name: pl.concat([base.slice(i, 1) for i, w in enumerate(_WEIGHTS) for _ in range(w)])
            for name, base in self._sources().items()
        }
        replicated = build_consensus_frame(
            {
                name: base.with_columns(pl.Series("id", [str(i) for i in range(base.height)]))
                for name, base in replicated_sources.items()
            }
        )
        assert summarize_consensus_levels(weighted)["proportion"].to_list() == pytest.approx(
            summarize_consensus_levels(replicated)["proportion"].to_list()
        )
        by_class = summarize_consensus_by_class(weighted)
        assert by_class["unanimity_rate"].drop_nulls().is_between(0, 1).all()

    def test_pairwise_and_fleiss_are_weighted_and_report_effective_n(self) -> None:
        weighted = build_consensus_frame(self._sources(), self._weights())
        plain = build_consensus_frame(self._sources())
        names = ["a", "b", "c"]
        weighted_pairs = calculate_pairwise_agreement(weighted, names, n_bootstrap=20)
        plain_pairs = calculate_pairwise_agreement(plain, names, n_bootstrap=20)
        assert weighted_pairs["agreement_rate"].to_list() != plain_pairs["agreement_rate"].to_list()
        multi = calculate_multi_rater_agreement(weighted, names, n_bootstrap=20)
        assert multi["weighting"]["weighted"] is True
        assert multi["weighting"]["effective_sample_size"] < 8
        assert calculate_multi_rater_agreement(plain, names, n_bootstrap=20)["weighting"] == {
            "weighted": False,
            "effective_sample_size": 8.0,
        }
