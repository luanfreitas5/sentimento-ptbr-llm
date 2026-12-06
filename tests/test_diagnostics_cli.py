"""Testes dos parsers de linha de comando de comparison, reconstruction e human_validation."""

from pathlib import Path

import pytest

from constants.labels import GOLD_SOURCE_NAMES
from diagnostics import comparison, human_validation, reconstruction


class TestComparisonParseArguments:
    """Opções curtas e longas de ``diagnostics.comparison``."""

    def test_short_and_long_options_are_equivalent(self) -> None:
        gold = GOLD_SOURCE_NAMES[0]
        short = comparison.parse_arguments(["-g", gold, "-m", "a", "b", "-c", "x.yaml", "-d", "-n"])
        long = comparison.parse_arguments(
            ["--gold", gold, "--models", "a", "b", "--config", "x.yaml", "--dry-run", "--no-mlflow"]
        )
        assert short == long
        assert short.models == ["a", "b"]
        assert short.config == Path("x.yaml")
        assert short.dry_run is True
        assert short.no_mlflow is True

    def test_gold_is_required(self) -> None:
        with pytest.raises(SystemExit):
            comparison.parse_arguments([])

    def test_invalid_gold_is_rejected(self) -> None:
        with pytest.raises(SystemExit):
            comparison.parse_arguments(["-g", "inexistente"])


class TestReconstructionParseArguments:
    """Opções curtas e longas de ``diagnostics.reconstruction``."""

    def test_short_and_long_options_are_equivalent(self) -> None:
        short = reconstruction.parse_arguments(["-c", "x.yaml", "-u", "50", "-s", "7"])
        long = reconstruction.parse_arguments(
            ["--config", "x.yaml", "--umap-sample", "50", "--seed", "7"]
        )
        assert short == long
        assert short.umap_sample == 50
        assert short.seed == 7

    def test_defaults(self) -> None:
        assert reconstruction.parse_arguments([]).umap_sample == 10000


class TestHumanValidationParseArguments:
    """Opções curtas e longas de ``diagnostics.human_validation``."""

    def test_short_and_long_options_are_equivalent(self) -> None:
        short = human_validation.parse_arguments(
            ["evaluate", "-n", "10", "-c", "a.csv", "-b", "20", "-s", "3"]
        )
        long = human_validation.parse_arguments(
            [
                "evaluate",
                "--sample-size",
                "10",
                "--csv",
                "a.csv",
                "--n-bootstrap",
                "20",
                "--seed",
                "3",
            ]
        )
        assert short == long
        assert short.csv == Path("a.csv")

    def test_invalid_action_is_rejected(self) -> None:
        with pytest.raises(SystemExit):
            human_validation.parse_arguments(["inexistente"])
