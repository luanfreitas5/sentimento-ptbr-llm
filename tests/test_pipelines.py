"""Testes dos pipelines de orquestração ponta a ponta (``src/pipelines``).

Cada estágio é testado isoladamente, com dublês (dublês de teste/fakes)
substituindo dependências pesadas ou externas (rede, LLM local, PyTorch),
para que os testes permaneçam rápidos e determinísticos (ver CLAUDE.md,
"Testing").
"""

from collections.abc import Sequence
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

from config.paths import ProjectPaths
from data.authors import write_author_key_table
from data.bronze_catalog import (
    BronzeSelectionCriteria,
    build_bronze_catalog,
    rank_bronze_files,
    write_bronze_catalog,
)
from data.loader import read_dataset_file
from data.writer import write_dataset, write_labeled_corpus
from exceptions.configuration import InvalidConfigurationError
from exceptions.data import DataNotFoundError, DataValidationError, EmptyDatasetError
from exceptions.pipeline import (
    IncompleteLabelingError,
    PipelineStageError,
    UnknownPipelineStageError,
)
from io_utils.json import read_json, write_json
from labeling.model_names import load_source_file_names, load_source_model_names
from pipelines import hypothesaes_analysis, training_deep_learning, workflow
from pipelines.comparative_evaluation import (
    MAX_MODEL_SLUG_LENGTH,
    build_comparison_subdir,
    run_comparative_evaluation_stage,
)
from pipelines.features import LEAKAGE_AUDIT_FILE_NAME, run_features_stage
from pipelines.hypothesaes_analysis import run_hypothesaes_analysis_stage
from pipelines.ingestion import run_ingestion_stage
from pipelines.label_consensus import run_label_consensus_stage
from pipelines.labeling import LabelingSource, run_labeling_stage
from pipelines.preprocessing import run_preprocessing_stage
from pipelines.training_classical import run_training_classical_stage
from pipelines.training_deep_learning import run_training_deep_learning_stage
from pipelines.workflow import run_full_workflow, run_pipeline_stage
from utils.hashing import shorten_name


@pytest.fixture
def pipeline_paths(tmp_path: Path) -> ProjectPaths:
    """Constrói um :class:`ProjectPaths` isolado em diretório temporário,
    para testes de pipeline."""
    return ProjectPaths(
        data_bronze_dir=tmp_path / "data" / "bronze",
        data_external_dir=tmp_path / "data" / "bronze" / "external",
        data_silver_dir=tmp_path / "data" / "silver",
        data_gold_dir=tmp_path / "data" / "gold",
        raw_tweets_file=tmp_path / "data" / "bronze" / "tweets.parquet",
        normalized_corpus_file=tmp_path / "data" / "silver" / "normalizado.parquet",
        labeled_corpus_file=tmp_path / "data" / "gold" / "rotulado.parquet",
        huggingface_labeled_file=tmp_path / "data" / "gold" / "tweets_hf.parquet",
        huggingface_secondary_file=tmp_path / "data" / "gold" / "tweets_hf_secondary.parquet",
        gold_openai_file=tmp_path / "data" / "gold" / "gold_openai.parquet",
        gold_unb_file=tmp_path / "data" / "gold" / "gold_unb.parquet",
        labeling_checkpoints_dir=tmp_path / "data" / "silver" / "checkpoints",
        training_corpus_file=tmp_path / "data" / "gold" / "treino.parquet",
        validation_corpus_file=tmp_path / "data" / "gold" / "validacao.parquet",
        test_corpus_file=tmp_path / "data" / "gold" / "teste.parquet",
        models_checkpoints_dir=tmp_path / "models" / "checkpoints",
        models_artifacts_dir=tmp_path / "models" / "artifacts",
        models_registry_dir=tmp_path / "models" / "registry",
        mlflow_tracking_dir=tmp_path / "mlruns",
        logs_dir=tmp_path / "logs",
        reports_figures_dir=tmp_path / "reports" / "figures",
        reports_tables_dir=tmp_path / "reports" / "tables",
        reports_metrics_dir=tmp_path / "reports" / "metrics",
        reports_statistics_dir=tmp_path / "reports" / "statistics",
        reports_ablation_dir=tmp_path / "reports" / "ablation",
        reports_interpretability_dir=tmp_path / "reports" / "interpretability",
        reports_model_cards_dir=tmp_path / "reports" / "model_cards",
        reports_datasheets_dir=tmp_path / "reports" / "datasheets",
        docs_root_dir=tmp_path / "docs",
        docs_guides_dir=tmp_path / "docs" / "guides",
        docs_assets_dir=tmp_path / "docs" / "assets",
    )


def _fake_scrape_func(query: str) -> list[dict[str, str]]:
    """Dublê de coleta: retorna um único tweet sintético por consulta."""
    return [
        {
            "id": f"{query}-1",
            "text": f"tweet de teste sobre {query}",
            "data_source": "scraping",
            "data_collected": "2026-01-01",
        }
    ]


class TestRunIngestionStage:
    """Testes de :func:`pipelines.ingestion.run_ingestion_stage`."""

    def test_collects_tweets_and_builds_catalog(self, pipeline_paths: ProjectPaths) -> None:
        """Deve gravar o corpus bruto e montar o catálogo."""
        raw_tweets_path = run_ingestion_stage(
            pipeline_paths,
            scrape_func=_fake_scrape_func,
            queries=["python", "django"],
            max_workers=1,
        )

        assert raw_tweets_path == pipeline_paths.raw_tweets_file
        assert raw_tweets_path.is_file()
        assert (pipeline_paths.data_bronze_dir / "catalog.json").is_file()

        collected = read_dataset_file(raw_tweets_path)
        assert collected.height == 2

    def test_raises_when_no_tweets_collected(self, pipeline_paths: ProjectPaths) -> None:
        """Deve propagar ``EmptyDatasetError`` quando nenhuma consulta retorna tweets."""
        with pytest.raises(EmptyDatasetError):
            run_ingestion_stage(pipeline_paths, scrape_func=lambda query: [], queries=["python"])


class TestRunPreprocessingStage:
    """Testes de :func:`pipelines.preprocessing.run_preprocessing_stage`."""

    def test_loads_raw_batch_and_writes_normalized_corpus(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Deve carregar o lote bruto de data/bronze/ e gravar o corpus normalizado."""
        raw_batch = pl.DataFrame(
            {
                "tweet_id": ["1", "2"],
                "user_id": ["u1", "u1"],
                "text": ["RT @a: muito bom!! 😍", "RT @b: péssimo produto"],
                "created_at": [datetime(2026, 1, 1), datetime(2026, 1, 1)],
                "language": ["pt", "pt"],
                "is_reply": [False, False],
                "is_retweet": [False, False],
                "like_count": [0, 0],
                "reply_count": [0, 0],
                "retweet_count": [0, 0],
                "quote_count": [0, 0],
                "source_query": ["teste", "teste"],
                "source_group": ["teste", "teste"],
            }
        )
        write_dataset(raw_batch, pipeline_paths.data_bronze_dir / "usuario_teste.parquet")

        normalized_path = run_preprocessing_stage(
            pipeline_paths, show_progress=False, apply_inclusion_filters=False
        )

        assert normalized_path == pipeline_paths.normalized_corpus_file
        normalized_corpus = read_dataset_file(normalized_path)
        assert normalized_corpus.height == 2
        assert "text_normalized" in normalized_corpus.columns

    def test_excludes_retweets_before_normalization(self, pipeline_paths: ProjectPaths) -> None:
        """Um tweet marcado como retweet deve ser removido antes da normalização."""
        raw_batch = pl.DataFrame(
            {
                "tweet_id": ["1", "2"],
                "user_id": ["u1", "u1"],
                "text": ["muito bom o produto", "RT texto duplicado"],
                "created_at": [datetime(2026, 1, 1), datetime(2026, 1, 1)],
                "language": ["pt", "pt"],
                "is_reply": [False, False],
                "is_retweet": [False, True],
                "like_count": [0, 0],
                "reply_count": [0, 0],
                "retweet_count": [0, 0],
                "quote_count": [0, 0],
                "source_query": ["teste", "teste"],
                "source_group": ["teste", "teste"],
            }
        )
        write_dataset(raw_batch, pipeline_paths.data_bronze_dir / "usuario_teste.parquet")

        run_preprocessing_stage(pipeline_paths, show_progress=False, apply_inclusion_filters=False)

        normalized_corpus = read_dataset_file(pipeline_paths.normalized_corpus_file)
        assert normalized_corpus.height == 1

    @staticmethod
    def _build_user_batch(tweet_ids: list[str], user: str) -> pl.DataFrame:
        n_rows = len(tweet_ids)
        return pl.DataFrame(
            {
                "tweet_id": tweet_ids,
                "user_id": [user] * n_rows,
                "text": [f"texto numero {tweet_id} muito bom" for tweet_id in tweet_ids],
                "created_at": [datetime(2026, 1, 1)] * n_rows,
                "language": ["pt"] * n_rows,
                "is_reply": [False] * n_rows,
                "is_retweet": [False] * n_rows,
                "like_count": [0] * n_rows,
                "reply_count": [0] * n_rows,
                "retweet_count": [0] * n_rows,
                "quote_count": [0] * n_rows,
                "source_query": ["teste"] * n_rows,
                "source_group": ["teste"] * n_rows,
            }
        )

    def test_uses_bronze_catalog_selection_and_drops_cross_file_duplicates(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Com o catálogo, só os arquivos selecionados entram, sem ``tweet_id`` repetido."""
        bronze = pipeline_paths.data_bronze_dir
        write_dataset(
            self._build_user_batch(["1", "2", "3", "4", "5", "6"], "ua"), bronze / "ua.parquet"
        )
        # "ub" (menor escore) repete 1 de 5 ids de "ua" (20% = limite): fica elegível; o
        # repetido é descartado no carregamento.
        write_dataset(
            self._build_user_batch(["6", "7", "8", "9", "10"], "ub"), bronze / "ub.parquet"
        )
        write_dataset(self._build_user_batch(["11"], "uc"), bronze / "uc.parquet")
        criteria = BronzeSelectionCriteria(minimum_usable_rows=2)
        catalog_path = pipeline_paths.data_silver_dir / "bronze_catalog.parquet"
        write_bronze_catalog(
            rank_bronze_files(
                build_bronze_catalog(bronze, criteria, show_progress=False), criteria
            ),
            catalog_path,
        )

        run_preprocessing_stage(
            pipeline_paths,
            show_progress=False,
            apply_inclusion_filters=False,
            bronze_catalog_path=catalog_path,
        )

        normalized_corpus = read_dataset_file(pipeline_paths.normalized_corpus_file)
        assert normalized_corpus.height == 10  # 11 linhas - 1 duplicada; "uc" (1 linha) excluído

    def test_raises_when_bronze_catalog_is_missing(self, pipeline_paths: ProjectPaths) -> None:
        """Um catálogo inexistente deve falhar cedo, com erro de arquivo não encontrado."""
        with pytest.raises(DataNotFoundError):
            run_preprocessing_stage(
                pipeline_paths,
                show_progress=False,
                bronze_catalog_path=pipeline_paths.data_silver_dir / "nao_existe.parquet",
            )


def _keyword_classifier(texts: Sequence[str]) -> list[tuple[str, float] | None]:
    """Dublê de classificador em lote: positivo (0.9) se houver "adorei"; negativo (0.8) senão."""
    return [("positivo", 0.9) if "adorei" in text else ("negativo", 0.8) for text in texts]


def _build_source(
    name: str = "huggingface", classifier: Any = _keyword_classifier, batch_size: int = 8
) -> LabelingSource:
    """Monta uma fonte de rotulagem com um classificador injetado (sem modelo nem rede)."""
    return LabelingSource(
        name=name,
        model_name=f"modelo-{name}",
        prompt_name="prompt_de_teste",
        prompt_template='Tweet: "{{TEXTO}}"',
        temperature=0.0,
        batch_size=batch_size,
        open_classifier=lambda: nullcontext(classifier),
    )


def _write_normalized_corpus(paths: ProjectPaths) -> pl.DataFrame:
    """Grava um corpus normalizado sintético de dois tweets."""
    normalized_corpus = pl.DataFrame(
        {
            "id": ["1", "2"],
            "text": ["adorei o produto @fulano", "produto pessimo"],
            "text_normalized": ["adorei o produto [MENCAO]", "produto pessimo"],
        }
    )
    write_dataset(normalized_corpus, paths.normalized_corpus_file)
    return normalized_corpus


class TestRunLabelingStage:
    """Testes de :func:`pipelines.labeling.run_labeling_stage`."""

    def test_writes_one_independent_base_per_source_with_standard_columns(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Cada fonte gera sua própria base, com as mesmas colunas padronizadas e os mesmos ids."""
        _write_normalized_corpus(pipeline_paths)

        written = run_labeling_stage(
            pipeline_paths,
            [_build_source("huggingface"), _build_source("gold_unb")],
            select_for_human_validation=False,
            show_progress=False,
        )

        hf_base = read_dataset_file(written["huggingface"])
        oa_base = read_dataset_file(written["gold_unb"])
        assert written["huggingface"] == pipeline_paths.huggingface_labeled_file
        assert written["gold_unb"] == pipeline_paths.gold_unb_file
        for base in (hf_base, oa_base):
            assert base.columns == [
                "id",
                "text",
                "text_normalized",
                "sentiment_label",
                "confidence_score",
            ]
        assert hf_base["id"].to_list() == oa_base["id"].to_list() == ["1", "2"]
        assert hf_base["sentiment_label"].to_list() == ["positivo", "negativo"]
        assert hf_base["confidence_score"].to_list() == [0.9, 0.8]

    def test_sends_sanitized_text_to_the_model_but_keeps_original_text_in_the_base(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """O LLM recebe ``text_normalized`` (LGPD); a base guarda o ``text`` original."""
        _write_normalized_corpus(pipeline_paths)
        received: list[str] = []

        def _recording_classifier(texts: Sequence[str]) -> list[tuple[str, float] | None]:
            received.extend(texts)
            return _keyword_classifier(texts)

        run_labeling_stage(
            pipeline_paths,
            [_build_source(classifier=_recording_classifier)],
            select_for_human_validation=False,
            show_progress=False,
        )

        assert received == ["adorei o produto [MENCAO]", "produto pessimo"]
        base = read_dataset_file(pipeline_paths.huggingface_labeled_file)
        assert base["text"].to_list()[0] == "adorei o produto @fulano"

    def test_records_model_and_prompt_in_metadata_file(self, pipeline_paths: ProjectPaths) -> None:
        """Modelo, prompt e hash dos dados ficam num ``.meta.json`` ao lado da base."""
        _write_normalized_corpus(pipeline_paths)

        run_labeling_stage(
            pipeline_paths,
            [_build_source("gold_openai")],
            select_for_human_validation=False,
            show_progress=False,
        )

        metadata = read_json(pipeline_paths.gold_openai_file.with_suffix(".meta.json"))
        assert metadata["model"] == "modelo-gold_openai"
        assert metadata["prompt_name"] == "prompt_de_teste"
        assert metadata["n_tweets"] == 2
        assert len(metadata["normalized_corpus_sha256"]) == 64

    def test_gold_source_labels_only_a_deterministic_sample_of_the_corpus(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Um gold set com ``sample_size`` rotula só a amostra, a mesma nos dois gold sets."""
        ids = [str(index) for index in range(20)]
        write_dataset(
            pl.DataFrame({"id": ids, "text": ids, "text_normalized": ids}),
            pipeline_paths.normalized_corpus_file,
        )

        def _gold(name: str) -> LabelingSource:
            return LabelingSource(
                name=name,
                model_name=f"modelo-{name}",
                prompt_name="prompt_de_teste",
                prompt_template='Tweet: "{{TEXTO}}"',
                temperature=0.0,
                batch_size=8,
                open_classifier=lambda: nullcontext(_keyword_classifier),
                sample_size=5,
                sample_seed=7,
            )

        run_labeling_stage(
            pipeline_paths,
            [_gold("gold_openai"), _gold("gold_unb")],
            select_for_human_validation=False,
            show_progress=False,
        )

        openai_ids = read_dataset_file(pipeline_paths.gold_openai_file)["id"].to_list()
        unb_ids = read_dataset_file(pipeline_paths.gold_unb_file)["id"].to_list()
        assert len(openai_ids) == 5
        assert openai_ids == unb_ids
        assert set(openai_ids) <= set(ids)

    def test_hybrid_gold_sample_is_shared_and_writes_weights(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Com ``random_fraction < 1`` os gold sets usam a mesma amostra e gravam os pesos."""
        ids = [str(index) for index in range(40)]
        write_dataset(
            pl.DataFrame({"id": ids, "text": ids, "text_normalized": ids}),
            pipeline_paths.normalized_corpus_file,
        )
        write_dataset(
            pl.DataFrame(
                {
                    "id": ids,
                    "text": ids,
                    "text_normalized": ids,
                    "sentiment_label": ["positivo"] * 30 + ["negativo"] * 10,
                    "confidence_score": [0.5 + index / 100 for index in range(40)],
                }
            ),
            pipeline_paths.huggingface_labeled_file,
        )

        def _gold(name: str) -> LabelingSource:
            return LabelingSource(
                name=name,
                model_name=f"modelo-{name}",
                prompt_name="prompt_de_teste",
                prompt_template='Tweet: "{{TEXTO}}"',
                temperature=0.0,
                batch_size=8,
                open_classifier=lambda: nullcontext(_keyword_classifier),
                sample_size=10,
                sample_seed=7,
                random_fraction=0.5,
            )

        run_labeling_stage(
            pipeline_paths,
            [_gold("gold_openai"), _gold("gold_unb")],
            select_for_human_validation=False,
            show_progress=False,
        )

        openai_ids = read_dataset_file(pipeline_paths.gold_openai_file)["id"].to_list()
        assert len(openai_ids) == 10
        assert openai_ids == read_dataset_file(pipeline_paths.gold_unb_file)["id"].to_list()
        manifest = pl.read_csv(
            pipeline_paths.gold_openai_file.with_suffix(".sample.csv"),
            schema_overrides={"id": pl.String},
        )
        assert sorted(manifest["id"].to_list()) == openai_ids
        assert set(manifest["sampling_part"]) == {"random", "stratified"}
        assert manifest["sample_weight"].sum() == pytest.approx(40)

    def test_hybrid_gold_sample_requires_the_primary_huggingface_base(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Sem ``tweets_data_huggingface`` a amostra híbrida falha cedo e orienta a gerá-lo."""
        ids = [str(index) for index in range(10)]
        write_dataset(
            pl.DataFrame({"id": ids, "text": ids, "text_normalized": ids}),
            pipeline_paths.normalized_corpus_file,
        )
        source = LabelingSource(
            name="gold_openai",
            model_name="m",
            prompt_name="p",
            prompt_template='Tweet: "{{TEXTO}}"',
            temperature=0.0,
            batch_size=8,
            open_classifier=lambda: nullcontext(_keyword_classifier),
            sample_size=4,
            random_fraction=0.5,
        )

        with pytest.raises(DataNotFoundError, match="label-hf"):
            run_labeling_stage(
                pipeline_paths, [source], select_for_human_validation=False, show_progress=False
            )

    def test_skips_downstream_corpus_when_huggingface_base_has_no_matching_labels(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Base do HF sem ids do corpus não derruba a etapa: o corpus rotulado não é gerado."""
        _write_normalized_corpus(pipeline_paths)
        write_dataset(
            pl.DataFrame(
                {
                    "id": ["999"],
                    "text": ["x"],
                    "text_normalized": ["x"],
                    "sentiment_label": ["positivo"],
                    "confidence_score": [0.9],
                }
            ),
            pipeline_paths.huggingface_labeled_file,
        )

        written = run_labeling_stage(
            pipeline_paths,
            [_build_source("gold_unb")],
            select_for_human_validation=False,
            show_progress=False,
        )

        assert "labeled_corpus" not in written
        assert not pipeline_paths.labeled_corpus_file.exists()

    def test_builds_downstream_corpus_from_the_huggingface_base(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """``sentiment_label`` vem do Hugging Face; os gold sets não entram no corpus."""
        _write_normalized_corpus(pipeline_paths)

        written = run_labeling_stage(
            pipeline_paths,
            [_build_source("huggingface"), _build_source("gold_unb")],
            select_for_human_validation=False,
            show_progress=False,
        )

        labeled_corpus = read_dataset_file(written["labeled_corpus"]).sort("id")
        assert labeled_corpus["sentiment_label"].to_list() == ["positivo", "negativo"]
        assert labeled_corpus["sentiment_label_huggingface"].to_list() == ["positivo", "negativo"]
        assert "sentiment_label_gold_unb" not in labeled_corpus.columns

    def test_skips_downstream_corpus_while_the_huggingface_base_is_missing(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Sem a base do Hugging Face, o corpus das etapas seguintes não é gerado."""
        _write_normalized_corpus(pipeline_paths)

        written = run_labeling_stage(
            pipeline_paths,
            [_build_source("gold_openai")],
            show_progress=False,
        )

        assert set(written) == {"gold_openai"}
        assert not pipeline_paths.labeled_corpus_file.exists()

    def test_resumes_from_checkpoint_without_relabeling_finished_tweets(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Após uma falha parcial, a nova execução só reprocessa os tweets pendentes."""
        _write_normalized_corpus(pipeline_paths)

        def _fails_on_second_tweet(texts: Sequence[str]) -> list[tuple[str, float] | None]:
            return [None if "pessimo" in text else ("positivo", 0.9) for text in texts]

        with pytest.raises(IncompleteLabelingError):
            run_labeling_stage(
                pipeline_paths,
                [_build_source(classifier=_fails_on_second_tweet)],
                select_for_human_validation=False,
                show_progress=False,
            )
        assert not pipeline_paths.huggingface_labeled_file.exists()

        received: list[str] = []

        def _recording_classifier(texts: Sequence[str]) -> list[tuple[str, float] | None]:
            received.extend(texts)
            return [("negativo", 0.7) for _ in texts]

        run_labeling_stage(
            pipeline_paths,
            [_build_source(classifier=_recording_classifier)],
            select_for_human_validation=False,
            show_progress=False,
        )

        assert received == ["produto pessimo"]
        base = read_dataset_file(pipeline_paths.huggingface_labeled_file)
        assert base["sentiment_label"].to_list() == ["positivo", "negativo"]

    def test_raises_data_validation_error_for_label_outside_the_classes(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Um rótulo fora das classes do projeto nunca chega a ser gravado na base."""
        _write_normalized_corpus(pipeline_paths)

        def _invalid_label(texts: Sequence[str]) -> list[tuple[str, float] | None]:
            return [("muito_positivo", 0.9) for _ in texts]

        with pytest.raises(DataValidationError):
            run_labeling_stage(
                pipeline_paths,
                [_build_source(classifier=_invalid_label)],
                show_progress=False,
            )
        assert not pipeline_paths.huggingface_labeled_file.exists()

    def test_raises_for_unknown_source(self, pipeline_paths: ProjectPaths) -> None:
        """Uma fonte de rotulagem desconhecida deve falhar com erro de configuração."""
        _write_normalized_corpus(pipeline_paths)

        with pytest.raises(InvalidConfigurationError):
            run_labeling_stage(pipeline_paths, [_build_source("gemini")], show_progress=False)

    def test_applies_human_validation_labels_and_gold_set_without_raising(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Deve sobrescrever o rótulo por validação humana e apenas alertar
        em desacordo com o gold set."""
        _write_normalized_corpus(pipeline_paths)
        human_validation_labels = pl.DataFrame({"id": ["1"], "sentiment_label": ["neutro"]})
        gold_set = pl.DataFrame({"id": ["1", "2"], "sentiment_label": ["positivo", "negativo"]})

        written = run_labeling_stage(
            pipeline_paths,
            [_build_source()],
            select_for_human_validation=False,
            human_validation_labels=human_validation_labels,
            gold_set=gold_set,
            show_progress=False,
        )

        labeled_corpus = read_dataset_file(written["labeled_corpus"])
        assert labeled_corpus.filter(pl.col("id") == "1")["sentiment_label"].to_list() == ["neutro"]
        assert labeled_corpus.filter(pl.col("id") == "2")["sentiment_label"].to_list() == [
            "negativo"
        ]

    def test_does_not_flag_confident_samples_for_human_validation(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Com confiança acima do limiar padrão (0.5) não há amostra de validação humana."""
        _write_normalized_corpus(pipeline_paths)

        run_labeling_stage(pipeline_paths, [_build_source()], show_progress=False)

        assert not (pipeline_paths.reports_tables_dir / "human_validation_sample.csv").is_file()

    def test_flags_low_confidence_sample_for_human_validation(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Uma amostra com confiança abaixo do limiar deve gerar a amostra de validação humana."""
        _write_normalized_corpus(pipeline_paths)

        run_labeling_stage(
            pipeline_paths,
            [_build_source()],
            low_confidence_threshold=0.85,
            human_validation_sample_size=1,
            show_progress=False,
        )

        assert (pipeline_paths.reports_tables_dir / "human_validation_sample.csv").is_file()

    def test_raises_for_empty_normalized_corpus(self, pipeline_paths: ProjectPaths) -> None:
        """Um corpus normalizado vazio deve levantar ``EmptyDatasetError``."""
        pipeline_paths.normalized_corpus_file.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"id": [], "text": [], "text_normalized": []}).cast(
            {"id": pl.String, "text": pl.String, "text_normalized": pl.String}
        ).write_parquet(pipeline_paths.normalized_corpus_file)

        with pytest.raises(EmptyDatasetError):
            run_labeling_stage(pipeline_paths, [_build_source()], show_progress=False)


class TestRunFeaturesStage:
    """Testes de :func:`pipelines.features.run_features_stage`."""

    def test_writes_split_corpora_and_tfidf_features(self, pipeline_paths: ProjectPaths) -> None:
        """Deve particionar o corpus rotulado e calcular a matriz TF-IDF do conjunto de treino."""
        n_rows = 10
        labeled_corpus = pl.DataFrame(
            {
                "id": [str(index) for index in range(n_rows)],
                "text": [
                    "bom produto" if index % 2 == 0 else "produto ruim" for index in range(n_rows)
                ],
                "sentiment_label": [
                    "positivo" if index % 2 == 0 else "negativo" for index in range(n_rows)
                ],
            }
        )
        write_labeled_corpus(labeled_corpus, pipeline_paths.labeled_corpus_file)

        artifacts = run_features_stage(
            pipeline_paths,
            tfidf_overrides={"min_document_frequency": 1, "max_document_frequency_ratio": 1.0},
            test_size=0.2,
            validation_size=0.2,
        )

        assert artifacts.training_corpus_path.is_file()
        assert artifacts.validation_corpus_path.is_file()
        assert artifacts.test_corpus_path.is_file()
        assert artifacts.tfidf_features_path.is_file()

        training_split = read_dataset_file(artifacts.training_corpus_path)
        assert training_split.height == 6
        tfidf_features = read_dataset_file(artifacts.tfidf_features_path)
        assert tfidf_features.height > 0

    def test_group_by_author_never_splits_an_author(self, pipeline_paths: ProjectPaths) -> None:
        """Com ``group_by_author``, nenhum autor cruza partições e o vazamento é auditado."""
        n_authors, per_author = 40, 5
        ids = [f"t{index:07d}" for index in range(n_authors * per_author)]
        labels = ["positivo", "negativo", "neutro"]
        labeled_corpus = pl.DataFrame(
            {
                "id": ids,
                "text": [f"texto {index}" for index in range(len(ids))],
                "sentiment_label": [labels[index % 3] for index in range(len(ids))],
            }
        )
        write_labeled_corpus(labeled_corpus, pipeline_paths.labeled_corpus_file)
        authors = pl.DataFrame(
            {"id": ids, "author_key": [f"a{index // per_author}" for index in range(len(ids))]}
        )
        write_author_key_table(authors, pipeline_paths.data_silver_dir)

        artifacts = run_features_stage(
            pipeline_paths,
            tfidf_overrides={"min_document_frequency": 1, "max_document_frequency_ratio": 1.0},
            group_by_author=True,
        )

        author_by_id = dict(zip(authors["id"], authors["author_key"], strict=True))
        seen: dict[str, str] = {}
        for split_name, path in (
            ("treino", artifacts.training_corpus_path),
            ("validacao", artifacts.validation_corpus_path),
            ("teste", artifacts.test_corpus_path),
        ):
            for tweet_id in read_dataset_file(path)["id"].to_list():
                assert seen.setdefault(author_by_id[tweet_id], split_name) == split_name
        audit = read_json(pipeline_paths.reports_statistics_dir / LEAKAGE_AUDIT_FILE_NAME)
        assert audit["grouped_by_author"] is True
        assert audit["pairs"]["treino->teste"]["author_overlap_share"] == 0.0
        # o pseudônimo do autor não vaza para os conjuntos de treino/validação/teste
        assert "author_key" not in read_dataset_file(artifacts.training_corpus_path).columns

    def test_group_by_author_without_author_table_raises(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Sem a tabela de pseudônimos, deve falhar com instrução, sem cair no split por tweet."""
        write_labeled_corpus(
            pl.DataFrame(
                {"id": ["1", "2"], "text": ["a", "b"], "sentiment_label": ["positivo", "negativo"]}
            ),
            pipeline_paths.labeled_corpus_file,
        )
        with pytest.raises(DataNotFoundError):
            run_features_stage(pipeline_paths, group_by_author=True)


class TestRunTrainingClassicalStage:
    """Testes de :func:`pipelines.training_classical.run_training_classical_stage`."""

    def test_trains_and_saves_each_classical_model(self, pipeline_paths: ProjectPaths) -> None:
        """Deve treinar cada modelo clássico configurado e salvar seu checkpoint em disco."""
        X_train = np.array([[1, 0], [0, 1], [1, 1], [0, 0], [2, 0], [0, 2]])  # noqa: N806
        y_train = ["positivo", "negativo", "neutro", "negativo", "positivo", "neutro"]
        X_val = np.array([[1, 0], [0, 1]])  # noqa: N806
        y_val = ["positivo", "negativo"]

        results = run_training_classical_stage(
            X_train,
            y_train,
            X_val,
            y_val,
            model_names=("naive_bayes", "logistic_regression"),
            checkpoints_dir=pipeline_paths.models_checkpoints_dir,
        )

        assert set(results) == {"naive_bayes", "logistic_regression"}
        for model_name, result in results.items():
            assert (pipeline_paths.models_checkpoints_dir / f"{model_name}.joblib").is_file()
            assert "f1_macro" in result.metrics


class _FakeDeepLearningClassifier:
    """Dublê leve de classificador de deep learning, sem dependência de PyTorch."""

    def fit(self, X: Sequence[Any], y: Sequence[str]) -> "_FakeDeepLearningClassifier":  # noqa: N803
        """Simula o treino sem nenhum cálculo real."""
        return self

    def predict(self, X: Sequence[Any]) -> list[str]:  # noqa: N803
        """Sempre prediz a classe positiva, para simplicidade do dublê."""
        return ["positivo" for _ in X]

    def predict_proba(self, X: Sequence[Any]) -> list[list[float]]:  # noqa: N803
        """Retorna uma distribuição de probabilidade fixa por amostra."""
        return [[0.1, 0.1, 0.8] for _ in X]


class TestRunTrainingDeepLearningStage:
    """Testes de :func:`pipelines.training_deep_learning.run_training_deep_learning_stage`."""

    def test_trains_and_saves_each_deep_learning_model_with_fakes(
        self, pipeline_paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Deve treinar e salvar cada modelo, sem depender de PyTorch/Transformers instalados.

        Substitui :func:`models.factory.create_classifier` e
        :func:`models.persistence.save_classifier` por dublês, mantendo o
        teste rápido e livre de dependências pesadas/opcionais.
        """
        saved_paths: list[Path] = []

        def _fake_create_classifier(
            model_name: str, **overrides: Any
        ) -> _FakeDeepLearningClassifier:
            return _FakeDeepLearningClassifier()

        def _fake_save_classifier(model: Any, file_path: Path, *, backend: str = "joblib") -> Path:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text("modelo-fake")
            saved_paths.append(file_path)
            return file_path

        monkeypatch.setattr(training_deep_learning, "create_classifier", _fake_create_classifier)
        monkeypatch.setattr(training_deep_learning, "save_classifier", _fake_save_classifier)

        results = run_training_deep_learning_stage(
            ["texto um", "texto dois", "texto tres"],
            ["positivo", "negativo", "neutro"],
            None,
            None,
            model_names=("lstm",),
            checkpoints_dir=pipeline_paths.models_checkpoints_dir,
        )

        assert "lstm" in results
        assert len(saved_paths) == 1
        assert saved_paths[0].is_file()


_LABEL_CYCLE_HF = ["positivo", "negativo", "neutro", "positivo", "negativo", "neutro"]
_LABEL_CYCLE_GOLD = ["positivo", "negativo", "positivo", "positivo", "neutro", "neutro"]
_N_EXTRA_HF_TWEETS = 10


def _write_labeled_base(
    path: Path, ids: list[str], cycle: list[str], confidence_shift: float
) -> None:
    """Grava uma base rotulada sintética com ciclo fixo de rótulos."""
    texts = [" ".join(["palavra"] * (1 + int(tweet_id) % 9)) for tweet_id in ids]
    write_dataset(
        pl.DataFrame(
            {
                "id": ids,
                "text": texts,
                "text_normalized": texts,
                "sentiment_label": [cycle[int(tweet_id) % 6] for tweet_id in ids],
                "confidence_score": [
                    round(
                        min(1.0, max(0.0, 0.55 + 0.07 * (int(tweet_id) % 6) + confidence_shift)), 4
                    )
                    for tweet_id in ids
                ],
            }
        ),
        path,
    )


def _write_comparison_bases(paths: ProjectPaths, n_tweets: int = 60) -> None:
    """Grava a base do HF (corpus inteiro) e os dois gold sets (amostra; 4 de 6 concordam)."""
    gold_ids = [str(index) for index in range(n_tweets)]
    hf_ids = [str(index) for index in range(n_tweets + _N_EXTRA_HF_TWEETS)]
    _write_labeled_base(paths.huggingface_labeled_file, hf_ids, _LABEL_CYCLE_HF, 0.0)
    _write_labeled_base(paths.gold_openai_file, gold_ids, _LABEL_CYCLE_GOLD, -0.1)
    _write_labeled_base(paths.gold_unb_file, gold_ids, _LABEL_CYCLE_GOLD, -0.1)


class TestBuildComparisonSubdir:
    """Nome da pasta do par limita cada modelo para evitar caminhos longos."""

    def test_long_model_names_are_shortened_and_distinct(self) -> None:
        """Slugs acima do limite são truncados com hash; os curtos (aliases) ficam intactos."""
        names = {"huggingface": "m" * 60, "gold_openai": "gpt-6-luna", "gold_unb": "n" * 60}
        first = build_comparison_subdir("comparativo", names, "gold_openai")
        second = build_comparison_subdir(
            "comparativo", {**names, "huggingface": "m" * 59 + "x"}, "gold_openai"
        )
        assert first.endswith("_vs_gpt-6-luna")
        assert len(first) <= len("comparativo_") + 32 + len("_vs_gpt-6-luna")
        assert first != second


class TestRunComparativeEvaluationStage:
    """Testes de :func:`pipelines.comparative_evaluation.run_comparative_evaluation_stage`."""

    def test_runs_full_analysis_and_writes_tables_figures_and_metrics(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Uma única chamada compara o HF com cada gold set e grava tabelas, gráficos e métricas."""
        _write_comparison_bases(pipeline_paths)

        results = run_comparative_evaluation_stage(pipeline_paths, n_bootstrap=30, n_length_bins=3)

        expected_tables = {
            "distribuicao_classes",
            "matriz_concordancia",
            "confianca_por_modelo",
            "maiores_divergencias",
            "conflitos_de_confianca",
            "concordancia_por_tamanho",
            "casos_ambiguos",
            "resumo_ambiguidade",
            "transicoes_divergencia",
            "exemplos_transicoes",
            "metricas_por_classe",
            "concordancia_por_confianca",
            "concordancia_por_confianca_cruzada",
        }
        assert set(results) == {"gold_openai", "gold_unb"}
        for gold_name, result in results.items():
            assert set(result.tables) == expected_tables
            assert all(path.is_file() for path in result.tables.values())
            subdir = build_comparison_subdir("comparativo", load_source_file_names(), gold_name)
            assert result.metrics_path == pipeline_paths.reports_metrics_dir / f"{subdir}.json"
            assert result.metrics_path.is_file()
            assert (pipeline_paths.reports_tables_dir / subdir / "resumo_comparativo.md").is_file()
            figure_names = {path.name for path in result.figures}
            assert {"distribuicao_classes.png", "matriz_concordancia.svg"} <= figure_names
            assert all(path.is_file() for path in result.figures)

    def test_tables_and_figures_use_model_names_instead_of_source_identifiers(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Tabelas e resumo trazem o nome dos modelos, não ``huggingface``."""
        _write_comparison_bases(pipeline_paths)
        names = load_source_model_names()
        primary, reference = names["huggingface"], names["gold_unb"]

        result = run_comparative_evaluation_stage(pipeline_paths, n_bootstrap=30)["gold_unb"]

        distribution = pl.read_csv(result.tables["distribuicao_classes"])
        assert set(distribution["model"]) == {primary, reference}
        divergences = pl.read_csv(result.tables["maiores_divergencias"])
        assert {f"label_{primary}", f"label_{reference}"} <= set(divergences.columns)
        assert not any(
            "huggingface" in column or "openai" in column for column in divergences.columns
        )
        matrix = pl.read_csv(result.tables["matriz_concordancia"])
        assert f"{reference}_positivo" in matrix.columns
        assert result.summary["models"] == {"primary": primary, "reference": reference}
        file_names = load_source_file_names()
        primary_slug = shorten_name(file_names["huggingface"], MAX_MODEL_SLUG_LENGTH)
        reference_slug = shorten_name(file_names["gold_unb"], MAX_MODEL_SLUG_LENGTH)
        assert primary_slug in result.tables["distribuicao_classes"].parent.name
        assert reference_slug in result.figures[0].parent.name

    def test_agreement_metrics_match_the_synthetic_bases(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Em 4 de cada 6 tweets os modelos concordam; o HF é restrito à amostra do gold set."""
        _write_comparison_bases(pipeline_paths)

        result = run_comparative_evaluation_stage(pipeline_paths, n_bootstrap=30)["gold_unb"]

        agreement = result.summary["agreement"]
        assert agreement["n_tweets"] == 60  # os 10 tweets extras do HF ficam de fora
        assert agreement["agreement_rate"] == pytest.approx(2 / 3)
        assert agreement["divergence_rate"] == pytest.approx(1 / 3)
        lower, upper = agreement["agreement_rate_ci"]
        assert lower <= agreement["agreement_rate"] <= upper
        assert "hypotheses" not in result.summary

    def test_pairs_tweets_by_id_regardless_of_row_order(self, pipeline_paths: ProjectPaths) -> None:
        """A comparação usa o ``id`` como chave: embaralhar o gold set não muda o resultado."""
        _write_comparison_bases(pipeline_paths)
        baseline = run_comparative_evaluation_stage(pipeline_paths, n_bootstrap=30)["gold_unb"]
        shuffled = read_dataset_file(pipeline_paths.gold_unb_file).reverse()
        write_dataset(shuffled, pipeline_paths.gold_unb_file)

        result = run_comparative_evaluation_stage(pipeline_paths, n_bootstrap=30)["gold_unb"]

        assert result.summary["agreement"]["n_agree"] == baseline.summary["agreement"]["n_agree"]

    def test_compares_only_the_gold_sets_that_exist(self, pipeline_paths: ProjectPaths) -> None:
        """Um gold set ainda não gerado é dispensado com aviso; o outro é comparado."""
        _write_comparison_bases(pipeline_paths)
        pipeline_paths.gold_openai_file.unlink()

        results = run_comparative_evaluation_stage(pipeline_paths, n_bootstrap=30)

        assert set(results) == {"gold_unb"}

    def test_compares_the_two_huggingface_models_when_there_is_no_gold_set(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Sem gold set, o HF primário é comparado ao secundário sobre o corpus inteiro."""
        _write_comparison_bases(pipeline_paths)
        pipeline_paths.gold_openai_file.unlink()
        pipeline_paths.gold_unb_file.unlink()
        hf_ids = [str(index) for index in range(60 + _N_EXTRA_HF_TWEETS)]
        _write_labeled_base(
            pipeline_paths.huggingface_secondary_file, hf_ids, _LABEL_CYCLE_GOLD, -0.1
        )

        results = run_comparative_evaluation_stage(pipeline_paths, n_bootstrap=30)

        assert set(results) == {"huggingface_secondary"}
        result = results["huggingface_secondary"]
        assert result.summary["agreement"]["n_tweets"] == 60 + _N_EXTRA_HF_TWEETS
        subdir = build_comparison_subdir(
            "comparativo", load_source_file_names(), "huggingface_secondary"
        )
        assert result.metrics_path == pipeline_paths.reports_metrics_dir / f"{subdir}.json"
        assert all(path.is_file() for path in result.tables.values())

    def test_compares_huggingface_models_and_gold_sets_on_the_gold_sample(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Com gold set, o par HF primário x secundário é restrito à amostra do gold set."""
        _write_comparison_bases(pipeline_paths)
        hf_ids = [str(index) for index in range(60 + _N_EXTRA_HF_TWEETS)]
        _write_labeled_base(
            pipeline_paths.huggingface_secondary_file, hf_ids, _LABEL_CYCLE_GOLD, -0.1
        )

        results = run_comparative_evaluation_stage(pipeline_paths, n_bootstrap=30)

        assert set(results) == {
            "huggingface_secondary",
            "gold_openai",
            "gold_unb",
            "huggingface_secondary_vs_gold_openai",
            "huggingface_secondary_vs_gold_unb",
        }
        assert results["huggingface_secondary"].summary["agreement"]["n_tweets"] == 60

    def test_comparison_and_consensus_use_the_gold_sample_weights(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Com ``<gold>.sample.csv``, comparação e consenso ponderam pelos pesos amostrais."""
        _write_comparison_bases(pipeline_paths)
        gold_ids = read_dataset_file(pipeline_paths.gold_openai_file)["id"].to_list()
        weights = [float(1 + index % 4) for index in range(len(gold_ids))]
        pl.DataFrame(
            {
                "id": gold_ids,
                "sampling_part": ["random"] * len(gold_ids),
                "stratum": ["s"] * len(gold_ids),
                "sample_weight": weights,
            }
        ).write_csv(pipeline_paths.gold_openai_file.with_suffix(".sample.csv"))

        comparison = run_comparative_evaluation_stage(pipeline_paths, n_bootstrap=20)["gold_openai"]
        consensus = run_label_consensus_stage(pipeline_paths, n_bootstrap=20)

        assert comparison.summary["agreement"]["weighting"]["weighted"] is True
        assert "sample_weight" in comparison.comparison_frame.columns
        assert consensus.summary["multi_rater"]["weighting"]["weighted"] is True
        assert "sample_weight" in consensus.consensus_frame.columns

    def test_compares_every_extra_huggingface_model_with_the_primary_and_the_gold_sets(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Bases ``tweets_data_<modelo>.parquet`` entram como modelos do Hugging Face."""
        _write_comparison_bases(pipeline_paths)
        hf_ids = [str(index) for index in range(60 + _N_EXTRA_HF_TWEETS)]
        extra_path = pipeline_paths.data_gold_dir / "tweets_data_FinBERT-PT-BR.parquet"
        _write_labeled_base(extra_path, hf_ids, _LABEL_CYCLE_GOLD, -0.1)
        write_json({"model": "lucas-leme/FinBERT-PT-BR"}, extra_path.with_suffix(".meta.json"))
        source = "huggingface_extra:FinBERT-PT-BR"

        results = run_comparative_evaluation_stage(pipeline_paths, n_bootstrap=30)

        assert set(results) == {
            source,
            "gold_openai",
            "gold_unb",
            f"{source}_vs_gold_openai",
            f"{source}_vs_gold_unb",
        }
        vs_gold = results[f"{source}_vs_gold_unb"]
        assert vs_gold.summary["models"]["primary"] == "FinBERT-PT"
        assert vs_gold.summary["agreement"]["n_tweets"] == 60
        assert vs_gold.metrics_path.name.startswith("comparativo_FinBERT-PT_vs_")
        assert results[source].summary["agreement"]["n_tweets"] == 60

    def test_raises_with_guidance_when_no_gold_set_exists(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Sem nenhum gold set, falha com ``DataNotFoundError`` indicando o comando de rotulagem."""
        _write_comparison_bases(pipeline_paths)
        pipeline_paths.gold_openai_file.unlink()
        pipeline_paths.gold_unb_file.unlink()

        with pytest.raises(DataNotFoundError, match="make label-gold"):
            run_comparative_evaluation_stage(pipeline_paths)

    def test_raises_with_guidance_when_the_huggingface_base_is_missing(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Sem a base do Hugging Face, falha indicando ``make label-hf``."""
        _write_comparison_bases(pipeline_paths)
        pipeline_paths.huggingface_labeled_file.unlink()

        with pytest.raises(DataNotFoundError, match="make label-hf"):
            run_comparative_evaluation_stage(pipeline_paths)

    def test_raises_when_the_gold_sample_is_not_covered_by_the_huggingface_base(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """Tweets do gold set ausentes no HF tornam as bases incomparáveis: erro explícito."""
        _write_comparison_bases(pipeline_paths)
        truncated = read_dataset_file(pipeline_paths.huggingface_labeled_file).head(50)
        write_dataset(truncated, pipeline_paths.huggingface_labeled_file)

        with pytest.raises(DataValidationError, match="mesmos tweets"):
            run_comparative_evaluation_stage(pipeline_paths)


class TestRunHypothesesStage:
    """Testes de :func:`pipelines.hypotheses.run_hypotheses_stage` (modo ``disagreement``)."""

    def test_disagreement_mode_runs_hypothesaes_on_the_joined_bases(
        self, pipeline_paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """HF e gold set são unidos por ``id``; HypotheSAEs recebe o quadro e o resumo é gravado."""
        from diagnostics import model_disagreement
        from pipelines.hypotheses import run_hypotheses_stage

        _write_comparison_bases(pipeline_paths)
        captured: dict[str, Any] = {}

        def _fake_run_hypotheses(frame: pl.DataFrame, paths: ProjectPaths, **kwargs: Any) -> list:
            captured.setdefault("n_tweets", []).append(frame.height)
            captured["targets"] = kwargs["targets"]
            return [
                model_disagreement.HypothesisTargetOutcome(
                    "disagreement", "gate_reprovado", "sem sinal", 0, None, None
                )
            ]

        monkeypatch.setattr(model_disagreement, "run_disagreement_hypotheses", _fake_run_hypotheses)

        summary = run_hypotheses_stage(pipeline_paths, targets=("disagreement",))

        assert captured == {"n_tweets": [60, 60], "targets": ("disagreement",)}
        assert [item["gold"] for item in summary] == ["gold_openai", "gold_unb"]
        assert summary[0]["status"] == "gate_reprovado"
        subdir = build_comparison_subdir("comparativo", load_source_file_names(), "gold_unb")
        written = read_json(pipeline_paths.reports_metrics_dir / f"hipoteses_{subdir}.json")
        assert written[0]["target"] == "disagreement"

    def test_skip_returns_none_without_touching_the_bases(
        self, pipeline_paths: ProjectPaths
    ) -> None:
        """``skip=True`` dispensa a etapa mesmo sem nenhuma base em disco."""
        from pipelines.hypotheses import run_hypotheses_stage

        assert run_hypotheses_stage(pipeline_paths, skip=True) is None

    def test_unknown_mode_raises(self, pipeline_paths: ProjectPaths) -> None:
        """Modo desconhecido lista os disponíveis."""
        from pipelines.hypotheses import run_hypotheses_stage

        with pytest.raises(DataValidationError, match="modo desconhecido"):
            run_hypotheses_stage(pipeline_paths, mode="outro")

    def test_patterns_mode_requires_its_arguments(self, pipeline_paths: ProjectPaths) -> None:
        """O modo ``patterns`` sem ``patterns_kwargs`` falha com mensagem clara."""
        from pipelines.hypotheses import run_hypotheses_stage

        with pytest.raises(DataValidationError, match="patterns_kwargs"):
            run_hypotheses_stage(pipeline_paths, mode="patterns")

    def test_diagnostics_mode_delegates_to_the_diagnostics_stage(
        self, pipeline_paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """O modo ``diagnostics`` repassa ``paths`` e os argumentos ao estágio de diagnóstico."""
        from pipelines import hypotheses

        calls: list[dict[str, Any]] = []
        monkeypatch.setattr(
            hypotheses,
            "run_diagnostics_stage",
            lambda paths, **kwargs: calls.append({"paths": paths, **kwargs}) or "ok",
        )

        result = hypotheses.run_hypotheses_stage(
            pipeline_paths, mode="diagnostics", diagnostics_kwargs={"step": "validation"}
        )

        assert result == "ok"
        assert calls == [{"paths": pipeline_paths, "step": "validation"}]


def _fake_extract_local_embeddings(texts: list[str], **kwargs: Any) -> dict[str, np.ndarray]:
    """Dublê de :func:`hypothesaes.embedding.extract_local_embeddings`:
    vetores fixos, sem modelo real."""
    return {text: np.zeros(4, dtype=np.float32) for text in texts}


def _fake_train_sae(**kwargs: Any) -> str:
    """Dublê de :func:`hypothesaes.quickstart.train_sae`: retorna um
    sentinela, sem treinar de fato."""
    return "sae-fake"


def _fake_interpret_sae(**kwargs: Any) -> pd.DataFrame:
    """Dublê de :func:`hypothesaes.quickstart.interpret_sae`: dois padrões fixos, sem chamar LLM."""
    return pd.DataFrame({"neuron_idx": [0, 1], "interpretation": ["padrão a", "padrão b"]})


def _fake_generate_hypotheses(*, selection_method: str, **kwargs: Any) -> pd.DataFrame:
    """Dublê de :func:`hypothesaes.quickstart.generate_hypotheses`: duas
    hipóteses fixas, sem LLM."""
    return pd.DataFrame(
        {
            "neuron_idx": [0, 1],
            f"target_{selection_method}": [0.5, -0.3],
            "interpretation": ["hipótese de baixa confiança", "hipótese de alta confiança"],
        }
    )


def _fake_evaluate_hypotheses(**kwargs: Any) -> tuple[dict[str, Any], pd.DataFrame]:
    """Dublê de :func:`hypothesaes.quickstart.evaluate_hypotheses`: métricas fixas, sem LLM."""
    metrics = {"Significant": (1, 2, 0.5)}
    evaluation_df = pd.DataFrame({"hypothesis": ["hipótese de baixa confiança"], "f1": [0.8]})
    return metrics, evaluation_df


class TestRunHypothesaesAnalysisStage:
    """Testes de :func:`pipelines.hypothesaes_analysis.run_hypothesaes_analysis_stage`.

    O SAE, os embeddings e todas as chamadas de LLM são substituídos por
    dublês (ver funções ``_fake_*`` acima), mantendo o teste rápido e livre
    de ``torch``/``sentence-transformers`` — apenas a integração entre a
    etapa e ``evaluation.hypothesaes_report``/``visualization.hypothesaes``
    é exercitada de verdade.
    """

    @staticmethod
    def _labeled_corpus_with_confidence(n_rows: int = 20) -> pl.DataFrame:
        """Corpus rotulado sintético, com 1/4 das amostras marcadas como baixa confiança."""
        return pl.DataFrame(
            {
                "id": [str(index) for index in range(n_rows)],
                "text": [f"tweet numero {index}" for index in range(n_rows)],
                "sentiment_label": [
                    "positivo" if index % 2 == 0 else "negativo" for index in range(n_rows)
                ],
                "confidence_score": [0.2 if index % 4 == 0 else 0.9 for index in range(n_rows)],
            }
        )

    def _apply_fakes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            hypothesaes_analysis, "extract_local_embeddings", _fake_extract_local_embeddings
        )
        monkeypatch.setattr(hypothesaes_analysis, "train_sae", _fake_train_sae)
        monkeypatch.setattr(hypothesaes_analysis, "interpret_sae", _fake_interpret_sae)
        monkeypatch.setattr(hypothesaes_analysis, "generate_hypotheses", _fake_generate_hypotheses)

    def test_saves_artifacts_and_returns_them(
        self, pipeline_paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Deve sinalizar tweets de baixa confiança, gerar padrões/hipóteses
        e salvar tudo em disco."""
        self._apply_fakes(monkeypatch)
        labeled_corpus = self._labeled_corpus_with_confidence()

        artifacts = run_hypothesaes_analysis_stage(
            labeled_corpus, pipeline_paths, n_selected_neurons=2, random_seed=42
        )

        assert artifacts.low_confidence_tweets.height == 5
        assert artifacts.patterns.height == 2
        assert artifacts.hypotheses.height == 2
        assert artifacts.top_hypotheses_table.height == 2
        assert artifacts.holdout_metrics is None
        assert artifacts.figure_paths[0].is_file()
        assert artifacts.figure_paths[1].is_file()
        assert artifacts.summary_path.is_file()

        interpretability_dir = pipeline_paths.reports_interpretability_dir
        assert (interpretability_dir / "hypothesaes_tweets_baixa_confianca.csv").is_file()
        assert (interpretability_dir / "hypothesaes_descoberta_padroes.csv").is_file()
        assert (interpretability_dir / "hypothesaes_hipoteses_inconsistencia.csv").is_file()
        assert (interpretability_dir / "hypothesaes_top_hipoteses.csv").is_file()

    def test_raises_when_confidence_column_is_missing(self, pipeline_paths: ProjectPaths) -> None:
        """Deve levantar ``DataValidationError`` quando a coluna de confiança está ausente."""
        labeled_corpus = pl.DataFrame(
            {
                "id": ["1"],
                "text": ["tweet"],
                "sentiment_label": ["positivo"],
            }
        )
        with pytest.raises(DataValidationError):
            run_hypothesaes_analysis_stage(labeled_corpus, pipeline_paths)

    def test_raises_for_empty_corpus(self, pipeline_paths: ProjectPaths) -> None:
        """Deve levantar ``EmptyDatasetError`` quando o corpus rotulado está vazio."""
        empty_corpus = pl.DataFrame(
            schema={
                "id": pl.Utf8,
                "text": pl.Utf8,
                "sentiment_label": pl.Utf8,
                "confidence_score": pl.Float64,
            }
        )
        with pytest.raises(EmptyDatasetError):
            run_hypothesaes_analysis_stage(empty_corpus, pipeline_paths)

    def test_evaluates_on_holdout_when_enabled(
        self, pipeline_paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Com ``evaluate_on_holdout=True``, deve avaliar as hipóteses no
        holdout e salvar as métricas."""
        self._apply_fakes(monkeypatch)
        monkeypatch.setattr(hypothesaes_analysis, "evaluate_hypotheses", _fake_evaluate_hypotheses)
        labeled_corpus = self._labeled_corpus_with_confidence()

        artifacts = run_hypothesaes_analysis_stage(
            labeled_corpus,
            pipeline_paths,
            n_selected_neurons=2,
            evaluate_on_holdout=True,
            holdout_size=0.2,
            random_seed=42,
        )

        assert artifacts.holdout_metrics == {"Significant": [1, 2, 0.5]}
        interpretability_dir = pipeline_paths.reports_interpretability_dir
        assert (interpretability_dir / "hypothesaes_avaliacao_holdout.csv").is_file()
        assert (interpretability_dir / "hypothesaes_avaliacao_metricas.json").is_file()


class TestRunPipelineStage:
    """Testes de :func:`pipelines.workflow.run_pipeline_stage`."""

    def test_raises_unknown_pipeline_stage_error_for_unregistered_name(self) -> None:
        """Deve levantar ``UnknownPipelineStageError`` para um nome de etapa não registrado."""
        with pytest.raises(UnknownPipelineStageError):
            run_pipeline_stage("etapa_inexistente")

    def test_propagates_project_error_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Deve repropagar sem modificação uma exceção já tipada do projeto."""

        def _fake_stage(**kwargs: Any) -> None:
            raise EmptyDatasetError("fonte_de_teste")

        monkeypatch.setitem(workflow.STAGE_REGISTRY, "fake_stage", _fake_stage)

        with pytest.raises(EmptyDatasetError):
            run_pipeline_stage("fake_stage")

    def test_wraps_unexpected_exception_in_pipeline_stage_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Deve encapsular uma exceção inesperada em ``PipelineStageError``."""

        def _fake_stage(**kwargs: Any) -> None:
            raise ValueError("falha inesperada")

        monkeypatch.setitem(workflow.STAGE_REGISTRY, "fake_stage", _fake_stage)

        with pytest.raises(PipelineStageError):
            run_pipeline_stage("fake_stage")

    def test_returns_result_and_forwards_stage_kwargs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Deve repassar os argumentos recebidos à função do estágio e retornar seu resultado."""

        def _fake_stage(*, value: int) -> int:
            return value * 2

        monkeypatch.setitem(workflow.STAGE_REGISTRY, "fake_stage", _fake_stage)

        assert run_pipeline_stage("fake_stage", value=21) == 42


class TestRunFullWorkflow:
    """Testes de :func:`pipelines.workflow.run_full_workflow`."""

    def test_executes_stages_in_order_and_collects_results(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Deve executar os estágios na ordem informada e agregar os resultados por nome."""
        call_order: list[str] = []

        def _fake_stage_a(**kwargs: Any) -> str:
            call_order.append("a")
            return "resultado_a"

        def _fake_stage_b(**kwargs: Any) -> str:
            call_order.append("b")
            return "resultado_b"

        monkeypatch.setitem(workflow.STAGE_REGISTRY, "fake_stage_a", _fake_stage_a)
        monkeypatch.setitem(workflow.STAGE_REGISTRY, "fake_stage_b", _fake_stage_b)

        results = run_full_workflow(["fake_stage_a", "fake_stage_b"])

        assert call_order == ["a", "b"]
        assert results == {"fake_stage_a": "resultado_a", "fake_stage_b": "resultado_b"}

    def test_stops_at_first_failing_stage(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Deve interromper a execução (falha rápida) no primeiro estágio que falhar."""

        def _fake_stage_ok(**kwargs: Any) -> str:
            return "ok"

        def _fake_stage_fail(**kwargs: Any) -> None:
            raise ValueError("falha")

        monkeypatch.setitem(workflow.STAGE_REGISTRY, "fake_stage_ok", _fake_stage_ok)
        monkeypatch.setitem(workflow.STAGE_REGISTRY, "fake_stage_fail", _fake_stage_fail)

        with pytest.raises(PipelineStageError):
            run_full_workflow(["fake_stage_ok", "fake_stage_fail", "fake_stage_ok"])
