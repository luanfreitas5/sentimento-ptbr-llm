"""Normalização e limpeza do corpus bruto de tweets.

Implementa o estágio ``preprocessing`` de ``configs/config.yaml -> stages``:
carrega em paralelo o lote de tweets brutos coletados por usuário
(``data/bronze/*.parquet`` — ver ``src/data/loader.py``), filtra por metadados
da coleta (retweet/idioma — ``src/preprocessing/filtering.py``), aplica o
pipeline de normalização/limpeza de ``src/preprocessing/pipeline.py`` e
grava o resultado no corpus normalizado (``paths.normalized_corpus_file``).
"""

import logging
from pathlib import Path
from typing import Any

from config.paths import ProjectPaths
from data.bronze_catalog import read_selected_bronze_paths
from data.loader import load_raw_tweet_batch
from data.writer import write_dataset
from preprocessing.filtering import filter_by_raw_metadata
from preprocessing.pipeline import run_preprocessing_pipeline
from utils.validation import validate_file_exists

logger = logging.getLogger(__name__)


def run_preprocessing_stage(
    paths: ProjectPaths,
    *,
    max_workers: int | None = None,
    show_progress: bool = True,
    exclude_retweets: bool = True,
    required_language: str | None = "pt",
    apply_portuguese_filter: bool = True,
    bronze_catalog_path: Path | None = None,
    **preprocessing_overrides: Any,
) -> Path:
    """Executa a etapa de pré-processamento sobre o lote de tweets brutos.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto (``configs/paths.yaml``).
    max_workers : int | None, optional
        Repassado ao carregamento em lote
        (:func:`data.loader.load_raw_tweet_batch`) e à normalização
        paralela (:func:`preprocessing.pipeline.run_preprocessing_pipeline`),
        by default None (o executor escolhe automaticamente).
    show_progress : bool, optional
        Se ``True``, exibe barras de progresso no console, by default True.
    exclude_retweets : bool, optional
        Repassado a :func:`preprocessing.filtering.filter_by_raw_metadata`,
        by default True.
    required_language : str | None, optional
        Repassado a :func:`preprocessing.filtering.filter_by_raw_metadata`,
        by default "pt". Ignorado (filtro desligado) quando
        ``apply_portuguese_filter`` for ``False``.
    apply_portuguese_filter : bool, optional
        Se ``True``, aplica os filtros de idioma português (metadado
        ``language`` da coleta e heurística de stopwords dos critérios de
        inclusão). Se ``False``, desliga ambos, by default True.
    bronze_catalog_path : Path | None, optional
        Catálogo gerado por ``scripts/rank_bronze_files.py``. Se informado, só os arquivos
        selecionados são carregados (na ordem do ranking) e ``tweet_id`` repetidos entre
        arquivos são descartados; by default None (todo o ``data/bronze``).
    **preprocessing_overrides : Any
        Hiperparâmetros repassados a
        :func:`preprocessing.pipeline.run_preprocessing_pipeline` (ex.:
        ``apply_inclusion_filters``, ``tokens_column``).

    Returns
    -------
    Path
        Caminho do corpus normalizado escrito (``paths.normalized_corpus_file``).

    Raises
    ------
    DataNotFoundError
        Se ``bronze_catalog_path`` for informado e o arquivo não existir.
    EmptyDatasetError
        Se ``data/bronze/`` não contiver arquivos, ou se o corpus ficar vazio
        após os filtros.
    PipelineStageError
        Se a normalização de algum texto do corpus falhar.

    Examples
    --------
    >>> run_preprocessing_stage(paths)  # doctest: +SKIP
    """
    selected_paths: list[Path] | None = None
    if bronze_catalog_path is not None:
        validate_file_exists(bronze_catalog_path)
        selected_paths = read_selected_bronze_paths(bronze_catalog_path)
        logger.info(
            "Catálogo bronze: processando %d arquivo(s) selecionado(s).", len(selected_paths)
        )
    raw_batch = load_raw_tweet_batch(
        paths.data_bronze_dir,
        max_workers=max_workers,
        show_progress=show_progress,
        file_paths=selected_paths,
        drop_duplicate_tweet_ids=selected_paths is not None,
    )
    filtered_batch = filter_by_raw_metadata(
        raw_batch,
        exclude_retweets=exclude_retweets,
        required_language=required_language if apply_portuguese_filter else None,
    )
    normalized_corpus = run_preprocessing_pipeline(
        filtered_batch,
        apply_portuguese_filter=apply_portuguese_filter,
        max_workers=max_workers,
        show_progress=show_progress,
        **preprocessing_overrides,
    )
    write_dataset(normalized_corpus, paths.normalized_corpus_file)

    logger.info(
        "Etapa de pré-processamento concluída: %d/%d linha(s) mantida(s) (de %d brutas).",
        normalized_corpus.height,
        filtered_batch.height,
        raw_batch.height,
    )
    return paths.normalized_corpus_file
