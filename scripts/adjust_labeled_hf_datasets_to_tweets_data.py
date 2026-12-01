"""Converte os ``dataset_labeled_*.parquet`` dos modelos HF extras ao formato ``tweets_data_*``.

Os seis modelos do Hugging Face descritos na monografia (Seção de Metodologia) além do
primário e do secundário rotularam o corpus em ``data/gold/dataset_labeled_<modelo>.parquet``,
com o contrato externo ``id_screen_name``/``text``/``sentiment``/``score``. Este script alinha
cada arquivo ao corpus normalizado (silver) por ``(id_screen_name, text)`` (reaproveitando o
alinhamento de ``adjust_labeled_datasets_to_gold.py``) e grava
``data/gold/tweets_data_<modelo>.parquet`` (+ ``.meta.json``) no contrato
``LabeledSourceSchema`` (``id``, ``text``, ``text_normalized``, ``sentiment_label``,
``confidence_score``), igual ao de ``tweets_data_bertweet-pt-sentiment.parquet``. Todo o
corpus é mantido (sem amostragem). Os arquivos de entrada nunca são modificados e o
``id_screen_name`` não é gravado (minimização, LGPD).

Regra de mapeamento de rótulos para negativo/neutro/positivo (explícita e fixa):

* ``Negative``/``Very Negative``/``1 Star``/``2 Stars`` -> ``negativo``;
* ``Neutral``/``3 Stars`` -> ``neutro``;
* ``Positive``/``Very Positive``/``4 Stars``/``5 Stars`` -> ``positivo``.

O ``confidence_score`` é o ``score`` original (probabilidade da classe escolhida pelo modelo,
**antes** do colapso de escala, portanto não é a probabilidade da classe colapsada).

Uso
---
    uv run python scripts/adjust_labeled_hf_datasets_to_tweets_data.py
"""

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adjust_labeled_datasets_to_gold import (
    CSV_PATH,
    adjust_labeled_dataset,
    build_corpus_with_user_id,
)

from config.logging import configure_logging
from config.paths import ProjectPaths, load_project_paths
from constants.labels import NEGATIVE_LABEL, NEUTRAL_LABEL, POSITIVE_LABEL
from data.writer import write_dataset
from exceptions.data import DataNotFoundError, DataValidationError
from io_utils.json import write_json
from utils.hashing import calculate_file_hash

logger = logging.getLogger(__name__)

# sufixo do arquivo de entrada (e da saída) -> id do modelo no Hugging Face
HF_MODELS: dict[str, str] = {
    "twitter-xlm-roberta-base-sentiment-finetunned": (
        "citizenlab/twitter-xlm-roberta-base-sentiment-finetunned"
    ),
    "bert-base-multilingual-uncased-sentiment": "nlptown/bert-base-multilingual-uncased-sentiment",
    "multilingual-sentiment-analysis": "tabularisai/multilingual-sentiment-analysis",
    "distilbert-base-multilingual-cased-sentiments-student": (
        "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
    ),
    "FinBERT-PT-BR": "lucas-leme/FinBERT-PT-BR",
    "distilbert-base-multilingual-cased-sentiment": (
        "philschmid/distilbert-base-multilingual-cased-sentiment"
    ),
}
LABEL_MAPPING: dict[str, str] = {
    "negative": NEGATIVE_LABEL,
    "very negative": NEGATIVE_LABEL,
    "1 star": NEGATIVE_LABEL,
    "2 stars": NEGATIVE_LABEL,
    "neutral": NEUTRAL_LABEL,
    "3 stars": NEUTRAL_LABEL,
    "positive": POSITIVE_LABEL,
    "very positive": POSITIVE_LABEL,
    "4 stars": POSITIVE_LABEL,
    "5 stars": POSITIVE_LABEL,
}


def map_hf_labels(labeled: pl.DataFrame) -> pl.DataFrame:
    """Colapsa os rótulos originais do modelo HF em negativo/neutro/positivo.

    Parameters
    ----------
    labeled : pl.DataFrame
        Dataset externo com a coluna ``sentiment`` no vocabulário original do modelo.

    Returns
    -------
    pl.DataFrame
        Mesmo dataset, com ``sentiment`` em ``negativo``/``neutro``/``positivo``.

    Raises
    ------
    DataValidationError
        Se algum rótulo não constar em ``LABEL_MAPPING``.

    Examples
    --------
    >>> map_hf_labels(pl.DataFrame({"sentiment": ["5 Stars"]}))["sentiment"].to_list()
    ['positivo']
    """
    mapped = labeled.with_columns(
        pl.col("sentiment")
        .str.to_lowercase()
        .replace_strict(LABEL_MAPPING, default=None, return_dtype=pl.String)
    )
    unknown = labeled.filter(mapped["sentiment"].is_null())["sentiment"].unique().to_list()
    if unknown:
        raise DataValidationError(
            schema_name="DatasetLabeled", detail=f"rótulo(s) fora do mapeamento: {unknown}"
        )
    return mapped


def run_adjustment(paths: ProjectPaths) -> list[Path]:
    """Gera um ``tweets_data_<modelo>.parquet`` para cada modelo HF extra.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.

    Returns
    -------
    list[Path]
        Bases gravadas.

    Raises
    ------
    DataNotFoundError
        Se algum dataset de entrada, o corpus ou o CSV não existir.
    DataValidationError
        Se houver tweets sem linha no CSV ou rótulo fora do mapeamento.

    Examples
    --------
    >>> run_adjustment(load_project_paths())  # doctest: +SKIP
    """
    corpus = build_corpus_with_user_id(paths, CSV_PATH)
    if corpus["id_screen_name"].null_count():
        raise DataValidationError(
            schema_name="Corpus", detail="há tweets do corpus sem linha correspondente no CSV"
        )
    corpus_hash = calculate_file_hash(paths.normalized_corpus_file)

    written: list[Path] = []
    for name, model_id in HF_MODELS.items():
        input_path = paths.data_gold_dir / f"dataset_labeled_{name}.parquet"
        if not input_path.is_file():
            raise DataNotFoundError(str(input_path))
        adjusted = adjust_labeled_dataset(
            map_hf_labels(pl.read_parquet(input_path)), corpus, sample_ids=None
        )
        if adjusted.height < corpus.height:
            logger.warning(
                "%s: %d de %d tweets sem correspondência no dataset externo.",
                input_path.name,
                corpus.height - adjusted.height,
                corpus.height,
            )
        output_path = paths.data_gold_dir / f"tweets_data_{name}.parquet"
        write_dataset(adjusted, output_path)
        write_json(
            {
                "source": "huggingface_extra",
                "model": model_id,
                "prompt_name": "nenhum",
                "origin_file": input_path.name,
                "origin_sha256": calculate_file_hash(input_path),
                "label_mapping": LABEL_MAPPING,
                "sample_size": None,
                "n_tweets": adjusted.height,
                "normalized_corpus_sha256": corpus_hash,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            output_path.with_suffix(".meta.json"),
        )
        logger.info("Base '%s' gravada em %s (%d tweets).", model_id, output_path, adjusted.height)
        written.append(output_path)
    return written


def main() -> None:
    """Ponto de entrada do script."""
    configure_logging()
    run_adjustment(load_project_paths())


if __name__ == "__main__":
    main()
