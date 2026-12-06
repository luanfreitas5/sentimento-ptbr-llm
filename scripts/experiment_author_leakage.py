"""Mede o quanto o vazamento de autores infla a métrica no split por tweet.

Treina o mesmo baseline (TF-IDF + Regressão Logística) em dois splits do mesmo corpus e
compara o macro-F1 no teste, medido contra o rótulo de treino (Hugging Face):

* ``por_tweet``: o split atual (``data/gold/{treino,teste}.parquet``), em que ~96% dos
  tweets de teste têm um autor também presente no treino;
* ``por_autor``: split que não reparte autores
  (:func:`data.splitter.create_grouped_stratified_split`), repetido para várias sementes.

Só grava métricas agregadas (``reports/statistics/experimento_vazamento_autor.json``).
Exige a tabela ``data/silver/autores_pseudonimizados.parquet``.

Uso
---
    PYTHONPATH=src python scripts/experiment_author_leakage.py
    PYTHONPATH=src python scripts/experiment_author_leakage.py --seeds 42 43 44
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config.logging import configure_logging
from config.paths import load_project_paths
from data.authors import AUTHOR_KEY_COLUMN, load_author_key_table
from data.splitter import create_grouped_stratified_split
from io_utils.json import write_json
from io_utils.parquet import read_parquet

logger = logging.getLogger(__name__)

TEXT_COLUMN = "text_normalized"
LABEL_COLUMN = "sentiment_label"
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)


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
    >>> parse_arguments(["--seeds", "1", "2"]).seeds
    [1, 2]
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("-s", "--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    return parser.parse_args(argv)


def train_and_score(frame: pl.DataFrame, *, seed: int) -> float:
    """Treina o baseline no treino e devolve o macro-F1 no teste.

    Parameters
    ----------
    frame : pl.DataFrame
        Colunas ``text_normalized``, ``sentiment_label`` e ``split``.
    seed : int
        Semente do classificador.

    Returns
    -------
    float
        Macro-F1 no conjunto de teste, contra o rótulo de treino.

    Examples
    --------
    >>> train_and_score(frame, seed=42)  # doctest: +SKIP
    """
    train = frame.filter(pl.col("split") == "treino")
    test = frame.filter(pl.col("split") == "teste")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=20000, min_df=3, sublinear_tf=True
    )
    features_train = vectorizer.fit_transform(train[TEXT_COLUMN].to_list())
    classifier = LogisticRegression(max_iter=300, class_weight="balanced", random_state=seed)
    classifier.fit(features_train, train[LABEL_COLUMN].to_list())
    predicted = classifier.predict(vectorizer.transform(test[TEXT_COLUMN].to_list()))
    return float(f1_score(test[LABEL_COLUMN].to_list(), predicted, average="macro"))


def run_experiment(argv: Sequence[str] | None = None) -> Path:
    """Compara o macro-F1 do split por tweet com o do split por autor.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        Argumentos de linha de comando, by default None.

    Returns
    -------
    Path
        Caminho do JSON com as métricas agregadas.

    Examples
    --------
    >>> run_experiment(["--seeds", "42"])  # doctest: +SKIP
    """
    args = parse_arguments(argv)
    configure_logging()
    paths = load_project_paths()
    authors = load_author_key_table(paths.data_silver_dir)

    corpus = read_parquet(paths.labeled_corpus_file).select("id", TEXT_COLUMN, LABEL_COLUMN)
    current_split = pl.concat(
        [
            read_parquet(path).select("id", "split")
            for path in (
                paths.training_corpus_file,
                paths.validation_corpus_file,
                paths.test_corpus_file,
            )
        ]
    )
    frame = corpus.join(authors, on="id", how="left")
    by_tweet = train_and_score(frame.join(current_split, on="id", how="inner"), seed=args.seeds[0])
    logger.info("Split por tweet (atual): macro-F1=%.4f", by_tweet)

    by_author: list[float] = []
    for seed in args.seeds:
        grouped = create_grouped_stratified_split(
            frame, label_column=LABEL_COLUMN, group_column=AUTHOR_KEY_COLUMN, random_seed=seed
        )
        score = train_and_score(grouped, seed=seed)
        by_author.append(score)
        logger.info("Split por autor (semente %d): macro-F1=%.4f", seed, score)

    mean_by_author = sum(by_author) / len(by_author)
    result: dict[str, Any] = {
        "baseline": "tfidf(1-2gram, 20k) + regressao_logistica",
        "metric": "f1_macro no teste, contra o rotulo de treino (Hugging Face)",
        "split_por_tweet": by_tweet,
        "split_por_autor": {"seeds": args.seeds, "scores": by_author, "mean": mean_by_author},
        "inflation_absolute": by_tweet - mean_by_author,
    }
    output = paths.reports_statistics_dir / "experimento_vazamento_autor.json"
    write_json(result, output)
    return output


if __name__ == "__main__":
    run_experiment()
