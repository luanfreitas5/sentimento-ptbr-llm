"""Ingestão, particionamento e catalogação de dados do projeto.

Implementa a Fase 5 do plano de elaboração (``PLANO-ELABORACAO.md``):
coleta (scraping paralelo e gold sets), carregamento com validação de
schema, particionamento estratificado, amostragem para validação humana,
escrita padronizada em ``data/silver``/``data/gold`` e catalogação
com hashes de rastreabilidade (ver CLAUDE.md, "Reprodutibilidade &
Determinismo").

Modules
-------
downloader
    Coleta paralela de tweets via scraping e download de gold sets externos.
loader
    Carregamento de datasets (CSV/Parquet) com validação de schema.
gold
    Loaders dos gold sets (``gold_openai``/``gold_unb``) com sanitização e divisão
    descoberta/avaliação (:func:`gold.load_gold_set`,
    :func:`gold.split_gold_discovery_eval`).
splitter
    Particionamento estratificado em treino/validação/teste, com seed fixa; variante
    agrupada por autor (:func:`splitter.create_grouped_stratified_split`) e remoção de
    duplicatas entre partições.
leakage
    Auditoria de vazamento entre partições (autores em comum e textos duplicados).
authors
    Tabela ``id -> author_key`` com o autor pseudonimizado (HMAC), usada no split por autor.
sampler
    Amostragem aleatória, estratificada e híbrida (gold sets) para validação humana.
writer
    Escrita validada e padronizada em ``data/silver``/``data/gold``.
catalog
    Catálogo dos datasets disponíveis, com hash SHA-256 e tamanho.
bronze_catalog
    Perfilamento, ranqueamento e seleção dos arquivos Parquet por usuário de ``data/bronze``.
"""

from data.bronze_catalog import (
    BronzeSelectionCriteria,
    build_bronze_catalog,
    rank_bronze_files,
    read_selected_bronze_paths,
    write_bronze_catalog,
)
from data.catalog import (
    DatasetCatalogEntry,
    build_dataset_catalog,
    build_dataset_catalog_entry,
    write_dataset_catalog,
)
from data.downloader import collect_tweets_by_query, download_external_dataset
from data.loader import (
    load_labeled_corpus,
    load_raw_tweet_batch,
    load_training_example_dataset,
    read_dataset_file,
)
from data.sampler import sample_hybrid_subset, sample_random_subset, sample_stratified_subset
from data.splitter import create_stratified_split
from data.writer import write_dataset, write_labeled_corpus, write_training_example_dataset

__all__: list[str] = [
    "BronzeSelectionCriteria",
    "DatasetCatalogEntry",
    "build_bronze_catalog",
    "build_dataset_catalog",
    "build_dataset_catalog_entry",
    "collect_tweets_by_query",
    "create_stratified_split",
    "download_external_dataset",
    "load_labeled_corpus",
    "load_raw_tweet_batch",
    "load_training_example_dataset",
    "rank_bronze_files",
    "read_dataset_file",
    "read_selected_bronze_paths",
    "sample_hybrid_subset",
    "sample_random_subset",
    "sample_stratified_subset",
    "write_bronze_catalog",
    "write_dataset",
    "write_dataset_catalog",
    "write_labeled_corpus",
    "write_training_example_dataset",
]
