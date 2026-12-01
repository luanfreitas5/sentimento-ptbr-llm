"""Testes do catálogo e ranqueamento dos arquivos bronze."""

from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from data.bronze_catalog import (
    BronzeSelectionCriteria,
    build_bronze_catalog,
    rank_bronze_files,
    read_selected_bronze_paths,
    write_bronze_catalog,
)
from data.loader import load_raw_tweet_batch


def _write_user_file(
    directory: Path,
    name: str,
    *,
    n_tweets: int,
    language: str = "pt",
    is_retweet: bool = False,
    id_prefix: str | None = None,
) -> None:
    prefix = id_prefix or name
    pl.DataFrame(
        {
            "user_id": [f"u_{name}"] * n_tweets,
            "tweet_id": [f"{prefix}_{i}" for i in range(n_tweets)],
            "text": [f"tweet numero {i} de {name}" for i in range(n_tweets)],
            "created_at": [datetime(2021, 1, 1)] * n_tweets,
            "language": [language] * n_tweets,
            "is_reply": [False] * n_tweets,
            "is_retweet": [is_retweet] * n_tweets,
            "like_count": [0] * n_tweets,
            "reply_count": [0] * n_tweets,
            "retweet_count": [0] * n_tweets,
            "quote_count": [0] * n_tweets,
            "source_query": [None] * n_tweets,
            "source_group": [None] * n_tweets,
        },
        schema_overrides={"source_query": pl.String, "source_group": pl.String},
    ).write_parquet(directory / f"{name}_fulljson.parquet")


@pytest.fixture
def bronze_dir(tmp_path: Path) -> Path:
    """Cria um diretório bronze sintético com casos bons, ruins e quebrados."""
    _write_user_file(tmp_path, "grande", n_tweets=200)
    _write_user_file(tmp_path, "medio", n_tweets=50)
    _write_user_file(tmp_path, "pequeno", n_tweets=5)
    _write_user_file(tmp_path, "ingles", n_tweets=100, language="en")
    _write_user_file(tmp_path, "retweets", n_tweets=100, is_retweet=True)
    # Cópia parcial (subconjunto) dos tweets de "medio": 100% pertencentes a um arquivo melhor.
    _write_user_file(tmp_path, "copia", n_tweets=30, id_prefix="medio")
    pl.DataFrame({"id": [1]}).write_parquet(tmp_path / "outro_schema.parquet")
    (tmp_path / "vazio.parquet").write_bytes(b"")
    return tmp_path


def _reasons_by_stem(ranked: pl.DataFrame) -> dict[str, str | None]:
    stems = [Path(value).stem for value in ranked["path"].to_list()]
    return dict(zip(stems, ranked["exclusion_reason"].to_list(), strict=True))


def test_catalog_flags_unreadable_and_incompatible_files(bronze_dir: Path) -> None:
    catalog = build_bronze_catalog(bronze_dir, show_progress=False)
    assert catalog.height == 8
    assert catalog.filter(~pl.col("read_ok")).height == 1
    assert catalog.filter(pl.col("read_ok") & ~pl.col("schema_ok")).height == 1


def test_ranking_excludes_with_reasons_and_selects_best(bronze_dir: Path) -> None:
    ranked = rank_bronze_files(build_bronze_catalog(bronze_dir, show_progress=False))
    reasons = _reasons_by_stem(ranked)
    assert reasons["ingles_fulljson"] == "poucos_tweets_uteis"
    assert reasons["retweets_fulljson"] == "poucos_tweets_uteis"
    assert reasons["pequeno_fulljson"] == "poucos_tweets_uteis"
    # O arquivo de melhor escore NÃO é excluído por ter duplicatas; só a cópia é redundante.
    assert reasons["medio_fulljson"] is None
    assert reasons["copia_fulljson"] == "duplicado_entre_arquivos"
    assert reasons["outro_schema"] == "schema_incompativel"
    assert reasons["vazio"] == "ilegivel"
    selected = ranked.filter(pl.col("selected")).sort("rank")
    assert [Path(p).stem for p in selected["path"]] == ["grande_fulljson", "medio_fulljson"]
    assert selected["n_new_usable_rows"].to_list() == [200, 50]
    copia = ranked.filter(pl.col("path").str.contains("copia"))
    assert copia["cross_file_duplicate_ratio"][0] == pytest.approx(1.0)
    assert copia["n_owned_rows"][0] == 0


def test_partial_overlap_keeps_both_and_counts_only_new_rows(tmp_path: Path) -> None:
    _write_user_file(tmp_path, "a", n_tweets=100)
    # "b" tem 90 linhas, 10 delas repetindo tweets de "a" (11% < limiar de 20%): 80 novas.
    _write_user_file(tmp_path, "b", n_tweets=90)
    pl.read_parquet(tmp_path / "b_fulljson.parquet").with_columns(
        pl.when(pl.int_range(pl.len()) < 10)
        .then(pl.lit("a_") + pl.int_range(pl.len()).cast(pl.String))
        .otherwise(pl.col("tweet_id"))
        .alias("tweet_id")
    ).write_parquet(tmp_path / "b_fulljson.parquet")
    ranked = rank_bronze_files(build_bronze_catalog(tmp_path, show_progress=False))
    assert ranked["selected"].all()
    ordered = ranked.sort("rank")
    assert ordered["n_new_usable_rows"].to_list() == [100, 80]


def test_top_k_and_budget_limit_selection(tmp_path: Path) -> None:
    for index, size in enumerate((300, 200, 100)):
        _write_user_file(tmp_path, f"u{index}", n_tweets=size)
    catalog = build_bronze_catalog(tmp_path, show_progress=False)
    assert rank_bronze_files(catalog, BronzeSelectionCriteria(top_k=2))["selected"].sum() == 2
    budget = rank_bronze_files(catalog, BronzeSelectionCriteria(max_total_usable_rows=400))
    # 300 (acumulado 300 < 400) e 200 (começa em 300 < 400) entram; o 3º começa em 500.
    assert budget["selected"].sum() == 2


def test_selection_roundtrip_feeds_loader(bronze_dir: Path, tmp_path_factory) -> None:
    ranked = rank_bronze_files(build_bronze_catalog(bronze_dir, show_progress=False))
    catalog_path = tmp_path_factory.mktemp("silver") / "bronze_catalog.parquet"
    write_bronze_catalog(ranked, catalog_path)
    selected = read_selected_bronze_paths(catalog_path)
    batch = load_raw_tweet_batch(
        bronze_dir, file_paths=selected, show_progress=False, drop_duplicate_tweet_ids=True
    )
    assert batch.height == 250


def test_loader_drops_duplicate_ids_keeping_first_file(tmp_path: Path) -> None:
    _write_user_file(tmp_path, "primeiro", n_tweets=10, id_prefix="x")
    _write_user_file(tmp_path, "segundo", n_tweets=15, id_prefix="x")
    paths = [tmp_path / "primeiro_fulljson.parquet", tmp_path / "segundo_fulljson.parquet"]
    batch = load_raw_tweet_batch(
        tmp_path, file_paths=paths, show_progress=False, drop_duplicate_tweet_ids=True
    )
    assert batch.height == 15
    assert batch.filter(pl.col("id") == "x_0")["user_id"][0] == "u_primeiro"


def test_write_catalog_refuses_bronze_directory(bronze_dir: Path) -> None:
    ranked = rank_bronze_files(build_bronze_catalog(bronze_dir, show_progress=False))
    with pytest.raises(ValueError, match="bronze"):
        write_bronze_catalog(ranked, bronze_dir.parent / "bronze" / "c.parquet")


def test_catalog_requires_parquet_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_bronze_catalog(tmp_path, show_progress=False)


@pytest.mark.parametrize(
    "kwargs", [{"volume_weight": 1.5}, {"top_k": 0}, {"minimum_usable_ratio": -1.0}]
)
def test_criteria_validate_bounds(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        BronzeSelectionCriteria(**kwargs)
