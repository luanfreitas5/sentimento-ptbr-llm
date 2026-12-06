"""Mede a concordância e o ganho de velocidade da quantização int8 do rotulador do Hugging Face.

Rotula uma amostra do corpus normalizado com o modelo em ``float32`` e com a quantização
dinâmica int8 (somente CPU) e imprime a concordância de rótulos (com IC 95% de Wilson), a
diferença média de confiança e a vazão (tweets/s) de cada variante. Use antes de rotular o
corpus inteiro com ``quantize_int8: true`` em ``configs/labeling.yaml``; só dados agregados são
impressos (LGPD). Nenhum arquivo é modificado.

Uso
---
    uv run python scripts/check_int8_agreement.py
    uv run python scripts/check_int8_agreement.py --sample-size 5000 --num-threads 8
"""

import argparse
import logging
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config.logging import configure_logging
from config.paths import load_project_paths
from io_utils.yaml import read_yaml
from labeling.huggingface import open_huggingface_classifier

logger = logging.getLogger(__name__)

Z_95 = 1.96


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Interpreta os argumentos de linha de comando do script."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-n", "--sample-size", type=int, default=2000, help="Tweets da amostra.")
    parser.add_argument("-s", "--seed", type=int, default=42, help="Semente da amostra.")
    parser.add_argument(
        "-t", "--num-threads", default="auto", help="Threads de CPU ('auto' ou inteiro)."
    )
    return parser.parse_args(argv)


def calculate_wilson_interval(n_successes: int, n_trials: int) -> tuple[float, float]:
    """Calcula o intervalo de confiança de 95% de Wilson para uma proporção."""
    proportion = n_successes / n_trials
    denominator = 1 + Z_95**2 / n_trials
    center = (proportion + Z_95**2 / (2 * n_trials)) / denominator
    margin = (
        Z_95
        * math.sqrt(proportion * (1 - proportion) / n_trials + Z_95**2 / (4 * n_trials**2))
        / denominator
    )
    return center - margin, center + margin


def run_classifier(
    texts: list[str], config: dict, *, quantize_int8: bool, num_threads: int | str
) -> tuple[list[tuple[str, float]], float]:
    """Classifica ``texts`` em CPU e devolve as predições e a vazão (tweets/s)."""
    with open_huggingface_classifier(
        model_name=config["model"],
        device="cpu",
        dtype="float32",
        revision=config["revision"],
        max_input_tokens=config["max_input_tokens"],
        quantize_int8=quantize_int8,
        num_threads=num_threads,
    ) as classify:
        classify(texts[:8])  # aquecimento
        start = time.perf_counter()
        predictions = []
        for offset in range(0, len(texts), config["batch_size"]):
            predictions.extend(classify(texts[offset : offset + config["batch_size"]]))
        elapsed = time.perf_counter() - start
    return predictions, len(texts) / elapsed


def main(argv: Sequence[str] | None = None) -> int:
    """Executa a comparação fp32 x int8 e imprime o resumo agregado."""
    args = parse_arguments(argv)
    configure_logging()
    paths = load_project_paths()
    config = read_yaml(ROOT / "configs" / "labeling.yaml")["huggingface"]
    num_threads = int(args.num_threads) if str(args.num_threads).isdigit() else args.num_threads
    corpus = pl.read_parquet(paths.normalized_corpus_file, columns=["text_normalized"])
    texts = (
        corpus.drop_nulls()
        .sample(n=min(args.sample_size, corpus.height), seed=args.seed)["text_normalized"]
        .to_list()
    )
    fp32, fp32_rate = run_classifier(texts, config, quantize_int8=False, num_threads=num_threads)
    int8, int8_rate = run_classifier(texts, config, quantize_int8=True, num_threads=num_threads)
    n_agree = sum(a[0] == b[0] for a, b in zip(fp32, int8, strict=True))
    low, high = calculate_wilson_interval(n_agree, len(texts))
    mean_gap = sum(abs(a[1] - b[1]) for a, b in zip(fp32, int8, strict=True)) / len(texts)
    logger.info("Amostra: %d tweet(s).", len(texts))
    logger.info(
        "Concordância de rótulos: %.2f%% (IC 95%%: %.2f%%-%.2f%%).",
        100 * n_agree / len(texts),
        100 * low,
        100 * high,
    )
    logger.info("Diferença absoluta média de confiança: %.4f.", mean_gap)
    logger.info(
        "Vazão: fp32 %.1f tweets/s | int8 %.1f tweets/s (%.2fx).",
        fp32_rate,
        int8_rate,
        int8_rate / fp32_rate,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
