"""Mede a concordância e o ganho de velocidade da quantização int8 do rotulador do Hugging Face.

Rotula uma amostra do ``gold_openai`` (texto normalizado e rótulo de referência do LLM) com o
modelo em ``float32`` e com a quantização dinâmica int8 (somente CPU) e imprime: concordância
entre as variantes (com IC 95% de Wilson), diferença média de confiança, vazão (tweets/s),
distribuição de classes e Kappa de Cohen de cada variante contra o gold. Use antes de rotular o
corpus inteiro com ``quantize_int8: true`` em ``configs/labeling.yaml``. Só dados agregados são
impressos (LGPD) e nenhum arquivo é modificado.

O script termina com código 1 quando a variante int8 está degradada: a queda do Kappa contra o
gold passa de ``--max-kappa-drop`` ou uma única classe passa de ``--max-class-share`` dos
rótulos (colapso para uma classe, como o de 96% "neutro" já observado com int8).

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
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import polars as pl
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config.logging import configure_logging
from config.paths import load_project_paths
from io_utils.yaml import read_yaml
from labeling.huggingface import open_huggingface_classifier

logger = logging.getLogger(__name__)

Z_95 = 1.96
UNDEFINED_LABEL = "indefinido"


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Interpreta os argumentos de linha de comando do script."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-n", "--sample-size", type=int, default=2000, help="Tweets da amostra.")
    parser.add_argument("-s", "--seed", type=int, default=42, help="Semente da amostra.")
    parser.add_argument(
        "-t", "--num-threads", default="auto", help="Threads de CPU ('auto' ou inteiro)."
    )
    parser.add_argument(
        "--max-kappa-drop",
        type=float,
        default=0.05,
        help="Queda máxima aceita do Kappa contra o gold, de int8 em relação a float32.",
    )
    parser.add_argument(
        "--max-class-share",
        type=float,
        default=0.90,
        help="Proporção máxima aceita de uma única classe nos rótulos de int8.",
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


def summarize_variant(name: str, labels: list[str], reference: list[str]) -> tuple[float, float]:
    """Registra distribuição de classes e Kappa de uma variante contra o gold.

    Returns
    -------
    tuple[float, float]
        Kappa de Cohen contra o gold e proporção da classe mais frequente.
    """
    counts = Counter(labels)
    shares = {label: count / len(labels) for label, count in sorted(counts.items())}
    kappa = float(cohen_kappa_score(labels, reference))
    agreement = sum(a == b for a, b in zip(labels, reference, strict=True)) / len(labels)
    distribution = ", ".join(f"{label} {100 * share:.1f}%" for label, share in shares.items())
    logger.info(
        "%s: classes [%s] | acordo com o gold %.1f%% | kappa %.3f",
        name,
        distribution,
        100 * agreement,
        kappa,
    )
    return kappa, max(shares.values())


def main(argv: Sequence[str] | None = None) -> int:
    """Executa a comparação fp32 x int8 e imprime o resumo agregado.

    Returns
    -------
    int
        0 quando a variante int8 é aceitável; 1 quando está degradada.
    """
    args = parse_arguments(argv)
    configure_logging()
    # O logger do script não é pacote de primeira parte (root em WARNING): sem isto, o resumo
    # (nível INFO) seria descartado em silêncio.
    logger.setLevel(logging.INFO)
    paths = load_project_paths()
    config = read_yaml(ROOT / "configs" / "labeling.yaml")["huggingface"]
    num_threads = int(args.num_threads) if str(args.num_threads).isdigit() else args.num_threads
    gold = (
        pl.read_parquet(paths.gold_openai_file, columns=["text_normalized", "sentiment_label"])
        .drop_nulls()
        .filter(pl.col("sentiment_label") != UNDEFINED_LABEL)
    )
    sample = gold.sample(n=min(args.sample_size, gold.height), seed=args.seed)
    texts = sample["text_normalized"].to_list()
    reference = sample["sentiment_label"].to_list()
    fp32, fp32_rate = run_classifier(texts, config, quantize_int8=False, num_threads=num_threads)
    int8, int8_rate = run_classifier(texts, config, quantize_int8=True, num_threads=num_threads)
    n_agree = sum(a[0] == b[0] for a, b in zip(fp32, int8, strict=True))
    low, high = calculate_wilson_interval(n_agree, len(texts))
    mean_gap = sum(abs(a[1] - b[1]) for a, b in zip(fp32, int8, strict=True)) / len(texts)
    logger.info("Amostra: %d tweet(s) do gold_openai.", len(texts))
    logger.info(
        "Concordância fp32 x int8: %.2f%% (IC 95%%: %.2f%%-%.2f%%).",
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
    kappa_fp32, _ = summarize_variant("fp32", [p[0] for p in fp32], reference)
    kappa_int8, top_share = summarize_variant("int8", [p[0] for p in int8], reference)
    degraded = (kappa_fp32 - kappa_int8) > args.max_kappa_drop or top_share > args.max_class_share
    if degraded:
        logger.error(
            "int8 DEGRADADO: queda de kappa %.3f (máx. %.3f) e classe dominante %.1f%% "
            "(máx. %.1f%%). Use quantize_int8: false em configs/labeling.yaml.",
            kappa_fp32 - kappa_int8,
            args.max_kappa_drop,
            100 * top_share,
            100 * args.max_class_share,
        )
        return 1
    logger.info("int8 dentro dos limites: pode ser usado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
