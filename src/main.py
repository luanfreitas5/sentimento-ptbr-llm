"""Ponto de entrada único do pipeline de análise de sentimentos pt-BR.

Composição raiz do projeto (ver CLAUDE.md, "Clean Architecture"): monta a
infraestrutura de configuração (``src/config/``) e resolve, para cada
estágio registrado em ``src/pipelines/workflow.py``, os argumentos que o
próprio estágio não pode assumir sozinho por design (ver docstrings de
``src/pipelines/ingestion.py``/``labeling.py``, que injetam a coleta de
dados e os rotuladores por parâmetro para permanecerem testáveis sem rede
nem credenciais). Cada etapa lê seus dados de entrada dos artefatos já
gravados em disco pela etapa anterior (``configs/paths.yaml``).

Uso
---
    uv run python src/main.py --stage <nome_da_etapa>
    uv run python src/main.py --stage all

Ver ``make help`` para os alvos pré-configurados (um por etapa) e
``configs/config.yaml -> stages`` para a lista/ordem canônica de estágios.

Lacunas conhecidas (ver ``_build_ingestion_stage_kwargs``): a etapa ``ingestion``
exige um adaptador de scraping que este projeto não implementa como módulo
próprio (``src/data/collector.py``); por isso, recebe a função de coleta via
caminho pontilhado (``--scrape-func``), informado pelo operador da execução.
"""

from __future__ import annotations

import argparse
import importlib
import logging
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from config.constants import CONFIG_FILE_NAMES
from config.environment import configure_environment_variables, configure_reproducibility
from config.logging import configure_logging
from config.paths import CONFIGS_DIR, ProjectPaths, load_project_paths
from config.settings import GeneralConfig, Settings, create_settings, load_general_config
from constants.labels import (
    GOLD_SOURCE_NAMES,
    HUGGINGFACE_SECONDARY_SOURCE,
    HUGGINGFACE_SOURCE,
    LABEL_SOURCE_NAMES,
)
from data.bronze_catalog import BRONZE_CATALOG_FILE_NAME
from data.loader import load_labeled_corpus, load_training_example_dataset
from diagnostics.targets import TARGET_NAMES
from exceptions.configuration import InvalidConfigurationError
from hypothesaes.llm_api import LLM_PROVIDER_NAMES
from hypothesaes.utils import load_prompt_template
from io_utils.yaml import read_yaml
from labeling.extra_sources import EXTRA_SOURCE_PREFIX, read_extra_model_configs
from labeling.huggingface import open_huggingface_classifier
from labeling.openai_labeler import create_openai_batch_classifier
from models.persistence import load_classifier
from pipelines.diagnostics_analysis import DIAGNOSTICS_GOLD_CHOICES, DIAGNOSTICS_STEPS
from pipelines.features import TFIDF_VECTORIZER_FILE_NAME
from pipelines.hypotheses import HYPOTHESES_MODES
from pipelines.labeling import LabelingSource
from pipelines.training_classical import DEFAULT_CLASSICAL_MODEL_NAMES
from pipelines.training_deep_learning import DEFAULT_DEEP_LEARNING_MODEL_NAMES
from pipelines.training_llm import DEFAULT_LLM_MODEL_NAMES
from pipelines.training_transformer import DEFAULT_TRANSFORMER_MODEL_NAMES
from pipelines.workflow import STAGE_REGISTRY, run_pipeline_stage

logger = logging.getLogger(__name__)

_ALL_STAGES_OPTION = "all"
_STAGE_CHOICES: tuple[str, ...] = (*STAGE_REGISTRY, _ALL_STAGES_OPTION)
_ALL_SOURCES_OPTION = "all"
_ALL_SAMPLE_OPTION = "all"
_EXTRA_SOURCES_OPTION = "huggingface_extra"
_LOG_LEVEL_CHOICES: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

# Mapeia cada modelo de deep learning/Transformer para a seção/subseção
# correspondente em `configs/model_params.yaml` (os nomes não coincidem:
# "lstm"/"cnn" ficam em `deep_learning.recurrent`/`deep_learning.convolutional`).
_DEEP_LEARNING_MODEL_PARAM_KEYS: dict[str, tuple[str, str]] = {
    "lstm": ("deep_learning", "recurrent"),
    "cnn": ("deep_learning", "convolutional"),
}
_TRANSFORMER_MODEL_PARAM_KEYS: dict[str, tuple[str, str]] = {
    "bertimbau": ("transformers", "bertimbau"),
    "roberta": ("transformers", "roberta"),
    "distilbert": ("transformers", "distilbert"),
}


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Constrói e interpreta os argumentos de linha de comando do pipeline.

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
    >>> parse_arguments(["--stage", "preprocessing"]).stage
    'preprocessing'
    """
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Orquestra as etapas do pipeline de análise de sentimentos pt-BR.",
    )
    parser.add_argument(
        "-s",
        "--stage",
        required=True,
        choices=_STAGE_CHOICES,
        help=(
            "Nome da etapa a executar (ver `configs/config.yaml -> stages`), "
            "ou 'all' para o workflow completo, na ordem configurada."
        ),
    )
    parser.add_argument(
        "-l",
        "--log-level",
        default=None,
        type=str.upper,
        choices=_LOG_LEVEL_CHOICES,
        help="Sobrescreve o nível de log de `configs/logging.yaml`.",
    )
    parser.add_argument(
        "-r",
        "--random-seed",
        type=int,
        default=None,
        help="Sobrescreve a semente de reprodutibilidade de `configs/config.yaml`.",
    )
    parser.add_argument(
        "-w",
        "--max-workers",
        type=int,
        default=None,
        help=(
            "Número máximo de threads/processos paralelos (etapas "
            "`ingestion`/`preprocessing`/`hypotheses`; na etapa `labeling`, "
            "sobrescreve `configs/labeling.yaml -> openai.n_workers`, dos gold sets)."
        ),
    )
    parser.add_argument(
        "-p",
        "--portuguese-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Aplica (padrão) ou desliga (--no-portuguese-filter) os filtros de idioma "
            "português da etapa `preprocessing` (metadado `language` e heurística)."
        ),
    )
    parser.add_argument(
        "-b",
        "--use-bronze-catalog",
        action="store_true",
        help=(
            "Etapa `preprocessing`: processa só os arquivos selecionados em "
            "`data/silver/bronze_catalog.parquet` (gere com `scripts/rank_bronze_files.py`), "
            "descartando `tweet_id` repetidos entre arquivos."
        ),
    )
    parser.add_argument(
        "-m",
        "--model-names",
        default=None,
        metavar="MODELO1,MODELO2,...",
        help=(
            "Lista de modelos separados por vírgula (etapas `training_classical`/"
            "`training_deep_learning`/`training_transformer`/`training_llm`/`evaluate`); "
            "usa o padrão da etapa quando omitido."
        ),
    )
    parser.add_argument(
        "-t",
        "--track-with-mlflow",
        action="store_true",
        help="Habilita o rastreamento MLflow nas etapas de treino.",
    )
    parser.add_argument(
        "-L",
        "--label-source",
        default=_ALL_SOURCES_OPTION,
        type=_parse_label_source,
        help=(
            "Fonte(s) de rotulagem da etapa `labeling`: `huggingface` (modelo do Hugging Face, "
            "todos os tweets), `huggingface_secondary` (segundo modelo do Hugging Face, todos "
            "os tweets), `huggingface_extra` (todos os modelos adicionais de "
            "`labeling.yaml -> huggingface_extra`) ou `huggingface_extra:<modelo>` (um só), "
            "`gold_openai` (gpt-6-luna) e `gold_unb` (UnB-Llama-3.3-70B-Instruct) — gold sets "
            "via API, sobre uma amostra do corpus — ou `all` (todas, em sequência)."
        ),
    )
    parser.add_argument(
        "-n",
        "--label-sample-size",
        default=None,
        type=_parse_label_sample_size,
        metavar="N|all",
        help=(
            "Quantos tweets rotular nas fontes `huggingface_secondary`, `huggingface_extra` e "
            "gold sets (`gold_openai`/`gold_unb`) da etapa `labeling`: `all` (corpus inteiro) "
            "ou um inteiro N (amostra de N tweets, mesma semente). Omitido, usa "
            "`labeling.yaml -> gold_sets.sample_size`. Não afeta o `huggingface` primário."
        ),
    )
    parser.add_argument(
        "-f",
        "--scrape-func",
        default=None,
        metavar="MODULO:FUNCAO",
        help=(
            "Caminho pontilhado para a função de coleta por consulta (etapa "
            "`ingestion`), ex.: 'meu_pacote.coleta:coletar_por_termo'."
        ),
    )
    parser.add_argument(
        "-q",
        "--queries",
        nargs="+",
        default=None,
        metavar="CONSULTA",
        help="Consultas de coleta (etapa `ingestion`), ex.: --queries termo1 termo2.",
    )
    parser.add_argument(
        "-g",
        "--group-by-author",
        action="store_true",
        help=(
            "Etapa `features`: particiona sem repartir autores (usa "
            "`data/silver/autores_pseudonimizados.parquet`; veja "
            "`scripts/run_tweets_data_pipeline.py --steps pseudonymize-authors`)."
        ),
    )
    parser.add_argument(
        "-d",
        "--drop-cross-split-duplicates",
        action="store_true",
        help="Etapa `features`: remove do treino/validação textos que também estão no teste.",
    )
    parser.add_argument(
        "-k",
        "--skip-hypotheses",
        action="store_true",
        help="Dispensa a etapa `hypotheses` (útil em `--stage all` sem LLM/GPU).",
    )
    parser.add_argument(
        "-F",
        "--force-hypotheses",
        action="store_true",
        help=(
            "Refaz todos os pares da etapa `hypotheses` (modo `disagreement`), ignorando os "
            "resumos já concluídos em `reports/metrics/hipoteses_*.json`."
        ),
    )
    parser.add_argument(
        "-M",
        "--hypotheses-models",
        nargs="+",
        default=None,
        metavar="MODELO",
        help=(
            "Restringe os modelos do Hugging Face da etapa `hypotheses` (modo `disagreement`): "
            "nome completo (ex.: huggingface_extra:FinBERT-PT-BR) ou só o sufixo (FinBERT-PT-BR). "
            "Padrão: todos."
        ),
    )
    parser.add_argument(
        "-G",
        "--hypotheses-golds",
        nargs="+",
        default=None,
        metavar="GOLD",
        help=(
            "Restringe os gold sets da etapa `hypotheses` (modo `disagreement`), "
            "ex.: gold_openai. Padrão: todos."
        ),
    )
    parser.add_argument(
        "-H",
        "--hypotheses-mode",
        default="disagreement",
        choices=HYPOTHESES_MODES,
        help=(
            "Modo da etapa `hypotheses`: `disagreement` (discordância/incerteza entre o Hugging "
            "Face e cada gold set), `patterns` (padrões e inconsistências nos rótulos de baixa "
            "confiança) ou `diagnostics` (gate de sanidade, validação e comparação de prompts; "
            "ver `--diagnostics-*`)."
        ),
    )
    parser.add_argument(
        "-a",
        "--skip-ablation",
        action="store_true",
        help="Dispensa a ablação do pipeline clássico na etapa `evaluate`.",
    )
    parser.add_argument(
        "-e",
        "--hypothesaes-evaluate",
        action="store_true",
        help=(
            "Habilita a avaliação das hipóteses num holdout via LLM (etapa "
            "`hypotheses`, modo `patterns`); sobrescreve `configs/hypothesaes.yaml -> "
            "evaluation.enabled` apenas para ligar (nunca desliga)."
        ),
    )
    parser.add_argument(
        "-D",
        "--dry-run",
        action="store_true",
        help=(
            "Apenas estima nº de chamadas de LLM, tokens e custo, sem rede, embeddings, SAE "
            "ou MLflow (etapa `hypotheses`, modo `diagnostics`)."
        ),
    )
    parser.add_argument(
        "-S",
        "--diagnostics-step",
        default="hypotheses",
        choices=DIAGNOSTICS_STEPS,
        help=(
            "Passo do modo `diagnostics` da etapa `hypotheses`: `hypotheses` (gate de sanidade "
            "+ hipóteses), "
            "`validation` (holdout com Bonferroni + amostra para rotulagem) ou "
            "`comparison` (prompts v1 vs v2 no gold)."
        ),
    )
    parser.add_argument(
        "-T",
        "--diagnostics-target",
        default="disagreement",
        choices=TARGET_NAMES,
        help=(
            "Alvo de diagnóstico (etapa `hypotheses`, modo `diagnostics`, passos "
            "`hypotheses`/`validation`)."
        ),
    )
    parser.add_argument(
        "-C",
        "--diagnostics-model-column",
        default=None,
        metavar="LAB_MODELO",
        help=(
            "Coluna `lab_<modelo>` dos alvos `pseudo_label`/`gold_error`; por padrão, a de "
            "`configs/diagnostics.yaml -> targets`."
        ),
    )
    parser.add_argument(
        "-B",
        "--diagnostics-label",
        default=None,
        metavar="CLASSE",
        help="Classe positiva do alvo `pseudo_label` (one-vs-rest); por padrão, a do YAML.",
    )
    parser.add_argument(
        "-c",
        "--diagnostics-corpus",
        type=Path,
        default=None,
        help=(
            "Parquet já no contrato de diagnóstico (obrigatório para `gold_error`: predições "
            "sobre o gold); por padrão adapta o corpus rotulado."
        ),
    )
    parser.add_argument(
        "-O",
        "--diagnostics-gold",
        default=GOLD_SOURCE_NAMES[0],
        choices=DIAGNOSTICS_GOLD_CHOICES,
        help="Gold set do passo `comparison` (etapa `hypotheses`, modo `diagnostics`).",
    )
    return parser.parse_args(argv)


def _import_callable_from_dotted_path(dotted_path: str) -> Callable[..., Any]:
    """Importa um objeto chamável a partir de um caminho ``modulo.submodulo:funcao``.

    Parameters
    ----------
    dotted_path : str
        Caminho no formato ``modulo.submodulo:atributo``.

    Returns
    -------
    Callable[..., Any]
        Objeto chamável importado.

    Raises
    ------
    InvalidConfigurationError
        Se ``dotted_path`` não seguir o formato esperado.

    Examples
    --------
    >>> _import_callable_from_dotted_path("json:dumps")  # doctest: +SKIP
    """
    module_path, separator, attribute_name = dotted_path.partition(":")
    if not separator or not attribute_name:
        raise InvalidConfigurationError(
            f"caminho pontilhado inválido (esperado 'modulo:funcao'): '{dotted_path}'"
        )
    module = importlib.import_module(module_path)
    return getattr(module, attribute_name)


def _parse_model_names(raw_value: str | None) -> tuple[str, ...] | None:
    """Converte a lista de modelos separada por vírgula de ``--model-names``.

    Parameters
    ----------
    raw_value : str | None
        Valor bruto de ``--model-names`` (ex.: ``"svm,naive_bayes"``).

    Returns
    -------
    tuple[str, ...] | None
        Nomes de modelo, ou ``None`` se ``raw_value`` for ``None``.

    Examples
    --------
    >>> _parse_model_names("svm, naive_bayes")
    ('svm', 'naive_bayes')
    """
    if raw_value is None:
        return None
    return tuple(name.strip() for name in raw_value.split(",") if name.strip())


def _load_split_texts(path: Path) -> tuple[list[str], list[str]]:
    """Lê textos e rótulos de uma partição (``treino``/``validacao``/``teste``).

    Parameters
    ----------
    path : Path
        Caminho do Parquet da partição (``ProjectPaths.*_corpus_file``).

    Returns
    -------
    tuple[list[str], list[str]]
        Textos normalizados e rótulos de sentimento, na mesma ordem.
    """
    corpus = load_training_example_dataset(path)
    return corpus["text"].to_list(), corpus["sentiment_label"].to_list()


def _load_classical_split_arrays(
    paths: ProjectPaths,
) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Carrega as matrizes TF-IDF de treino e validação para os modelos clássicos.

    Aplica o vetorizador ajustado no treino pela etapa ``features``
    (``models/checkpoints/tfidf_vectorizer.joblib``) aos textos das duas partições,
    de modo que treino, validação e teste (``evaluate``) compartilham o mesmo vocabulário
    e nenhuma informação de validação/teste vaza para o ajuste.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto (``configs/paths.yaml``).

    Returns
    -------
    tuple[np.ndarray, list[str], np.ndarray, list[str]]
        ``X_train``, ``y_train``, ``X_val`` e ``y_val``.

    Examples
    --------
    >>> _load_classical_split_arrays(paths)  # doctest: +SKIP
    """
    vectorizer = load_classifier(paths.models_checkpoints_dir / TFIDF_VECTORIZER_FILE_NAME)
    train_texts, y_train = _load_split_texts(paths.training_corpus_file)
    val_texts, y_val = _load_split_texts(paths.validation_corpus_file)
    return vectorizer.transform(train_texts), y_train, vectorizer.transform(val_texts), y_val


def _build_ingestion_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de :func:`pipelines.ingestion.run_ingestion_stage`.

    A coleta em si (chamadas de rede) é responsabilidade do chamador por
    design (ver ``src/data/downloader.py``), então ``--scrape-func`` e
    ``--queries`` são obrigatórios nesta etapa.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada (``configs/config.yaml``), não utilizada
        diretamente nesta etapa.
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente
        nesta etapa.
    args : argparse.Namespace
        Argumentos de linha de comando.

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para :func:`pipelines.ingestion.run_ingestion_stage`.

    Raises
    ------
    InvalidConfigurationError
        Se ``--scrape-func`` ou ``--queries`` não forem informados.
    """
    del general_config, settings
    if args.scrape_func is None or not args.queries:
        raise InvalidConfigurationError(
            "a etapa 'ingestion' exige '--scrape-func' e '--queries': o projeto não "
            "acopla a coleta a um provedor específico (ver src/data/downloader.py); "
            "informe uma função de coleta própria (ex.: um adaptador twscrape)."
        )
    return {
        "paths": paths,
        "scrape_func": _import_callable_from_dotted_path(args.scrape_func),
        "queries": args.queries,
        "max_workers": args.max_workers,
    }


def _build_preprocessing_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de :func:`pipelines.preprocessing.run_preprocessing_stage`.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada, não utilizada diretamente nesta etapa.
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente
        nesta etapa.
    args : argparse.Namespace
        Argumentos de linha de comando (``--max-workers``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para :func:`pipelines.preprocessing.run_preprocessing_stage`.
    """
    del general_config, settings
    return {
        "paths": paths,
        "max_workers": args.max_workers,
        "apply_portuguese_filter": args.portuguese_filter,
        "bronze_catalog_path": (
            paths.data_silver_dir / BRONZE_CATALOG_FILE_NAME if args.use_bronze_catalog else None
        ),
    }


def _resolve_active_llm_provider(llm_config: dict[str, Any]) -> str:
    """Valida e retorna ``configs/llm.yaml -> active_provider``.

    Provedor usado pelo HypotheSAEs (etapa ``hypotheses``); a
    rotulagem dos tweets (etapa ``labeling``) tem configuração própria em
    ``configs/labeling.yaml``.

    Parameters
    ----------
    llm_config : dict[str, Any]
        Conteúdo de ``configs/llm.yaml``.

    Returns
    -------
    str
        ``"openai"`` ou ``"ollama"``.

    Raises
    ------
    InvalidConfigurationError
        Se ``active_provider`` não for um de :data:`hypothesaes.llm_api.LLM_PROVIDER_NAMES`.
    """
    provider = llm_config["active_provider"]
    if provider not in LLM_PROVIDER_NAMES:
        raise InvalidConfigurationError(
            f"configs/llm.yaml -> active_provider inválido: '{provider}'. "
            f"Valores aceitos: {list(LLM_PROVIDER_NAMES)}"
        )
    return provider


def _parse_label_source(value: str) -> str:
    """Valida ``--label-source``: fonte conhecida, ``huggingface_extra[:<modelo>]`` ou ``all``."""
    valid = (*LABEL_SOURCE_NAMES, _EXTRA_SOURCES_OPTION, _ALL_SOURCES_OPTION)
    if value in valid or value.startswith(EXTRA_SOURCE_PREFIX):
        return value
    raise argparse.ArgumentTypeError(
        f"fonte inválida: '{value}' (escolha entre {', '.join(valid)} ou "
        f"{EXTRA_SOURCE_PREFIX}<modelo>)"
    )


def _parse_label_sample_size(value: str) -> int | str:
    """Valida ``--label-sample-size``: ``all`` (corpus inteiro) ou um inteiro positivo."""
    if value.lower() == _ALL_SAMPLE_OPTION:
        return _ALL_SAMPLE_OPTION
    try:
        size = int(value)
    except ValueError:
        size = 0
    if size <= 0:
        raise argparse.ArgumentTypeError(
            f"tamanho de amostra inválido: '{value}' (use `{_ALL_SAMPLE_OPTION}` ou um inteiro > 0)"
        )
    return size


def _resolve_sample_size(args: argparse.Namespace, default: int | None) -> int | None:
    """Resolve o tamanho da amostra de uma fonte secundária ou gold.

    Parameters
    ----------
    args : argparse.Namespace
        Argumentos de linha de comando (``--label-sample-size``).
    default : int | None
        Tamanho vindo do YAML (``None`` rotula o corpus inteiro).

    Returns
    -------
    int | None
        ``None`` para rotular todo o corpus; caso contrário, o nº de tweets da amostra.
    """
    requested = getattr(args, "label_sample_size", None)
    if requested is None:
        return default
    return None if requested == _ALL_SAMPLE_OPTION else int(requested)


def _read_sampling_config(gold_config: dict[str, Any]) -> tuple[float, int]:
    """Lê ``gold_sets.sampling``: fração aleatória e faixas de confiança da amostra híbrida."""
    sampling = gold_config.get("sampling", {})
    return float(sampling.get("random_fraction", 1.0)), int(sampling.get("confidence_bins", 3))


def _build_huggingface_source(
    labeling_config: dict[str, Any],
    settings: Settings,
    source_name: str = HUGGINGFACE_SOURCE,
    hf_config: dict[str, Any] | None = None,
    args: argparse.Namespace | None = None,
) -> LabelingSource:
    """Monta uma fonte do Hugging Face, carregada só quando executada.

    O ``huggingface`` (primário) rotula todos os tweets e é o único que alimenta as etapas
    seguintes. O secundário e os adicionais, que só entram em consenso e comparação (restritos
    à amostra dos gold sets), rotulam apenas essa amostra quando ``gold_sample_only`` é
    verdadeiro (padrão deles); ``--label-sample-size`` sobrescreve isso (``all`` rotula o
    corpus inteiro; um inteiro define o tamanho da amostra). Os lotes são agrupados por
    comprimento, com orçamento de caracteres (``max_padded_chars``) e dois lotes em paralelo
    (``parallel_batches``) para sobrepor a tokenização à inferência.
    """
    resolved_config: dict[str, Any] = (
        hf_config if hf_config is not None else labeling_config[source_name]
    )
    gold_config = labeling_config["gold_sets"]
    is_primary = source_name == HUGGINGFACE_SOURCE
    quantize_int8 = bool(resolved_config.get("quantize_int8", False))
    sample_only = bool(resolved_config.get("gold_sample_only", not is_primary)) and not is_primary
    default_sample_size = gold_config["sample_size"] if sample_only else None
    sample_size = (
        default_sample_size
        if is_primary or args is None
        else _resolve_sample_size(args, default_sample_size)
    )
    return LabelingSource(
        name=source_name,
        # a quantização muda as probabilidades: entra no nome (e, portanto, no checkpoint)
        model_name=(
            f"{resolved_config['model']}@{resolved_config['revision']}"
            f"{'+int8dyn' if quantize_int8 else ''}"
        ),
        # classificador encoder ajustado: não usa prompt nem amostragem (determinístico)
        prompt_name="nenhum",
        prompt_template="",
        temperature=0.0,
        batch_size=resolved_config["batch_size"],
        open_classifier=partial(
            open_huggingface_classifier,
            model_name=resolved_config["model"],
            device=resolved_config["device"],
            dtype=resolved_config["dtype"],
            token=settings.huggingface_token,
            revision=resolved_config["revision"],
            max_input_tokens=resolved_config["max_input_tokens"],
            quantize_int8=quantize_int8,
            num_threads=resolved_config.get("num_threads"),
        ),
        n_parallel_batches=resolved_config.get("parallel_batches", 2),
        deduplicate_texts=True,
        sample_size=sample_size,
        sample_seed=gold_config["random_state"],
        random_fraction=_read_sampling_config(gold_config)[0],
        confidence_bins=_read_sampling_config(gold_config)[1],
        sort_by_length=True,
        max_padded_chars=resolved_config.get("max_padded_chars"),
    )


def _build_gold_source(
    source_name: str, labeling_config: dict[str, Any], args: argparse.Namespace
) -> LabelingSource:
    """Monta um gold set (``gold_openai``/``gold_unb``): amostra do corpus rotulada via API."""
    oa_config = labeling_config["openai"]
    gold_config = labeling_config["gold_sets"]
    model_config = gold_config[source_name.removeprefix("gold_")]
    prompt_name = labeling_config["prompt_name"]
    prompt_template = load_prompt_template(prompt_name)
    response_mode = oa_config.get("response_mode", "json")
    tweets_per_request = oa_config.get("tweets_per_request", 1)
    reasoning_effort = model_config.get("reasoning_effort")
    # Os modos rápidos e o esforço de raciocínio mudam a resposta: entram no hash do
    # checkpoint (o padrão `json` + 1 tweet/requisição sem raciocínio não altera o hash).
    fingerprint_suffix = ""
    if (response_mode, tweets_per_request) != ("json", 1):
        fingerprint_suffix += (
            f"\n#response_mode={response_mode};tweets_per_request={tweets_per_request}"
        )
    if reasoning_effort is not None:
        fingerprint_suffix += f"\n#reasoning_effort={reasoning_effort}"
    max_tokens = model_config.get("max_tokens") or oa_config["max_tokens"]
    classifier = create_openai_batch_classifier(
        prompt_template,
        model=model_config["model"],
        temperature=oa_config["temperature"],
        max_tokens=max_tokens,
        max_retries=oa_config["max_retries"],
        max_rate_limit_retries=oa_config["max_rate_limit_retries"],
        n_workers=args.max_workers or oa_config["n_workers"],
        requests_per_minute=oa_config["requests_per_minute"],
        request_timeout_seconds=oa_config["request_timeout_seconds"],
        response_mode=response_mode,
        tweets_per_request=tweets_per_request,
        reasoning_effort=reasoning_effort,
    )
    return LabelingSource(
        name=source_name,
        model_name=model_config["model"],
        prompt_name=prompt_name,
        prompt_template=prompt_template + fingerprint_suffix,
        temperature=oa_config["temperature"],
        batch_size=oa_config["batch_size"],
        open_classifier=lambda: nullcontext(classifier),
        n_parallel_batches=oa_config.get("parallel_batches", 1),
        sample_size=_resolve_sample_size(args, gold_config["sample_size"]),
        sample_seed=gold_config["random_state"],
        random_fraction=_read_sampling_config(gold_config)[0],
        confidence_bins=_read_sampling_config(gold_config)[1],
        reasoning_effort=reasoning_effort,
    )


def _resolve_requested_sources(
    label_source: str, extra_configs: dict[str, dict[str, Any]]
) -> tuple[str, ...]:
    """Expande ``--label-source`` nos nomes das fontes a executar.

    Parameters
    ----------
    label_source : str
        Valor de ``--label-source`` (fonte, ``huggingface_extra[:<modelo>]`` ou ``all``).
    extra_configs : dict[str, dict[str, Any]]
        Modelos adicionais configurados em ``labeling.yaml``, indexados pelo nome da fonte.

    Returns
    -------
    tuple[str, ...]
        Nomes das fontes pedidas.

    Raises
    ------
    InvalidConfigurationError
        Se o valor pedir um modelo adicional ausente de ``labeling.yaml``.
    """
    if label_source == _ALL_SOURCES_OPTION:
        requested = (*LABEL_SOURCE_NAMES, *extra_configs)
    elif label_source == _EXTRA_SOURCES_OPTION:
        requested = tuple(extra_configs)
    else:
        requested = (label_source,)
    unknown = [
        name
        for name in requested
        if name.startswith(EXTRA_SOURCE_PREFIX) and name not in extra_configs
    ]
    if unknown:
        raise InvalidConfigurationError(
            f"modelo adicional ausente de labeling.yaml -> huggingface_extra: {unknown}; "
            f"configurados: {list(extra_configs)}"
        )
    return requested


def _build_labeling_sources(
    labeling_config: dict[str, Any], settings: Settings, args: argparse.Namespace
) -> list[LabelingSource]:
    """Monta as fontes de rotulagem pedidas em ``--label-source``.

    O modelo do Hugging Face só é carregado quando a fonte é executada (e a GPU é liberada ao
    fim dela); o cliente da API usa a chave de ``OPENAI_KEY`` (``.env``), lida sob demanda.

    Parameters
    ----------
    labeling_config : dict[str, Any]
        Conteúdo de ``configs/labeling.yaml``.
    settings : Settings
        Configurações sensíveis ao ambiente (``huggingface_token``).
    args : argparse.Namespace
        Argumentos de linha de comando (``--label-source``, ``--max-workers``).

    Returns
    -------
    list[LabelingSource]
        Fontes a executar, na ordem ``huggingface`` -> ``huggingface_secondary`` -> modelos
        adicionais -> ``gold_openai`` -> ``gold_unb``.

    Raises
    ------
    InvalidConfigurationError
        Se ``--label-source`` pedir um modelo adicional ausente de ``labeling.yaml``.
    """
    extra_configs = read_extra_model_configs(labeling_config)
    requested = _resolve_requested_sources(args.label_source, extra_configs)
    sources: list[LabelingSource] = []
    sources.extend(
        _build_huggingface_source(labeling_config, settings, name, args=args)
        for name in (HUGGINGFACE_SOURCE, HUGGINGFACE_SECONDARY_SOURCE)
        if name in requested
    )
    sources.extend(
        _build_huggingface_source(labeling_config, settings, name, extra_configs[name], args=args)
        for name in extra_configs
        if name in requested
    )
    sources.extend(
        _build_gold_source(name, labeling_config, args)
        for name in GOLD_SOURCE_NAMES
        if name in requested
    )
    return sources


def _build_labeling_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de :func:`pipelines.labeling.run_labeling_stage`.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada, não utilizada diretamente nesta etapa.
    settings : Settings
        Configurações sensíveis ao ambiente (``huggingface_token``).
    args : argparse.Namespace
        Argumentos de linha de comando (``--label-source``, ``--max-workers``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para :func:`pipelines.labeling.run_labeling_stage`.
    """
    del general_config
    labeling_config = read_yaml(CONFIGS_DIR / CONFIG_FILE_NAMES["labeling"])
    return {
        "paths": paths,
        "sources": _build_labeling_sources(labeling_config, settings, args),
        "human_validation_sample_size": labeling_config["human_validation"]["sample_size"],
        "low_confidence_threshold": labeling_config["confidence"]["low_confidence_threshold"],
        "minimum_kappa": labeling_config["validation"]["minimum_agreement"],
    }


def _build_features_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de :func:`pipelines.features.run_features_stage`.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada (``configs/config.yaml -> data_split``).
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente
        nesta etapa.
    args : argparse.Namespace
        Argumentos de linha de comando (``--random-seed``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para :func:`pipelines.features.run_features_stage`.
    """
    del settings
    random_seed = (
        args.random_seed if args.random_seed is not None else general_config.data_split.random_state
    )
    return {
        "paths": paths,
        "test_size": general_config.data_split.test_size,
        "validation_size": general_config.data_split.validation_size,
        "random_seed": random_seed,
        "group_by_author": args.group_by_author,
        "drop_cross_split_duplicates": args.drop_cross_split_duplicates,
    }


def _build_training_classical_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de :func:`pipelines.training_classical.run_training_classical_stage`.

    ``X_train``/``X_val`` são as matrizes TF-IDF produzidas pelo vetorizador ajustado no treino
    (etapa ``features``); a validação alimenta as métricas de cada modelo, nunca o ajuste.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada, não utilizada diretamente nesta etapa.
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente
        nesta etapa.
    args : argparse.Namespace
        Argumentos de linha de comando (``--model-names``, ``--track-with-mlflow``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para
        :func:`pipelines.training_classical.run_training_classical_stage`.
    """
    del general_config, settings
    X_train, y_train, X_val, y_val = _load_classical_split_arrays(paths)  # noqa: N806
    model_params = read_yaml(CONFIGS_DIR / CONFIG_FILE_NAMES["model_params"])["classical"]
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "model_names": _parse_model_names(args.model_names) or DEFAULT_CLASSICAL_MODEL_NAMES,
        "model_params": model_params,
        "checkpoints_dir": paths.models_checkpoints_dir,
        "track_with_mlflow": args.track_with_mlflow,
    }


def _build_neural_stage_kwargs(
    paths: ProjectPaths,
    args: argparse.Namespace,
    param_keys: dict[str, tuple[str, str]],
    default_model_names: tuple[str, ...],
) -> dict[str, Any]:
    """Monta os argumentos comuns dos estágios de deep learning e de Transformers.

    ``X_*`` são os textos normalizados de cada partição: cada classificador é responsável pela
    própria tensorização/tokenização (ver ``src/models/``). A validação alimenta a parada
    antecipada e o checkpoint de melhor modelo.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    args : argparse.Namespace
        Argumentos de linha de comando (``--model-names``, ``--track-with-mlflow``).
    param_keys : dict[str, tuple[str, str]]
        Seção/subseção de ``configs/model_params.yaml`` de cada modelo do estágio.
    default_model_names : tuple[str, ...]
        Modelos treinados quando ``--model-names`` é omitido.

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados do estágio de treino neural.
    """
    train_texts, y_train = _load_split_texts(paths.training_corpus_file)
    val_texts, y_val = _load_split_texts(paths.validation_corpus_file)
    model_params_by_section = read_yaml(CONFIGS_DIR / CONFIG_FILE_NAMES["model_params"])
    model_params = {
        model_name: model_params_by_section[section][subsection]
        for model_name, (section, subsection) in param_keys.items()
    }
    return {
        "X_train": train_texts,
        "y_train": y_train,
        "X_val": val_texts,
        "y_val": y_val,
        "model_names": _parse_model_names(args.model_names) or default_model_names,
        "model_params": model_params,
        "checkpoints_dir": paths.models_checkpoints_dir,
        "track_with_mlflow": args.track_with_mlflow,
    }


def _build_training_deep_learning_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de
    :func:`pipelines.training_deep_learning.run_training_deep_learning_stage` (LSTM e CNN).

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada, não utilizada diretamente nesta etapa.
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente nesta etapa.
    args : argparse.Namespace
        Argumentos de linha de comando (``--model-names``, ``--track-with-mlflow``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para
        :func:`pipelines.training_deep_learning.run_training_deep_learning_stage`.
    """
    del general_config, settings
    return _build_neural_stage_kwargs(
        paths, args, _DEEP_LEARNING_MODEL_PARAM_KEYS, DEFAULT_DEEP_LEARNING_MODEL_NAMES
    )


def _build_training_transformer_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de
    :func:`pipelines.training_transformer.run_training_transformer_stage`.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada, não utilizada diretamente nesta etapa.
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente nesta etapa.
    args : argparse.Namespace
        Argumentos de linha de comando (``--model-names``, ``--track-with-mlflow``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para
        :func:`pipelines.training_transformer.run_training_transformer_stage`.
    """
    del general_config, settings
    return _build_neural_stage_kwargs(
        paths, args, _TRANSFORMER_MODEL_PARAM_KEYS, DEFAULT_TRANSFORMER_MODEL_NAMES
    )


def _build_training_llm_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de :func:`pipelines.training_llm.run_training_llm_stage`.

    Exige o servidor Ollama ativo. O limite de textos de validação enviados ao LLM vem de
    ``configs/evaluation.yaml -> evaluate.llm_max_test_samples`` (o mesmo do estágio
    ``evaluate``, para manter o custo previsível).

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada (semente de reprodutibilidade).
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente nesta etapa.
    args : argparse.Namespace
        Argumentos de linha de comando (``--model-names``, ``--random-seed``,
        ``--track-with-mlflow``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para :func:`pipelines.training_llm.run_training_llm_stage`.
    """
    del settings
    train_texts, y_train = _load_split_texts(paths.training_corpus_file)
    val_texts, y_val = _load_split_texts(paths.validation_corpus_file)
    evaluation_config = read_yaml(CONFIGS_DIR / CONFIG_FILE_NAMES["evaluation"])
    return {
        "X_train": train_texts,
        "y_train": y_train,
        "X_val": val_texts,
        "y_val": y_val,
        "model_names": _parse_model_names(args.model_names) or DEFAULT_LLM_MODEL_NAMES,
        "model_params": read_yaml(CONFIGS_DIR / CONFIG_FILE_NAMES["model_params"])["llm"],
        "checkpoints_dir": paths.models_checkpoints_dir,
        "max_validation_samples": evaluation_config["evaluate"]["llm_max_test_samples"],
        "random_seed": _resolve_random_seed(args, general_config),
        "track_with_mlflow": args.track_with_mlflow,
    }


def _resolve_random_seed(args: argparse.Namespace, general_config: GeneralConfig) -> int:
    """Semente efetiva: ``--random-seed`` ou, por padrão, a de ``configs/config.yaml``."""
    if args.random_seed is not None:
        return args.random_seed
    return general_config.reproducibility.random_seed


def _build_evaluate_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de :func:`pipelines.evaluate.run_evaluate_stage`.

    Bootstrap, nível de confiança e significância vêm de ``configs/evaluation.yaml``
    (``uncertainty``/``significance_tests``); a ablação parte dos hiperparâmetros de
    ``classical.logistic_regression`` em ``configs/model_params.yaml``.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada (semente de reprodutibilidade).
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente nesta etapa.
    args : argparse.Namespace
        Argumentos de linha de comando (``--model-names``, ``--skip-ablation``,
        ``--random-seed``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para :func:`pipelines.evaluate.run_evaluate_stage`.
    """
    del settings
    evaluation_config = read_yaml(CONFIGS_DIR / CONFIG_FILE_NAMES["evaluation"])
    classical_params = read_yaml(CONFIGS_DIR / CONFIG_FILE_NAMES["model_params"])["classical"]
    ablation_config = dict(evaluation_config["ablation"])
    ablation_config["model_params"] = {
        **classical_params.get(ablation_config["model"], {}),
        **(ablation_config.get("model_params") or {}),
    }
    return {
        "paths": paths,
        "model_names": _parse_model_names(args.model_names),
        "n_bootstrap": evaluation_config["uncertainty"]["n_bootstrap"],
        "confidence_level": evaluation_config["uncertainty"]["confidence_level"],
        "alpha": evaluation_config["significance_tests"]["alpha"],
        "random_seed": _resolve_random_seed(args, general_config),
        "llm_max_test_samples": evaluation_config["evaluate"]["llm_max_test_samples"],
        "ablation_config": ablation_config,
        "skip_ablation": args.skip_ablation,
        "calibration_config": (
            evaluation_config["calibration"]
            if evaluation_config["calibration"].get("enabled")
            else None
        ),
        "slice_config": (
            evaluation_config["slice_evaluation"]
            if evaluation_config["slice_evaluation"].get("enabled")
            else None
        ),
    }


def _build_report_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de :func:`pipelines.report.run_report_stage` (apenas ``paths``).

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada, não utilizada diretamente nesta etapa.
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente nesta etapa.
    args : argparse.Namespace
        Argumentos de linha de comando, não utilizados diretamente nesta etapa.

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para :func:`pipelines.report.run_report_stage`.
    """
    del general_config, settings, args
    return {"paths": paths}


def _build_comparative_evaluation_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de
    :func:`pipelines.comparative_evaluation.run_comparative_evaluation_stage`.

    A etapa lê ``tweets_data_huggingface`` e os gold sets direto do disco e
    não exige nenhum argumento manual: limiares e bootstrap vêm de
    ``configs/evaluation.yaml -> llm_comparison``.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada, não utilizada diretamente nesta etapa.
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente nesta etapa.
    args : argparse.Namespace
        Argumentos de linha de comando (``--random-seed``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para
        :func:`pipelines.comparative_evaluation.run_comparative_evaluation_stage`.
    """
    del general_config, settings
    config = read_yaml(CONFIGS_DIR / CONFIG_FILE_NAMES["evaluation"])["llm_comparison"]
    return {
        "paths": paths,
        "output_subdir": config["output_subdir"],
        "random_seed": args.random_seed if args.random_seed is not None else config["random_seed"],
        "n_bootstrap": config["n_bootstrap"],
        "confidence_level": config["confidence_level"],
        "top_n_divergences": config["top_n_divergences"],
        "high_confidence_threshold": config["high_confidence_threshold"],
        "low_confidence_threshold": config["low_confidence_threshold"],
        "n_length_bins": config["n_length_bins"],
        "examples_per_transition": config["examples_per_transition"],
    }


def _build_label_consensus_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de :func:`pipelines.label_consensus.run_label_consensus_stage`.

    A etapa lê as bases rotuladas direto do disco; bootstrap e limiares vêm de
    ``configs/evaluation.yaml -> label_consensus``.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada, não utilizada diretamente nesta etapa.
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente nesta etapa.
    args : argparse.Namespace
        Argumentos de linha de comando (``--random-seed``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para :func:`pipelines.label_consensus.run_label_consensus_stage`.
    """
    del general_config, settings
    config = read_yaml(CONFIGS_DIR / CONFIG_FILE_NAMES["evaluation"])["label_consensus"]
    return {
        "paths": paths,
        "output_subdir": config["output_subdir"],
        "random_seed": args.random_seed if args.random_seed is not None else config["random_seed"],
        "n_bootstrap": config["n_bootstrap"],
        "confidence_level": config["confidence_level"],
        "top_n_disputed": config["top_n_disputed"],
    }


def _build_hypothesaes_patterns_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de :func:`pipelines.hypothesaes_analysis.run_hypothesaes_analysis_stage`.

    Usado pelo modo ``patterns`` da etapa ``hypotheses``. O endpoint LLM
    (OpenAI-compatível, modelo ``UnB-Llama-3.3-70B-Instruct``
    por padrão) é resolvido exclusivamente via ``OPENAI_BASE_URL``/
    ``OPENAI_KEY`` (``.env`` — ver ``.env.example``), lidas em tempo de
    chamada por ``hypothesaes.llm_api.create_client``: este é o único
    estágio do projeto (além da rotulagem dos gold sets da etapa ``labeling``)
    que depende desse cliente.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada, não utilizada diretamente nesta etapa.
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente
        nesta etapa. O provedor de LLM (``configs/llm.yaml ->
        active_provider``) escolhe entre o endpoint OpenAI-compatível
        (``OPENAI_BASE_URL``/``OPENAI_KEY``, ``.env``) e o servidor Ollama
        local (``configs/llm.yaml -> backends.ollama.base_url``) — nenhum
        dos dois vem de ``settings.ollama_base_url``.
    args : argparse.Namespace
        Argumentos de linha de comando (``--hypothesaes-evaluate``,
        ``--max-workers``, ``--random-seed``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para
        :func:`pipelines.hypothesaes_analysis.run_hypothesaes_analysis_stage`.
    """
    del general_config, settings
    hypothesaes_config = read_yaml(CONFIGS_DIR / CONFIG_FILE_NAMES["hypothesaes"])
    task_specific_instructions = load_prompt_template(
        hypothesaes_config["llm"]["task_specific_instructions_prompt_name"]
    )
    llm_config = read_yaml(CONFIGS_DIR / CONFIG_FILE_NAMES["llm"])
    llm_provider = _resolve_active_llm_provider(llm_config)

    return {
        "labeled_corpus": load_labeled_corpus(paths.labeled_corpus_file),
        "paths": paths,
        "score_threshold": hypothesaes_config["low_confidence"]["score_threshold"],
        "embedder_model_name": hypothesaes_config["embedding"]["model_name"],
        "embedding_batch_size": hypothesaes_config["embedding"]["batch_size"],
        "m_total_neurons": hypothesaes_config["sae"]["m_total_neurons"],
        "k_active_neurons": hypothesaes_config["sae"]["k_active_neurons"],
        "matryoshka_prefix_lengths": hypothesaes_config["sae"]["matryoshka_prefix_lengths"],
        "n_random_neurons": hypothesaes_config["discovery"]["n_random_neurons"],
        "selection_method": hypothesaes_config["hypotheses"]["selection_method"],
        "n_selected_neurons": hypothesaes_config["hypotheses"]["n_selected_neurons"],
        "n_scoring_examples": hypothesaes_config["hypotheses"]["n_scoring_examples"],
        "interpreter_model": hypothesaes_config["llm"][f"interpreter_model_{llm_provider}"],
        "annotator_model": hypothesaes_config["llm"][f"annotator_model_{llm_provider}"],
        "n_examples_for_interpretation": hypothesaes_config["llm"]["n_examples_for_interpretation"],
        "max_words_per_example": hypothesaes_config["llm"]["max_words_per_example"],
        "max_interpretation_tokens": hypothesaes_config["llm"]["max_interpretation_tokens"],
        "task_specific_instructions": task_specific_instructions,
        "llm_provider": llm_provider,
        "llm_ollama_base_url": llm_config["backends"]["ollama"]["base_url"],
        "n_workers": args.max_workers or hypothesaes_config["llm"]["n_workers"],
        "evaluate_on_holdout": args.hypothesaes_evaluate
        or hypothesaes_config["evaluation"]["enabled"],
        "holdout_size": hypothesaes_config["evaluation"]["holdout_size"],
        "validation_size": hypothesaes_config["evaluation"]["validation_size"],
        "random_seed": (
            args.random_seed if args.random_seed is not None else hypothesaes_config["random_seed"]
        ),
    }


def _build_diagnostics_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de :func:`pipelines.diagnostics_analysis.run_diagnostics_stage`.

    Usado pelo modo ``diagnostics`` da etapa ``hypotheses``. Parâmetros de modelo, SAE, LLM e
    custo vêm de ``configs/diagnostics.yaml``
    (validado por Pydantic); a chave da OpenAI, quando usada, vem de ``OPENAI_KEY`` (``.env``).

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada, não utilizada diretamente nesta etapa.
    settings : Settings
        Configurações sensíveis ao ambiente, não utilizadas diretamente nesta etapa.
    args : argparse.Namespace
        Argumentos de linha de comando (``--diagnostics-*``, ``--dry-run``, ``--random-seed``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para
        :func:`pipelines.diagnostics_analysis.run_diagnostics_stage`.
    """
    del general_config, settings, paths
    return {
        "step": args.diagnostics_step,
        "target_name": args.diagnostics_target,
        "model_column": args.diagnostics_model_column,
        "label": args.diagnostics_label,
        "corpus_path": args.diagnostics_corpus,
        "gold": args.diagnostics_gold,
        "dry_run": args.dry_run,
        "random_seed": args.random_seed,
    }


def _build_hypotheses_stage_kwargs(
    paths: ProjectPaths, general_config: GeneralConfig, settings: Settings, args: argparse.Namespace
) -> dict[str, Any]:
    """Monta os argumentos de :func:`pipelines.hypotheses.run_hypotheses_stage`.

    Os argumentos pesados de cada modo (``patterns`` carrega o corpus e o LLM; ``diagnostics``
    lê ``configs/diagnostics.yaml``) só são montados para o modo escolhido.

    Parameters
    ----------
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada, repassada aos builders de cada modo.
    settings : Settings
        Configurações sensíveis ao ambiente, repassadas aos builders de cada modo.
    args : argparse.Namespace
        Argumentos de linha de comando (``--hypotheses-mode``, ``--skip-hypotheses``,
        ``--diagnostics-*``, ``--hypothesaes-evaluate``).

    Returns
    -------
    dict[str, Any]
        Argumentos nomeados para :func:`pipelines.hypotheses.run_hypotheses_stage`.
    """
    evaluation_config = read_yaml(CONFIGS_DIR / CONFIG_FILE_NAMES["evaluation"])
    hypotheses_config = evaluation_config["hypotheses"]
    comparison_config = evaluation_config["llm_comparison"]
    kwargs: dict[str, Any] = {
        "paths": paths,
        "mode": args.hypotheses_mode,
        "skip": args.skip_hypotheses,
        "resume": not args.force_hypotheses,
        "models": args.hypotheses_models,
        "golds": args.hypotheses_golds,
        "output_subdir": comparison_config["output_subdir"],
        "targets": tuple(hypotheses_config["targets"]),
        "top_tweets_per_hypothesis": hypotheses_config["top_tweets_per_hypothesis"],
        "random_seed": (
            args.random_seed if args.random_seed is not None else comparison_config["random_seed"]
        ),
    }
    if args.skip_hypotheses:
        return kwargs
    if args.hypotheses_mode == "patterns":
        kwargs["patterns_kwargs"] = _build_hypothesaes_patterns_kwargs(
            paths, general_config, settings, args
        )
    elif args.hypotheses_mode == "diagnostics":
        kwargs["diagnostics_kwargs"] = _build_diagnostics_kwargs(
            paths, general_config, settings, args
        )
    return kwargs


_STAGE_KWARGS_BUILDERS: dict[
    str, Callable[[ProjectPaths, GeneralConfig, Settings, argparse.Namespace], dict[str, Any]]
] = {
    "ingestion": _build_ingestion_stage_kwargs,
    "preprocessing": _build_preprocessing_stage_kwargs,
    "labeling": _build_labeling_stage_kwargs,
    "comparative_evaluation": _build_comparative_evaluation_stage_kwargs,
    "label_consensus": _build_label_consensus_stage_kwargs,
    "hypotheses": _build_hypotheses_stage_kwargs,
    "features": _build_features_stage_kwargs,
    "training_classical": _build_training_classical_stage_kwargs,
    "training_deep_learning": _build_training_deep_learning_stage_kwargs,
    "training_transformer": _build_training_transformer_stage_kwargs,
    "training_llm": _build_training_llm_stage_kwargs,
    "evaluate": _build_evaluate_stage_kwargs,
    "report": _build_report_stage_kwargs,
}


def run_stages(
    stage_names: Sequence[str],
    paths: ProjectPaths,
    general_config: GeneralConfig,
    settings: Settings,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Executa uma sequência de estágios, montando os argumentos de cada um sob demanda.

    Os argumentos de cada estágio só são montados imediatamente antes de sua
    execução (não antecipadamente para toda a sequência), pois estágios
    tardios (ex.: ``training_classical``) leem artefatos que só existem em
    disco após a execução dos estágios anteriores (ex.: ``features``).

    Parameters
    ----------
    stage_names : Sequence[str]
        Nomes dos estágios a executar, na ordem de execução.
    paths : ProjectPaths
        Caminhos resolvidos do projeto.
    general_config : GeneralConfig
        Configuração geral validada.
    settings : Settings
        Configurações sensíveis ao ambiente.
    args : argparse.Namespace
        Argumentos de linha de comando.

    Returns
    -------
    dict[str, Any]
        Resultado de cada estágio executado com sucesso, indexado pelo nome
        do estágio, na ordem de ``stage_names``.

    Examples
    --------
    >>> run_stages(["preprocessing"], paths, general_config, settings, args)  # doctest: +SKIP
    """
    results: dict[str, Any] = {}
    for stage_name in stage_names:
        stage_kwargs = _STAGE_KWARGS_BUILDERS[stage_name](paths, general_config, settings, args)
        results[stage_name] = run_pipeline_stage(stage_name, **stage_kwargs)
    logger.info(
        "Execução via CLI concluída: %d etapa(s) executada(s) (%s).",
        len(results),
        ", ".join(results),
    )
    return results


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Ponto de entrada do pipeline: configura o ambiente e despacha a(s) etapa(s) escolhida(s).

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        Argumentos de linha de comando, by default None (usa ``sys.argv[1:]``).

    Returns
    -------
    dict[str, Any]
        Resultado de cada estágio executado, indexado pelo nome do estágio.

    Examples
    --------
    >>> main(["--stage", "preprocessing"])  # doctest: +SKIP
    """
    args = parse_arguments(argv)

    configure_environment_variables()
    configure_logging()
    settings = create_settings()
    if args.log_level is not None:
        logging.getLogger().setLevel(args.log_level)
    elif settings.log_level:
        logging.getLogger().setLevel(settings.log_level.upper())

    general_config = load_general_config()
    paths = load_project_paths()

    random_seed = (
        args.random_seed
        if args.random_seed is not None
        else general_config.reproducibility.random_seed
    )
    configure_reproducibility(
        random_seed,
        deterministic_algorithms=general_config.reproducibility.deterministic_algorithms,
    )

    stage_names = list(general_config.stages) if args.stage == _ALL_STAGES_OPTION else [args.stage]
    return run_stages(stage_names, paths, general_config, settings, args)


if __name__ == "__main__":
    main()
