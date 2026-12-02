"""Execução incremental e retomável da rotulagem de um corpus por LLM.

Independente do provedor: recebe uma função que classifica um lote de textos
(:data:`BatchClassifier`) — implementada pelo rotulador OpenAI
(``src/labeling/openai_labeler.py``) e pelo do Hugging Face
(``src/labeling/huggingface.py``) — e cuida de tudo que é comum: pular
tweets já rotulados (checkpoint), gravar cada lote assim que concluído,
exibir progresso e falhar de forma explícita se sobrarem tweets sem rótulo.
"""

import concurrent.futures
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import polars as pl
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from exceptions.data import DataValidationError
from exceptions.pipeline import IncompleteLabelingError
from labeling.checkpoint import append_labeling_checkpoint, read_labeling_checkpoint
from utils.validation import validate_not_empty_collection

logger = logging.getLogger(__name__)

LabelPrediction = tuple[str, float]
BatchClassifier = Callable[[Sequence[str]], Sequence[LabelPrediction | None]]


def _build_progress(*, disable: bool) -> Progress:
    """Barra de progresso padrão do projeto (ver CLAUDE.md, "Progress Bars")."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        disable=disable,
    )


def _validate_inputs(
    corpus: pl.DataFrame, *, id_column: str, batch_size: int, n_parallel_batches: int
) -> None:
    """Valida corpus não vazio, tamanhos positivos e ids únicos (chave do checkpoint)."""
    validate_not_empty_collection(corpus, collection_name="corpus")
    if n_parallel_batches < 1:
        raise DataValidationError(
            schema_name="labeling_parallel_batches",
            detail=f"n_parallel_batches deve ser >= 1, recebido {n_parallel_batches}",
        )
    if batch_size < 1:
        raise DataValidationError(
            schema_name="labeling_batch_size",
            detail=f"batch_size deve ser >= 1, recebido {batch_size}",
        )
    if corpus[id_column].n_unique() != corpus.height:
        raise DataValidationError(
            schema_name="labeling_corpus",
            detail=f"a coluna '{id_column}' possui valores duplicados",
        )


def _build_labels_frame(
    ids: Sequence[str], labeled: dict[str, LabelPrediction], *, id_column: str
) -> pl.DataFrame:
    """Monta o DataFrame final (``id``, rótulo, confiança) na ordem do corpus."""
    return pl.DataFrame(
        {
            id_column: list(ids),
            "sentiment_label": [labeled[tweet_id][0] for tweet_id in ids],
            "confidence_score": [round(labeled[tweet_id][1], 4) for tweet_id in ids],
        }
    )


def _store_batch_predictions(
    predictions: Sequence[LabelPrediction | None],
    batch_ids: Sequence[str],
    checkpoint_path: Path,
) -> dict[str, LabelPrediction]:
    """Valida o tamanho das predições e grava no checkpoint as com rótulo válido.

    Returns
    -------
    dict[str, LabelPrediction]
        Rótulos válidos do lote (``id -> (rótulo, confiança)``); os que falharam ficam de fora.

    Raises
    ------
    DataValidationError
        Se o classificador devolver um número de resultados diferente do lote.
    """
    if len(predictions) != len(batch_ids):
        raise DataValidationError(
            schema_name="labeling_batch_size",
            detail=(
                f"o classificador devolveu {len(predictions)} resultado(s) para "
                f"{len(batch_ids)} texto(s)"
            ),
        )
    batch_results = {
        tweet_id: prediction
        for tweet_id, prediction in zip(batch_ids, predictions, strict=True)
        if prediction is not None
    }
    append_labeling_checkpoint(checkpoint_path, batch_results)
    return batch_results


def _is_batch_full(
    batch_length: int,
    batch_max_text_length: int,
    max_batch_size: int,
    max_padded_chars: int | None,
) -> bool:
    """Indica se o lote atual deve fechar antes de receber mais um texto."""
    if batch_length >= max_batch_size:
        return True
    if max_padded_chars is None:
        return False
    return (batch_length + 1) * batch_max_text_length > max_padded_chars


def _split_pending_into_batches(
    pending: Sequence[int],
    texts: Sequence[str],
    *,
    batch_size: int,
    sort_by_length: bool,
    max_padded_chars: int | None,
) -> list[list[int]]:
    """Divide os índices pendentes em lotes (por comprimento ou em ordem sequencial)."""
    if sort_by_length:
        return build_length_sorted_batches(
            pending, texts, max_batch_size=batch_size, max_padded_chars=max_padded_chars
        )
    return [
        list(pending[start : start + batch_size]) for start in range(0, len(pending), batch_size)
    ]


def build_length_sorted_batches(
    pending: Sequence[int],
    texts: Sequence[str],
    *,
    max_batch_size: int,
    max_padded_chars: int | None = None,
) -> list[list[int]]:
    """Agrupa os índices pendentes em lotes de textos de comprimento parecido.

    Os índices são ordenados do texto mais longo para o mais curto (os lotes que mais
    consomem memória vêm primeiro: um *out of memory* aparece logo no início, não horas
    depois). Como o tokenizador completa cada lote até o texto mais longo, agrupar
    comprimentos parecidos elimina quase todo o preenchimento (*padding*) desperdiçado.

    Com ``max_padded_chars``, o lote também fecha quando ``n_textos x comprimento_do_maior``
    (custo após o preenchimento, em caracteres; proxy dos tokens) excederia o orçamento, de modo
    que lotes de tweets curtos ficam maiores e os de tweets longos, menores.

    Parameters
    ----------
    pending : Sequence[int]
        Índices (posições no corpus) dos tweets a classificar.
    texts : Sequence[str]
        Texto de cada posição do corpus.
    max_batch_size : int
        Máximo de tweets por lote.
    max_padded_chars : int | None, optional
        Orçamento de caracteres por lote após o preenchimento; ``None`` usa só
        ``max_batch_size``, by default None.

    Returns
    -------
    list[list[int]]
        Lotes de índices; cada índice pendente aparece em exatamente um lote.

    Examples
    --------
    >>> build_length_sorted_batches([0, 1, 2], ["aaaa", "a", "aaa"], max_batch_size=2)
    [[0, 2], [1]]
    >>> build_length_sorted_batches(
    ...     [0, 1, 2], ["aaaa", "a", "aaa"], max_batch_size=9, max_padded_chars=7
    ... )
    [[0], [2, 1]]
    """
    ordered = sorted(pending, key=lambda index: len(texts[index]), reverse=True)
    batches: list[list[int]] = []
    current: list[int] = []
    current_max_length = 0
    for index in ordered:
        if not current:
            current_max_length = len(texts[index])  # o primeiro é o mais longo do lote
        if current and _is_batch_full(
            len(current), current_max_length, max_batch_size, max_padded_chars
        ):
            batches.append(current)
            current = []
            current_max_length = len(texts[index])
        current.append(index)
    if current:
        batches.append(current)
    return batches


def _group_duplicate_texts(
    pending: Sequence[int], texts: Sequence[str]
) -> tuple[list[int], dict[int, list[int]]]:
    """Agrupa os índices pendentes de texto idêntico em um representante (o primeiro).

    Returns
    -------
    tuple[list[int], dict[int, list[int]]]
        Representantes (um por texto único, na ordem de ``pending``) e, só para os textos
        repetidos, o mapa ``representante -> todos os índices do grupo`` (inclui ele mesmo).

    Examples
    --------
    >>> _group_duplicate_texts([0, 1, 2], ["a", "b", "a"])
    ([0, 1], {0: [0, 2]})
    """
    groups = (
        pl.DataFrame({"index": list(pending), "text": [texts[index] for index in pending]})
        .group_by("text", maintain_order=True)
        .agg(pl.col("index"))
    )
    representatives: list[int] = []
    duplicates: dict[int, list[int]] = {}
    for members in groups["index"].to_list():
        representatives.append(members[0])
        if len(members) > 1:
            duplicates[members[0]] = members
    return representatives, duplicates


def _expand_duplicates(
    batch: Sequence[int],
    predictions: Sequence[LabelPrediction | None],
    duplicates: dict[int, list[int]],
) -> tuple[list[int], list[LabelPrediction | None]]:
    """Replica a predição de cada representante aos índices de texto idêntico."""
    expanded_batch: list[int] = []
    expanded_predictions: list[LabelPrediction | None] = []
    for index, prediction in zip(batch, predictions, strict=False):
        members = duplicates.get(index, [index])
        expanded_batch.extend(members)
        expanded_predictions.extend([prediction] * len(members))
    return expanded_batch, expanded_predictions


def _label_pending_batches(
    pending: Sequence[int],
    ids: Sequence[str],
    texts: Sequence[str],
    labeled: dict[str, LabelPrediction],
    classify_batch: BatchClassifier,
    *,
    checkpoint_path: Path,
    batch_size: int,
    n_parallel_batches: int,
    progress_description: str,
    show_progress: bool,
    sort_by_length: bool = False,
    max_padded_chars: int | None = None,
    deduplicate_texts: bool = False,
) -> int:
    """Classifica, em lotes, os tweets pendentes, atualizando ``labeled`` e o checkpoint.

    Com ``n_parallel_batches > 1`` os lotes são classificados em paralelo (pool contínuo,
    sem esperar o lote mais lento) e cada um é gravado no checkpoint, pela thread
    principal, assim que termina.

    Returns
    -------
    int
        Quantidade de tweets que continuam sem rótulo válido.
    """
    to_classify, duplicates = (
        _group_duplicate_texts(pending, texts) if deduplicate_texts else (pending, {})
    )
    if duplicates:
        logger.info(
            "Deduplicação: %d texto(s) único(s) para %d tweet(s) pendente(s).",
            len(to_classify),
            len(pending),
        )
    batches = _split_pending_into_batches(
        to_classify,
        texts,
        batch_size=batch_size,
        sort_by_length=sort_by_length,
        max_padded_chars=max_padded_chars,
    )
    n_failed = 0
    with (
        _build_progress(disable=not show_progress or not pending) as progress,
        concurrent.futures.ThreadPoolExecutor(max_workers=n_parallel_batches) as executor,
    ):
        task_id = progress.add_task(progress_description, total=len(pending))
        futures = {
            executor.submit(classify_batch, [texts[index] for index in batch]): batch
            for batch in batches
        }
        try:
            for future in concurrent.futures.as_completed(futures):
                batch = futures[future]
                predictions = future.result()
                if duplicates:
                    batch, predictions = _expand_duplicates(batch, predictions, duplicates)
                batch_results = _store_batch_predictions(
                    predictions, [ids[index] for index in batch], checkpoint_path
                )
                labeled.update(batch_results)
                n_failed += len(batch) - len(batch_results)
                progress.advance(task_id, len(batch))
        except BaseException:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
    return n_failed


def run_incremental_labeling(
    corpus: pl.DataFrame,
    classify_batch: BatchClassifier,
    *,
    source_name: str,
    checkpoint_path: Path,
    batch_size: int,
    n_parallel_batches: int = 1,
    id_column: str = "id",
    text_column: str = "text_normalized",
    show_progress: bool = True,
    sort_by_length: bool = False,
    max_padded_chars: int | None = None,
    deduplicate_texts: bool = False,
) -> pl.DataFrame:
    """Rotula todos os tweets do corpus, retomando de onde parou.

    Parameters
    ----------
    corpus : pl.DataFrame
        Corpus a rotular, com ``id_column`` (único) e ``text_column``. Não vazio.
    classify_batch : BatchClassifier
        Recebe um lote de textos e devolve, na mesma ordem, ``(rótulo, confiança)``
        ou ``None`` para o tweet que falhou após todas as tentativas.
    source_name : str
        Nome da fonte (``huggingface``/``openai``), usado em logs e erros.
    checkpoint_path : Path
        Checkpoint JSON Lines (ver :mod:`labeling.checkpoint`).
    batch_size : int
        Tweets por lote; cada lote é gravado no checkpoint ao terminar.
    n_parallel_batches : int, optional
        Lotes classificados simultaneamente, by default 1 (sequencial). Use mais de 1 só
        com classificadores seguros para chamadas concorrentes (ex.: o dos gold sets via API; o do
        Hugging Face serializa a GPU por um *lock* e usa 2 para sobrepor a tokenização de um
        lote à inferência de outro).
    id_column : str, optional
        Coluna identificadora, by default "id".
    text_column : str, optional
        Coluna do texto classificado, by default "text_normalized".
    show_progress : bool, optional
        Se ``True``, exibe barra de progresso, by default True.
    sort_by_length : bool, optional
        Se ``True``, agrupa os tweets pendentes por comprimento (do maior ao menor) antes de
        formar os lotes, o que reduz o preenchimento em classificadores de lote com GPU
        (:func:`build_length_sorted_batches`). O resultado final mantém a ordem do corpus,
        by default False.
    max_padded_chars : int | None, optional
        Orçamento de caracteres por lote após o preenchimento, usado só com ``sort_by_length``
        (``batch_size`` passa a ser o máximo de tweets por lote), by default None.
    deduplicate_texts : bool, optional
        Se ``True``, classifica cada texto idêntico uma só vez e replica o rótulo e a confiança
        aos duplicados. Use só com classificadores determinísticos (o encoder do Hugging Face);
        com LLMs gerativos a replicação esconderia a variação entre chamadas, by default False.

    Returns
    -------
    pl.DataFrame
        Colunas ``id_column``, ``sentiment_label`` e ``confidence_score``, uma linha por
        tweet de ``corpus``, na mesma ordem.

    Raises
    ------
    EmptyDatasetError
        Se ``corpus`` estiver vazio.
    DataValidationError
        Se ``id_column`` tiver valores duplicados, ``batch_size`` ou
        ``n_parallel_batches`` forem inválidos ou o
        classificador devolver um número de resultados diferente do lote.
    IncompleteLabelingError
        Se restarem tweets sem rótulo válido; os já rotulados ficam no checkpoint.

    Examples
    --------
    >>> corpus = pl.DataFrame({"id": ["1"], "text_normalized": ["adorei"]})
    >>> run_incremental_labeling(  # doctest: +SKIP
    ...     corpus,
    ...     lambda textos: [("positivo", 0.9)] * len(textos),
    ...     source_name="teste",
    ...     checkpoint_path=Path("ckpt.jsonl"),
    ...     batch_size=8,
    ... )
    """
    _validate_inputs(
        corpus, id_column=id_column, batch_size=batch_size, n_parallel_batches=n_parallel_batches
    )

    ids = [str(value) for value in corpus[id_column].to_list()]
    texts = corpus[text_column].to_list()
    labeled = read_labeling_checkpoint(checkpoint_path)
    pending = [index for index, tweet_id in enumerate(ids) if tweet_id not in labeled]
    logger.info(
        "Rotulagem '%s': %d tweet(s) no corpus, %d já rotulado(s) no checkpoint, %d pendente(s).",
        source_name,
        len(ids),
        len(ids) - len(pending),
        len(pending),
    )

    n_failed = _label_pending_batches(
        pending,
        ids,
        texts,
        labeled,
        classify_batch,
        checkpoint_path=checkpoint_path,
        batch_size=batch_size,
        n_parallel_batches=n_parallel_batches,
        progress_description=f"Rotulando ({source_name})",
        show_progress=show_progress,
        sort_by_length=sort_by_length,
        max_padded_chars=max_padded_chars,
        deduplicate_texts=deduplicate_texts,
    )

    if n_failed:
        logger.error(
            "Rotulagem '%s': %d tweet(s) sem rótulo válido após as tentativas.",
            source_name,
            n_failed,
        )
        raise IncompleteLabelingError(source_name, n_failed, str(checkpoint_path))

    logger.info("Rotulagem '%s' concluída: %d tweet(s).", source_name, len(ids))
    return _build_labels_frame(ids, labeled, id_column=id_column)
