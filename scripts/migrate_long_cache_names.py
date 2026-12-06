"""Renomeia caches/checkpoints do diagnóstico para os nomes curtos (com hash).

Evita recalcular embeddings, retreinar o SAE e repagar anotações após a troca da
convenção de nomes em ``diagnostics.sae_runner``. Por padrão apenas simula (dry-run).

Examples
--------
    python scripts/migrate_long_cache_names.py          # simula
    python scripts/migrate_long_cache_names.py --apply  # renomeia
"""

import argparse
import re
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diagnostics.sae_runner import (
    MAX_HYPOTHESES_CACHE_NAME_LENGTH,
    MAX_MODEL_SLUG_LENGTH,
    shorten_name,
)
from pipelines.comparative_evaluation import MAX_MODEL_SLUG_LENGTH as MAX_COMPARISON_SLUG_LENGTH

_COMPARISON_PATTERN = re.compile(r"^(?P<prefix>.+?)_(?P<a>.+?)_vs_(?P<b>.+)$")

_OLD_PREFIX = re.compile(r"^diagnostics_(?P<slug>.+?)_(?P<n>\d+)texts(?P<rest>.*)$")
_ANNOTATION_SUFFIXES = ("_interp-scoring.json", "_hypothesis-eval.json")


def build_new_prefix(slug: str, n_texts: str) -> str:
    """Monta o novo prefixo de cache a partir do slug antigo do modelo."""
    return f"diagnostics_{shorten_name(slug, MAX_MODEL_SLUG_LENGTH)}_{n_texts}texts"


def compute_new_name(old: str, kind: str) -> str | None:
    """Calcula o novo nome (``embedding``, ``checkpoint`` ou ``annotation``)."""
    match = _OLD_PREFIX.match(old)
    if not match:
        return None
    prefix = build_new_prefix(match["slug"], match["n"])
    rest = match["rest"]
    if kind == "annotation":
        suffix = next((s for s in _ANNOTATION_SUFFIXES if rest.endswith(s)), "")
        middle = rest.removesuffix(suffix)
        return shorten_name(prefix + middle, MAX_HYPOTHESES_CACHE_NAME_LENGTH) + suffix
    return prefix + rest


def compute_new_subdir(old: str) -> str | None:
    """Novo nome da pasta ``comparativo_<A>_vs_<B>`` (cada modelo limitado e com hash)."""
    match = _COMPARISON_PATTERN.match(old)
    if not match:
        return None
    a = shorten_name(match["a"], MAX_COMPARISON_SLUG_LENGTH)
    b = shorten_name(match["b"], MAX_COMPARISON_SLUG_LENGTH)
    return f"{match['prefix']}_{a}_vs_{b}"


def find_old_subdir(
    stem: str, prefix: str, candidates: Iterable[str]
) -> tuple[str, str, str] | None:
    """Recupera (subdir antigo, alvo, resto) de um cache de anotação cujo nome foi truncado.

    O renomeio anterior perdeu o nome do par; ele é recuperado refazendo o hash de cada
    pasta antiga conhecida.
    """
    for subdir in candidates:
        for target in ("disagreement", "uncertainty"):
            if (
                shorten_name(f"{prefix}_{subdir}_{target}", MAX_HYPOTHESES_CACHE_NAME_LENGTH)
                == stem
            ):
                return subdir, target, f"{prefix}_{subdir}_{target}"
    return None


def migrate_comparison_dirs(root: Path, apply: bool) -> list[str]:
    """Renomeia as pastas/arquivos ``comparativo_*`` de ``reports/`` e devolve os nomes antigos."""
    old_names: list[str] = []
    places = [
        (root / "figures", False),
        (root / "tables", False),
        (root / "interpretability" / "diagnostics", False),
        (root / "metrics", True),
    ]
    for directory, is_json in places:
        if not directory.is_dir():
            continue
        for item in sorted(directory.iterdir()):
            stem = item.stem if is_json else item.name
            new = compute_new_subdir(stem)
            if new is None or not stem.startswith("comparativo"):
                continue
            old_names.append(stem)
            if new == stem:
                continue
            target = item.with_name(new + (".json" if is_json else ""))
            print(f"{item}\n  -> {target.name}")
            if apply and not target.exists():
                item.rename(target)
    return sorted(set(old_names))


def migrate(directory: Path, kind: str, apply: bool) -> None:
    """Renomeia os itens de ``directory`` (ou apenas lista, se ``apply`` for falso)."""
    if not directory.is_dir():
        return
    for item in sorted(directory.iterdir()):
        new = compute_new_name(item.name, kind)
        if new is None or new == item.name:
            continue
        target = item.with_name(new)
        print(f"{item.name}\n  -> {new}")
        if apply and not target.exists():
            item.rename(target)


def migrate_annotation_caches(directory: Path, old_subdirs: list[str], apply: bool) -> None:
    """Renomeia caches de anotação; os de par ``comparativo`` são recuperados por hash."""
    if not directory.is_dir():
        return
    for item in sorted(directory.iterdir()):
        suffix = next((s for s in _ANNOTATION_SUFFIXES if item.name.endswith(s)), "")
        stem = item.name.removesuffix(suffix)
        match = _OLD_PREFIX.match(stem)
        if not suffix or not match:
            continue
        prefix = build_new_prefix(match["slug"], match["n"])
        found = find_old_subdir(stem, prefix, old_subdirs)
        if found is None:
            new = compute_new_name(item.name, "annotation")
        else:
            subdir, target, _ = found
            new_subdir = compute_new_subdir(subdir) or subdir
            joined = f"{prefix}_{new_subdir}_{target}"
            new = shorten_name(joined, MAX_HYPOTHESES_CACHE_NAME_LENGTH) + suffix
        if new is None or new == item.name:
            continue
        print(f"{item.name}\n  -> {new}")
        if apply and not (item.parent / new).exists():
            item.rename(item.parent / new)


def main() -> None:
    """Ponto de entrada da CLI."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-a", "--apply", action="store_true", help="aplica os renomeios")
    args = parser.parse_args()
    models = ROOT / "models"
    reports = ROOT / "reports"
    old_subdirs = migrate_comparison_dirs(reports, False)
    migrate(models / "artifacts" / "hypothesaes_embedding_cache", "embedding", args.apply)
    migrate_annotation_caches(
        models / "artifacts" / "hypothesaes_annotation_cache", old_subdirs, args.apply
    )
    migrate(models / "checkpoints" / "diagnostics", "checkpoint", args.apply)
    migrate_comparison_dirs(reports, args.apply)


if __name__ == "__main__":
    main()
