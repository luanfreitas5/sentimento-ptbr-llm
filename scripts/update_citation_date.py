"""Atualiza o campo ``date-released`` do CITATION.cff com a data de hoje.

Executado como ``pre_bump_hook`` do commitizen: o ``cz bump`` já atualiza o
campo ``version`` (via ``version_files``), mas não sabe atualizar datas.

Examples
--------
>>> python scripts/update_citation_date.py
"""

import logging
import re
import sys
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)

CITATION_PATH = Path(__file__).resolve().parents[1] / "CITATION.cff"
DATE_PATTERN = re.compile(r"^date-released:.*$", flags=re.MULTILINE)


def update_citation_date(path: Path = CITATION_PATH, today: date | None = None) -> str:
    """Substitui ``date-released`` pela data informada (padrão: hoje).

    Parameters
    ----------
    path : Path, optional
        Caminho do CITATION.cff, by default CITATION_PATH.
    today : date | None, optional
        Data a gravar; se None, usa a data atual, by default None.

    Returns
    -------
    str
        Data gravada no formato ISO (AAAA-MM-DD).

    Raises
    ------
    FileNotFoundError
        Se o arquivo não existir.
    ValueError
        Se o campo ``date-released`` não for encontrado.
    """
    iso_date = (today or date.today()).isoformat()
    content = path.read_text(encoding="utf-8")
    new_content, count = DATE_PATTERN.subn(f'date-released: "{iso_date}"', content)
    if count != 1:
        raise ValueError(f"Campo 'date-released' não encontrado em {path}")
    path.write_text(new_content, encoding="utf-8", newline="\n")
    logger.info("date-released atualizado para %s", iso_date)
    return iso_date


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        update_citation_date()
    except (FileNotFoundError, ValueError):
        logger.exception("Falha ao atualizar o CITATION.cff")
        sys.exit(1)
