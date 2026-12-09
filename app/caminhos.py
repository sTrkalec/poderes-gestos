"""Caminhos de arquivos que funcionam tanto rodando com Python quanto no executavel.

Quando o PyInstaller empacota o app, os arquivos de dados (modelos, assets)
sao extraidos para uma pasta temporaria apontada por ``sys._MEIPASS``. Rodando
do codigo-fonte, eles ficam na raiz do projeto. Esta funcao esconde essa
diferenca do resto do codigo.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

CONGELADO = getattr(sys, "frozen", False)

# Raiz dos recursos somente-leitura (models/, assets/)
if CONGELADO:
    RAIZ = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
else:
    RAIZ = Path(__file__).resolve().parent.parent


def recurso(*partes: str) -> Path:
    """Caminho de um recurso empacotado (modelos, assets)."""
    return RAIZ.joinpath(*partes)


def pasta_dados() -> Path:
    """Pasta gravavel para configuracao e modelos baixados.

    - Rodando do codigo: ``<projeto>/dados`` (fica fora do git).
    - No executavel: ``~/.poderes_gestos`` (a pasta do .app/.exe pode ser
      somente-leitura).
    - A variavel ``PODERES_DADOS`` sobrescreve as duas (usada nos testes).
    """
    if os.environ.get("PODERES_DADOS"):
        p = Path(os.environ["PODERES_DADOS"])
    elif CONGELADO:
        p = Path.home() / ".poderes_gestos"
    else:
        p = RAIZ / "dados"
    p.mkdir(parents=True, exist_ok=True)
    return p
