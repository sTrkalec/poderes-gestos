"""Carregador de plugins: todo arquivo desta pasta com uma subclasse de Poder vira um poder.

Usa ``pkgutil.iter_modules``, que funciona tanto no codigo-fonte quanto no
executavel do PyInstaller (desde que o .spec inclua os submodulos, o que o
nosso faz com ``collect_submodules("app.poderes")``).
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
import traceback

from .base import Poder


def descobrir() -> list[type[Poder]]:
    classes: list[type[Poder]] = []
    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_") or info.name == "base":
            continue
        try:
            mod = importlib.import_module(f"{__name__}.{info.name}")
        except Exception:
            print(f"[poderes] erro ao carregar {info.name}:")
            traceback.print_exc()
            continue
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if issubclass(obj, Poder) and obj is not Poder and obj.__module__ == mod.__name__:
                classes.append(obj)
    classes.sort(key=lambda c: (c.ordem, c.nome))
    return classes


__all__ = ["Poder", "descobrir"]
