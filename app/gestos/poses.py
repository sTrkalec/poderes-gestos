"""Catalogo de poses estaticas de mao.

Uma pose e uma funcao ``EstadoMaos -> bool``. Elas ficam num registro com
nome e descricao para o modo debug mostrar quais poses estao ativas.
Cada poder escolhe as poses que usa no seu gatilho; poses novas podem ser
registradas aqui ou no proprio arquivo do poder com o decorador ``@pose``.

As tolerancias sao generosas de proposito: e melhor calibrar pelo modo debug
(tecla D) do que exigir uma pose perfeita.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..maos import ANELAR, INDICADOR, MEDIO, MINIMO, POLEGAR, EstadoMaos, Mao

FuncaoPose = Callable[[EstadoMaos], bool]
POSES: dict[str, tuple[FuncaoPose, str]] = {}


def pose(nome: str, descricao: str = ""):
    def registrar(fn: FuncaoPose) -> FuncaoPose:
        POSES[nome] = (fn, descricao)
        fn.nome_pose = nome
        return fn
    return registrar


def ativas(est: EstadoMaos) -> list[str]:
    nomes = []
    for nome, (fn, _) in POSES.items():
        try:
            if fn(est):
                nomes.append(nome)
        except Exception:
            pass
    return nomes


def _dist(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def dois_dedos(m: Mao) -> bool:
    """Indicador e medio esticados, anelar e minimo recolhidos."""
    return m.esticados(INDICADOR, MEDIO) and m.nao_esticados(ANELAR, MINIMO)


def so_indicador(m: Mao) -> bool:
    return m.esticados(INDICADOR) and m.nao_esticados(MEDIO, ANELAR, MINIMO)


# ---------------------------------------------------------------- uma mao
@pose("mao_aberta", "uma mao com os 4 dedos esticados")
def mao_aberta(est: EstadoMaos) -> bool:
    return any(m.aberta for m in est.maos)


@pose("punho", "uma mao fechada")
def punho(est: EstadoMaos) -> bool:
    return any(m.punho for m in est.maos)


@pose("indicador", "so o indicador esticado (apontando)")
def indicador(est: EstadoMaos) -> bool:
    return any(so_indicador(m) for m in est.maos)


# ---------------------------------------------------------------- duas maos
def analise_selo_cruz(est: EstadoMaos) -> dict[str, bool]:
    """Cada criterio do selo em cruz separado (usado pela pose e pelo checklist)."""
    r = {"duas_maos": False, "dedos_a": False, "dedos_b": False, "cruzado": False, "perto": False}
    par = est.duas
    if not par:
        r["dedos_a"] = bool(est.maos) and dois_dedos(est.maos[0])
        return r
    a, b = par
    r["duas_maos"] = True
    r["dedos_a"], r["dedos_b"] = dois_dedos(a), dois_dedos(b)
    da = a.direcao_dedo(INDICADOR) + a.direcao_dedo(MEDIO)
    db = b.direcao_dedo(INDICADOR) + b.direcao_dedo(MEDIO)
    da /= np.linalg.norm(da) + 1e-9
    db /= np.linalg.norm(db) + 1e-9
    r["cruzado"] = abs(float(np.dot(da, db))) < 0.55          # ~57 a 123 graus
    meio_a = (a.pts[[5, 9, 8, 12]]).mean(axis=0)
    meio_b = (b.pts[[5, 9, 8, 12]]).mean(axis=0)
    r["perto"] = _dist(meio_a, meio_b) < 1.6 * (a.escala + b.escala) / 2
    return r


@pose("selo_cruz", "duas maos com indicador+medio esticados, cruzados formando um +")
def selo_cruz(est: EstadoMaos) -> bool:
    return all(analise_selo_cruz(est).values())


def analise_dois_dedos_cima(est: EstadoMaos) -> dict[str, bool]:
    """Uma mao com indicador e medio esticados apontando para cima (o resto dobrado).

    Avalia a mao que mais se aproxima da pose, para o checklist mostrar o que falta.
    """
    melhor = {"mao": False, "esticados": False, "dobrados": False, "para_cima": False}
    for m in est.maos:
        dirm = m.direcao_dedo(INDICADOR) + m.direcao_dedo(MEDIO)
        dirm /= np.linalg.norm(dirm) + 1e-9
        r = {"mao": True,
             "esticados": m.esticados(INDICADOR, MEDIO),
             "dobrados": m.nao_esticados(ANELAR, MINIMO),
             "para_cima": float(dirm[1]) < -0.6}            # y negativo = para cima na tela
        if sum(r.values()) > sum(melhor.values()):
            melhor = r
    return melhor


@pose("dois_dedos_cima", "uma mao com indicador e medio esticados para cima")
def dois_dedos_cima(est: EstadoMaos) -> bool:
    return all(analise_dois_dedos_cima(est).values())


@pose("maos_juntas", "duas maos detectadas e encostadas")
def maos_juntas(est: EstadoMaos) -> bool:
    par = est.duas
    if not par:
        return False
    a, b = par
    return _dist(a.centro, b.centro) < 1.3 * (a.escala + b.escala) / 2


