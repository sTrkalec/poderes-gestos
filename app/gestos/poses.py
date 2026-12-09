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


# ---------------------------------------------------------------- rosto
BOCA_ABERTA = 0.42      # altura / largura da boca; falando fica abaixo de ~0,3


@pose("boca_aberta", "boca bem aberta (precisa da malha do rosto)")
def boca_aberta(est: EstadoMaos) -> bool:
    r = est.rosto
    return r is not None and r.abertura >= BOCA_ABERTA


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


# Gesto do Rasengan (foto do Gabriel, 09/12/2026, versao final): mao aberta, dedos
# afastados, palma de FRENTE para a camera ("pare"). Como e um gesto comum (acenar),
# o gatilho pede para segurar mais tempo (0,8 s) e os 4 dedos bem esticados.
PALMA_FRENTE = -0.5     # z da normal da palma (negativo = virada para a camera)


def dedos_nao_enrolados(m: Mao) -> int:
    """Quantos dos 4 dedos (sem o polegar) NAO estao enrolados para dentro da palma.

    Dedo meio curvado conta como nao enrolado: a ponta continua mais longe do pulso
    que a junta do meio. So no soco a ponta volta para a palma.
    """
    n = 0
    for b, p, _, t in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        if np.linalg.norm(m.mundo[t] - m.mundo[0]) > np.linalg.norm(m.mundo[p] - m.mundo[0]):
            n += 1
    return n


def analise_palma_frente(est: EstadoMaos) -> dict[str, bool]:
    """Mao aberta (4 dedos esticados) com a palma de frente para a camera.

    A palma vem da normal 3D (pontos do mundo): as costas da mao nao valem.
    """
    melhor = {"mao": False, "aberta": False, "palma_frente": False, "dedos_cima": False}
    for m in est.maos:
        r = {"mao": True,
             "aberta": m.aberta,
             "palma_frente": float(m.normal_palma[2]) < PALMA_FRENTE,
             # dedos para cima ("pare"): separa do Chidori, que e com os dedos para baixo
             "dedos_cima": float(m.direcao_mao[1]) < -0.3}
        if sum(r.values()) > sum(melhor.values()):
            melhor = r
    return melhor


def mao_palma_frente(est: EstadoMaos) -> Mao | None:
    """A mao que esta fazendo a pose ``palma_frente`` (ou None)."""
    for m in est.maos:
        if all(analise_palma_frente(EstadoMaos([m], est.t, est.largura, est.altura)).values()):
            return m
    return None


@pose("palma_frente", "mao aberta, dedos para cima, palma de frente para a camera")
def palma_frente(est: EstadoMaos) -> bool:
    # segurando o pulso e Chidori, mesmo com os dedos para cima
    return all(analise_palma_frente(est).values()) and mao_do_raio(est) is None


# Chidori: uma mao aberta ou em garra (a do raio) e a OUTRA segurando o pulso dela.
PULSO_PERTO = 1.1       # distancia palma da outra mao -> pulso, em escalas da mao do raio


def analise_segurar_pulso(est: EstadoMaos) -> dict[str, bool]:
    """Duas maos: uma aberta/em garra e a outra com a palma no pulso dela.

    Testa os dois jeitos (qualquer mao pode ser a do raio) e devolve o melhor.
    """
    melhor = {"duas_maos": False, "mao_aberta": False, "segurando_pulso": False}
    if len(est.maos) < 2:
        melhor["duas_maos"] = False
        return melhor
    for raio, outra in ((est.maos[0], est.maos[1]), (est.maos[1], est.maos[0])):
        perto = _dist(outra.centro_palma, raio.pts[0]) < PULSO_PERTO * raio.escala
        # a outra mao no PULSO e nao em cima da palma (senao e "maos juntas")
        longe_palma = _dist(outra.centro_palma, raio.centro_palma) > 0.8 * raio.escala
        r = {"duas_maos": True,
             "mao_aberta": dedos_nao_enrolados(raio) >= 3,
             "segurando_pulso": perto and longe_palma}
        if sum(r.values()) > sum(melhor.values()):
            melhor = r
    return melhor


def mao_do_raio(est: EstadoMaos) -> Mao | None:
    """No gesto ``segurar_pulso``, a mao que esta sendo segurada (onde nasce o raio)."""
    if len(est.maos) < 2:
        return None
    for raio, outra in ((est.maos[0], est.maos[1]), (est.maos[1], est.maos[0])):
        if (dedos_nao_enrolados(raio) >= 3
                and _dist(outra.centro_palma, raio.pts[0]) < PULSO_PERTO * raio.escala
                and _dist(outra.centro_palma, raio.centro_palma) > 0.8 * raio.escala):
            return raio
    return None


@pose("segurar_pulso", "uma mao aberta e a outra segurando o pulso dela (Chidori)")
def segurar_pulso(est: EstadoMaos) -> bool:
    return mao_do_raio(est) is not None


@pose("maos_juntas", "duas maos detectadas e encostadas")
def maos_juntas(est: EstadoMaos) -> bool:
    par = est.duas
    if not par:
        return False
    a, b = par
    return _dist(a.centro, b.centro) < 1.3 * (a.escala + b.escala) / 2




def analise_maos_entrelacadas(est: EstadoMaos) -> dict[str, bool]:
    """Selo do corvo: maos unidas, dedos entrelacados e os DOIS indicadores para cima.

    Com os dedos entrelacados o MediaPipe ve medio, anelar e minimo dobrados (ou
    escondidos); o que conta e: duas maos coladas, os dois indicadores esticados
    apontando para cima e lado a lado.
    """
    r = {"duas_maos": False, "indicadores": False, "outros_dobrados": False,
         "para_cima": False, "juntas": False}
    par = est.duas
    if not par:
        if est.maos:
            m = est.maos[0]
            r["indicadores"] = m.esticados(INDICADOR)
            r["outros_dobrados"] = m.nao_esticados(MEDIO, ANELAR, MINIMO)
        return r
    a, b = par
    r["duas_maos"] = True
    r["indicadores"] = a.esticados(INDICADOR) and b.esticados(INDICADOR)
    # tolera 1 dedo "esticado" por engano em cada mao (entrelacado confunde o modelo)
    def _quase(m: Mao) -> bool:
        return sum(m.dedos[d] == 1 for d in (MEDIO, ANELAR, MINIMO)) <= 1
    r["outros_dobrados"] = _quase(a) and _quase(b)
    r["para_cima"] = bool(a.direcao_dedo(INDICADOR)[1] < -0.6 and b.direcao_dedo(INDICADOR)[1] < -0.6)
    esc = (a.escala + b.escala) / 2
    r["juntas"] = (_dist(a.centro, b.centro) < 1.25 * esc
                   and _dist(a.ponta(INDICADOR), b.ponta(INDICADOR)) < 0.9 * esc)
    return r


@pose("maos_entrelacadas", "maos unidas, dedos entrelacados, os dois indicadores para cima")
def maos_entrelacadas(est: EstadoMaos) -> bool:
    return all(analise_maos_entrelacadas(est).values())
