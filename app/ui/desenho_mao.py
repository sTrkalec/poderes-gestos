"""Maos desenhadas a partir dos 21 pontos: usadas no passo a passo e nos testes.

``pose_mao`` monta os pontos de uma mao "de manual" (cada dedo esticado ou
dobrado, girada e posicionada) e devolve um ``Mao`` igual ao que o MediaPipe
entrega. ``desenhar_mao`` pinta essa mao com palma e dedos arredondados.
Assim a ilustracao do gesto e o reconhecimento usam a mesma geometria.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..maos import JUNTAS, Mao

PELE = (150, 190, 235)          # BGR
PELE_2 = (125, 165, 215)        # segunda mao (um tom mais escuro, para diferenciar)
CONTORNO = (55, 70, 95)

_BASES = [(-0.30, -1.0), (-0.08, -1.05), (0.14, -1.0), (0.34, -0.9)]
_COMPR = [(0.42, 0.26, 0.22), (0.46, 0.28, 0.24), (0.42, 0.26, 0.22), (0.32, 0.2, 0.18)]
TODOS = ("indicador", "medio", "anelar", "minimo")


def _local(esticados: set[str], polegar_esticado: bool) -> np.ndarray:
    p = np.zeros((21, 2), np.float32)
    p[1] = (-0.35, -0.25)
    if polegar_esticado:
        p[2], p[3], p[4] = (-0.55, -0.45), (-0.7, -0.6), (-0.85, -0.75)
    else:
        p[2], p[3], p[4] = (-0.42, -0.5), (-0.28, -0.62), (-0.12, -0.62)
    for i, nome in enumerate(TODOS):
        b = 5 + 4 * i
        base = np.array(_BASES[i], np.float32)
        l1, l2, l3 = _COMPR[i]
        p[b] = base
        if nome in esticados:
            p[b + 1] = base + (0, -l1)
            p[b + 2] = p[b + 1] + (0, -l2)
            p[b + 3] = p[b + 2] + (0, -l3)
        else:                                   # dobrado: sobe um pouco e volta para a palma
            p[b + 1] = base + (0, -l1 * 0.6)
            p[b + 2] = p[b + 1] + (0.02, l2 * 0.9)
            p[b + 3] = p[b + 2] + (0.0, l3 * 0.9)
    return p


def pose_mao(centro=(640, 400), escala=90.0, angulo=0.0, esticados=TODOS, polegar=True,
             lado="Right", espelhar=False) -> Mao:
    """``angulo`` em graus: 0 = dedos para cima, 90 = dedos para a direita.

    ``espelhar``: inverte no eixo x (mao esquerda vista de frente).
    """
    loc = _local(set(esticados), polegar)
    if espelhar:
        loc[:, 0] *= -1
    a = math.radians(angulo)
    # com y para baixo, esta matriz gira no sentido horario na tela
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
    giro = loc @ rot.T
    giro -= giro[[0, 5, 9, 13, 17]].mean(axis=0)
    pts = giro * escala + np.asarray(centro, np.float32)
    mundo = np.concatenate([giro * 0.08, np.zeros((21, 1), np.float32)], axis=1)
    # No MediaPipe real, a mao "Right" de palma para a camera tem a geometria 3D
    # espelhada em x em relacao a este desenho (conferido com mao real em
    # 09/12/2026). Espelhar so o 3D mantem o desenho 2D e faz a normal da palma
    # sair igual a de uma mao de verdade.
    mundo[:, 0] *= -1
    return Mao(pts=pts.astype(np.float32), mundo=mundo.astype(np.float32), lado=lado)


def desenhar_mao(img: np.ndarray, mao: Mao, pele=PELE, contorno=CONTORNO):
    """Pinta a mao: palma preenchida + dedos como 'salsichas' com contorno."""
    p = mao.pts
    esc = mao.escala
    larg = max(3, int(esc * 0.2))
    palma = cv2.convexHull(p[[0, 1, 2, 5, 9, 13, 17]].astype(np.int32))
    # contorno
    cv2.fillConvexPoly(img, palma, contorno, cv2.LINE_AA)
    cv2.polylines(img, [palma], True, contorno, larg // 2 + 4, cv2.LINE_AA)
    ordem = [4, 3, 2, 1, 0]          # minimo primeiro: o indicador fica por cima
    for d in ordem:
        b, pi, di, t = JUNTAS[d]
        cadeia = p[[b, pi, di, t]].astype(np.int32)
        w = larg + (2 if d == 0 else 0)
        cv2.polylines(img, [cadeia], False, contorno, w + 4, cv2.LINE_AA)
        for q in cadeia:
            cv2.circle(img, tuple(int(c) for c in q), (w + 4) // 2, contorno, -1, cv2.LINE_AA)
    # preenchimento
    cv2.fillConvexPoly(img, palma, pele, cv2.LINE_AA)
    for d in ordem:
        b, pi, di, t = JUNTAS[d]
        cadeia = p[[b, pi, di, t]].astype(np.int32)
        w = larg + (2 if d == 0 else 0)
        cv2.polylines(img, [cadeia], False, pele, w, cv2.LINE_AA)
        for q in cadeia:
            cv2.circle(img, tuple(int(c) for c in q), w // 2, pele, -1, cv2.LINE_AA)
        # unha na ponta dos dedos esticados
        if mao.dedos[d] == 1:
            pt = p[t].astype(int)
            cv2.circle(img, tuple(pt), max(2, w // 4), (190, 215, 245), -1, cv2.LINE_AA)


def seta(img, p0, p1, cor=(80, 220, 255), espessura=4):
    cv2.arrowedLine(img, tuple(int(c) for c in p0), tuple(int(c) for c in p1), cor, espessura,
                    cv2.LINE_AA, tipLength=0.25)


def anel_progresso(img, centro, raio, prog, cor=(80, 220, 255)):
    c = tuple(int(v) for v in centro)
    cv2.circle(img, c, int(raio), (70, 70, 70), 4, cv2.LINE_AA)
    cv2.ellipse(img, c, (int(raio), int(raio)), -90, 0, 360 * float(np.clip(prog, 0, 1)), cor, 5,
                cv2.LINE_AA)
