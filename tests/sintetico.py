"""Maos sinteticas para testar gestos sem camera (mesmo gerador do passo a passo)."""
from __future__ import annotations

from app.maos import EstadoMaos
from app.ui.desenho_mao import pose_mao


def mao(centro=(640, 400), escala=90.0, angulo=0.0,
        esticados=("indicador", "medio", "anelar", "minimo"), polegar=True, lado="Right",
        espelhar=False):
    return pose_mao(centro, escala, angulo, esticados, polegar, lado, espelhar)


def estado(maos, t=0.0, w=1280, h=720) -> EstadoMaos:
    return EstadoMaos(list(maos), t, w, h)


def selo_cruz(centro=(640, 400)):
    """Duas maos com dois dedos esticados formando um '+'."""
    cx, cy = centro
    a = mao((cx, cy + 60), 80, 0, ("indicador", "medio"), polegar=False, lado="Right")
    b = mao((cx - 70, cy), 80, 90, ("indicador", "medio"), polegar=False, lado="Left",
            espelhar=True)
    return [a, b]
