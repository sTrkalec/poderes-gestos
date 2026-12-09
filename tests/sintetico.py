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


def maos_entrelacadas(centro=(640, 420), afastamento=50, angulo=0, dedos=("indicador",)):
    """Maos unidas com os dois indicadores para cima (selo do corvo)."""
    cx, cy = centro
    a = mao((cx + afastamento / 2, cy), 85, angulo, dedos, polegar=False, lado="Right")
    b = mao((cx - afastamento / 2, cy), 85, angulo, dedos, polegar=False, lado="Left",
            espelhar=True)
    return [a, b]


def rosto_malha(centro=(640, 260), largura=170, abertura=0.6):
    """Malha falsa de 478 pontos so com o que importa: cantos e meio dos labios."""
    import numpy as np
    from app.maos import LABIO_INTERNO, rosto_da_malha
    cx, cy = centro
    p = np.tile(np.array([[cx, cy - largura * 0.3]], np.float32), (478, 1))
    p[:, 0] += np.linspace(-largura / 2, largura / 2, 478, dtype=np.float32)
    lb = largura * 0.3                                    # largura da boca
    bx, by = cx, cy + largura * 0.35
    meio = lb * abertura / 2
    p[61], p[291] = (bx - lb / 2, by), (bx + lb / 2, by)
    for i, idx in enumerate(LABIO_INTERNO):               # elipse do contorno interno
        a = 2 * np.pi * i / len(LABIO_INTERNO)
        p[idx] = (bx + lb / 2 * np.cos(a), by + meio * np.sin(a))
    p[13], p[14] = (bx, by - meio), (bx, by + meio)
    return rosto_da_malha(p)


def mao_palma_cima(centro=(640, 520), escala=90.0, esticados=("indicador", "medio", "anelar",
                                                              "minimo"), lado="Right",
                   inclinacao=90.0):
    """Mao com a palma virada para cima (Rasengan).

    Gira os pontos 3D em volta do eixo x: ``inclinacao`` 90 = palma para cima,
    0 = palma para a camera, 180 = palma para baixo. Os pontos 2D ficam como estao
    (a pose usa so o 3D).
    """
    import math
    import numpy as np
    m = mao(centro, escala, 0.0, esticados, True, lado, espelhar=(lado == "Left"))
    a = math.radians(-inclinacao)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]],
                  np.float32)
    m.mundo = (m.mundo @ rx.T).astype(np.float32)
    m.__dict__.pop("normal_palma", None)
    return m


def segurar_pulso(centro=(640, 520), escala=90.0, angulo=180.0, aberta=True):
    """Mao do raio (dedos para baixo por padrao) + a outra fechada no pulso dela (Chidori)."""
    import numpy as np
    esticados = ("indicador", "medio", "anelar", "minimo") if aberta else ()
    raio = mao(centro, escala, angulo, esticados, True, "Right")
    pulso = raio.pts[0]
    direcao = (raio.pts[0] - raio.centro) / (np.linalg.norm(raio.pts[0] - raio.centro) + 1e-9)
    outra = mao(tuple(pulso + direcao * escala * 0.15), escala * 0.95, 90, (), False, "Left",
                espelhar=True)
    return [raio, outra]
