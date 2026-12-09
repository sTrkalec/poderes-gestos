"""Luz de efeitos: emissao com bloom, luz batendo na cena e distorcao de ar.

Usado por poderes que BRILHAM (Rasengan; depois Chidori e Bola de Fogo). A
ideia para parecer real e tratar o efeito como uma fonte de luz, e nao como um
desenho por cima:

- ``compor_luz``: soma a emissao do efeito na imagem com mistura "screen"
  (clareia sem estourar tudo para branco) e um bloom de duas escalas (o halo
  que uma lente real mostra em volta de algo muito claro);
- ``iluminar``: a cor da fonte "bate" na pessoa e no fundo em volta, caindo
  com a distancia (mao e rosto ficam azulados perto do Rasengan);
- ``distorcer``: o ar em volta gira e entorta o que esta atras (refracao).

Tudo trabalha so no retangulo do efeito, e o que e borrado roda em tamanho
reduzido, para custar poucos milissegundos.
"""
from __future__ import annotations

import cv2
import numpy as np


def _recorte(img: np.ndarray, x0: int, y0: int, w: int, h: int):
    """Interseccao do retangulo com a imagem: (fatia_img, fatia_local) ou None."""
    H, W = img.shape[:2]
    ax0, ay0 = max(0, x0), max(0, y0)
    ax1, ay1 = min(W, x0 + w), min(H, y0 + h)
    if ax1 <= ax0 or ay1 <= ay0:
        return None
    return ((slice(ay0, ay1), slice(ax0, ax1)),
            (slice(ay0 - y0, ay1 - y0), slice(ax0 - x0, ax1 - x0)))


def bloom(emissao: np.ndarray, raio: float, forca: float = 1.0) -> np.ndarray:
    """Emissao + halo de lente (duas escalas de desfoque), calculado em 1/2 tamanho."""
    h, w = emissao.shape[:2]
    peq = cv2.resize(emissao, (max(2, w // 2), max(2, h // 2)), interpolation=cv2.INTER_AREA)
    s1 = max(0.8, raio * 0.06)
    s2 = max(1.5, raio * 0.25)
    halo = cv2.GaussianBlur(peq, (0, 0), s1) * 0.9 + cv2.GaussianBlur(peq, (0, 0), s2) * 0.7
    return emissao + cv2.resize(halo, (w, h), interpolation=cv2.INTER_LINEAR) * forca


def compor_luz(img: np.ndarray, emissao: np.ndarray, x0: int, y0: int, intensidade: float = 1.0,
               cobertura: np.ndarray | None = None, absorcao=(0.35, 0.55, 0.7)):
    """Mistura "screen" da emissao (float 0..~2, BGR) na imagem, com canto em (x0, y0).

    ``cobertura`` (0..1, mesmo tamanho): onde o efeito tem CORPO (ex.: a esfera),
    o que esta atras escurece antes da luz entrar, tirando mais de cada canal BGR
    conforme ``absorcao``. Sem isso, num fundo claro tudo vira branco puro.
    """
    h, w = emissao.shape[:2]
    r = _recorte(img, x0, y0, w, h)
    if r is None or intensidade <= 0:
        return
    (fi, fl) = r
    base = img[fi].astype(np.float32) * (1 / 255)
    if cobertura is not None:
        cob = cobertura[fl][..., None] * min(1.0, intensidade)
        base *= 1 - cob * np.asarray(absorcao, np.float32)
    e = np.clip(emissao[fl] * intensidade, 0, 1)
    img[fi] = ((1 - (1 - base) * (1 - e)) * 255).astype(np.uint8)


def iluminar(img: np.ndarray, centro, alcance: float, cor, forca: float):
    """A luz de cor ``cor`` (BGR 0..1) a partir de ``centro`` clareia e tinge a cena.

    Cai como 1/(1+d^2) e some no ``alcance`` (px). Multiplica (tinge a pele e o
    fundo) e soma um pouco (aparece ate em parte escura).
    """
    if forca <= 0:
        return
    cx, cy = float(centro[0]), float(centro[1])
    a = int(alcance)
    x0, y0, lado = int(cx) - a, int(cy) - a, 2 * a
    r = _recorte(img, x0, y0, lado, lado)
    if r is None:
        return
    (fi, fl) = r
    # mapa de luz em 1/4 do tamanho (e suave, nao precisa de resolucao)
    n = max(8, lado // 4)
    g = (np.arange(n, dtype=np.float32) + 0.5) / n * 2 - 1           # -1..1
    d2 = g[None, :] ** 2 + g[:, None] ** 2
    queda = 1 / (1 + d2 * 30) * np.clip(1 - d2, 0, 1)               # 0 na borda do alcance
    # ganho (multiplica) e soma em 1/4, ampliados direto em 3 canais; a conta
    # final roda nas funcoes do OpenCV (paralelas), bem mais rapido que numpy
    cor = np.asarray(cor, np.float32)
    q = (queda * forca)[..., None] * cor
    ganho = cv2.resize(1 + q * 1.4, (lado, lado), interpolation=cv2.INTER_LINEAR)[fl]
    soma = cv2.resize(q * 70, (lado, lado), interpolation=cv2.INTER_LINEAR)[fl]
    base = img[fi].astype(np.float32)
    cv2.multiply(base, ganho, dst=base)
    cv2.add(base, soma, dst=base)
    img[fi] = cv2.convertScaleAbs(base)


def distorcer(img: np.ndarray, centro, raio_in: float, raio_out: float, giro: float,
              forca: float):
    """Ar girando entre ``raio_in`` e ``raio_out``: desloca o que esta atras na tangente.

    ``giro`` (rad) muda a cada quadro para a ondulacao andar; ``forca`` em px.
    """
    if forca <= 0.3:
        return
    cx, cy = float(centro[0]), float(centro[1])
    a = int(raio_out) + 2
    x0, y0 = int(cx) - a, int(cy) - a
    lado = 2 * a
    r = _recorte(img, x0, y0, lado, lado)
    if r is None:
        return
    (fi, fl) = r
    yy, xx = np.mgrid[0:lado, 0:lado].astype(np.float32)
    dx, dy = xx - (cx - x0), yy - (cy - y0)
    dist = np.sqrt(dx * dx + dy * dy) + 1e-3
    meio = (raio_in + raio_out) / 2
    meia = max(1.0, (raio_out - raio_in) / 2)
    anel = np.clip(1 - ((dist - meio) / meia) ** 2, 0, 1)
    ang = np.arctan2(dy, dx)
    onda = 0.6 + 0.4 * np.sin(ang * 5 + giro)
    desl = forca * anel * onda / dist                                  # deslocamento tangente
    mapx = xx - dy * desl + x0
    mapy = yy + dx * desl + y0
    # o remap devolve uma imagem nova, entao ler da propria img e seguro
    H, W = img.shape[:2]
    mapx = np.clip(mapx, 0, W - 1)
    mapy = np.clip(mapy, 0, H - 1)
    img[fi] = cv2.remap(img, mapx[fl], mapy[fl], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
