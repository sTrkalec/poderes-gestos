"""Texto com acentos sobre imagens OpenCV.

O ``cv2.putText`` so tem fontes Hershey, sem "ç" nem "ã". Renderizamos com
Pillow (fonte TrueType do sistema) e guardamos cada texto pronto num cache,
porque o mesmo rotulo e desenhado todo quadro.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_CANDIDATAS = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


@lru_cache(maxsize=32)
def _fonte(tamanho: int) -> ImageFont.ImageFont:
    for c in _CANDIDATAS:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, tamanho)
            except OSError:
                continue
    return ImageFont.load_default(size=tamanho)


@lru_cache(maxsize=512)
def _render(texto: str, tamanho: int, cor: tuple[int, int, int],
            sombra: bool) -> tuple[np.ndarray, np.ndarray]:
    """Devolve (rgb float, alfa float) do texto. ``cor`` em BGR."""
    f = _fonte(tamanho)
    x0, y0, x1, y1 = f.getbbox(texto or " ")
    pad = 3 if sombra else 1
    w, h = max(1, x1 + pad * 2), max(1, y1 + pad * 2)
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    d.text((pad, pad), texto, font=f, fill=255)
    alfa = np.asarray(img, np.float32) / 255.0
    if sombra:
        sh = Image.new("L", (w, h), 0)
        ImageDraw.Draw(sh).text((pad + 2, pad + 2), texto, font=f, fill=200)
        alfa_s = np.asarray(sh, np.float32) / 255.0
    else:
        alfa_s = np.zeros_like(alfa)
    cor_arr = np.array(cor, np.float32)
    rgb = alfa[..., None] * cor_arr          # cor do texto; sombra e preta
    a = np.maximum(alfa, alfa_s)
    return rgb, a


def medir(texto: str, tamanho: int) -> tuple[int, int]:
    rgb, _ = _render(texto, tamanho, (255, 255, 255), False)
    return rgb.shape[1], rgb.shape[0]


def escrever(img: np.ndarray, texto: str, pos: tuple[int, int], tamanho: int = 20,
             cor=(255, 255, 255), sombra: bool = True, ancora: str = "esq") -> tuple[int, int]:
    """Escreve ``texto`` com o canto superior esquerdo em ``pos``.

    ``ancora``: "esq", "centro" ou "dir" (alinhamento horizontal em ``pos``).
    Devolve (largura, altura) do texto.
    """
    rgb, a = _render(texto, int(tamanho), tuple(int(c) for c in cor), sombra)
    h, w = a.shape
    x, y = int(pos[0]), int(pos[1])
    if ancora == "centro":
        x -= w // 2
    elif ancora == "dir":
        x -= w
    H, W = img.shape[:2]
    xa, ya, xb, yb = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if xb <= xa or yb <= ya:
        return w, h
    sub = img[ya:yb, xa:xb].astype(np.float32)
    aa = a[ya - y:yb - y, xa - x:xb - x, None]
    cc = rgb[ya - y:yb - y, xa - x:xb - x]
    img[ya:yb, xa:xb] = (sub * (1 - aa) + cc).astype(np.uint8)
    return w, h


def quebrar_linhas(texto: str, tamanho: int, largura_max: int) -> list[str]:
    linhas, atual = [], ""
    for palavra in texto.split():
        teste = f"{atual} {palavra}".strip()
        if medir(teste, tamanho)[0] <= largura_max or not atual:
            atual = teste
        else:
            linhas.append(atual)
            atual = palavra
    if atual:
        linhas.append(atual)
    return linhas
