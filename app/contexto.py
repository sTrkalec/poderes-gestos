"""Contexto de um quadro: tudo que um poder pode consultar ou usar.

Rosto e mascara da pessoa sao caros, entao so sao calculados quando algum
poder pede (``ctx.rosto()`` / ``ctx.mascara()``), no maximo uma vez por quadro.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np

from .fumaca import Fumaca
from .fundo import Fundo, preparar_mascara
from .maos import EstadoMaos, Rosto
from .particulas import Particulas
from .som import Som

if TYPE_CHECKING:
    from .visao import Visao


@dataclass
class Contexto:
    visao: "Visao"
    particulas: Particulas
    fundo: Fundo
    som: Som
    fumaca: Optional[Fumaca] = None
    qualidade: str = "alta"
    # por quadro
    frame: Optional[np.ndarray] = None       # imagem original espelhada (nao desenhar nela)
    est: Optional[EstadoMaos] = None
    t: float = 0.0
    dt: float = 1 / 30
    t_ms: int = 0
    _rosto: object = field(default=None, repr=False)
    _mascara: Optional[np.ndarray] = field(default=None, repr=False)
    _mascara_peq: Optional[np.ndarray] = field(default=None, repr=False)
    _mascara_apagar: Optional[np.ndarray] = field(default=None, repr=False)
    _ganho: object = field(default=None, repr=False)

    def novo_quadro(self, frame: np.ndarray, est: EstadoMaos, t: float, dt: float, t_ms: int):
        self.frame, self.est, self.t, self.dt, self.t_ms = frame, est, t, dt, t_ms
        self._rosto = None
        self._mascara = None
        self._mascara_peq = None
        self._mascara_apagar = None
        self._ganho = None

    @property
    def largura(self) -> int:
        return self.frame.shape[1]

    @property
    def altura(self) -> int:
        return self.frame.shape[0]

    def rosto(self) -> Optional[Rosto]:
        if self._rosto is None:
            if self.est is not None and self.est.rosto is not None:
                self._rosto = self.est.rosto          # malha ja calculada neste quadro
            else:
                self._rosto = self.visao.rosto(self.frame, self.t_ms) or False
        return self._rosto or None

    def mascara_pequena(self) -> np.ndarray:
        if self._mascara_peq is None:
            self._mascara_peq = self.visao.mascara(self.frame, self.t_ms)
        return self._mascara_peq

    def mascara(self) -> np.ndarray:
        """Mascara da pessoa (0..1) no tamanho do quadro, com borda suave."""
        if self._mascara is None:
            self._mascara = preparar_mascara(self.mascara_pequena(), self.largura, self.altura)
        return self._mascara

    def mascara_apagar(self) -> np.ndarray:
        """Mascara mais folgada (cabelo e contorno inclusos) para sumir sem deixar fantasma."""
        if self._mascara_apagar is None:
            self._mascara_apagar = preparar_mascara(self.mascara_pequena(), self.largura,
                                                    self.altura, dilatar=17, suavizar=5.0,
                                                    limiar=0.12)
        return self._mascara_apagar

    def apagar_pessoa(self, img: np.ndarray, quantidade, caixa=None):
        """Atalho: troca a pessoa pelo fundo com a luz corrigida.

        A caixa (regiao processada) sai da PROPRIA mascara usada para apagar,
        com folga: uma caixa menor que a mascara corta o efeito com borda reta.
        """
        if caixa is None:
            caixa = _caixa_da_mascara(self.mascara_apagar(), margem=24)
            if caixa is None:
                return
        if self._ganho is None:
            self._ganho = self.fundo.correcao_luz(self.frame, self.mascara_pequena()) \
                if self.fundo.pronto else False
        self.fundo.apagar(img, self.mascara_apagar(), quantidade, caixa,
                          ganho=self._ganho if self._ganho is not False else None)

    def apagar_com_mascara(self, img: np.ndarray, mascara: np.ndarray, caixa=None):
        """Troca pelo fundo (luz corrigida) onde ``mascara`` (0..1, tamanho do quadro) manda.
        Para efeitos que desfazem a pessoa aos pedacos (ex.: virar corvos)."""
        if caixa is None:
            caixa = _caixa_da_mascara(mascara, margem=8)
            if caixa is None:
                return
        if self._ganho is None:
            self._ganho = self.fundo.correcao_luz(self.frame, self.mascara_pequena()) \
                if self.fundo.pronto else False
        self.fundo.apagar(img, mascara, 1.0, caixa,
                          ganho=self._ganho if self._ganho is not False else None)

    def sumir(self, img: np.ndarray, quantidade: float, usar_foto: bool = True):
        """Faz a pessoa sumir. Com ``usar_foto`` mostra a foto do fundo inteira
        (sem recorte); sem foto capturada, cai no recorte pela mascara."""
        if quantidade <= 0:
            return
        if usar_foto and self.fundo.mostrar_foto(img, quantidade):
            return
        self.apagar_pessoa(img, quantidade)

    def caixa_pessoa(self, margem: int = 0) -> tuple[int, int, int, int] | None:
        """Retangulo (x, y, w, h) da pessoa, a partir da mascara (com ``margem`` em px)."""
        m = self.mascara_pequena()
        ys, xs = np.nonzero(m > 0.5)
        if len(xs) < 50:
            return None
        s = self.largura / m.shape[1]
        x0, x1 = xs.min() * s, (xs.max() + 1) * s
        y0, y1 = ys.min() * s, (ys.max() + 1) * s
        return (int(x0) - margem, int(y0) - margem, int(x1 - x0) + 2 * margem,
                int(y1 - y0) + 2 * margem)


def _caixa_da_mascara(m: np.ndarray, margem: int = 0, passo: int = 8):
    """Retangulo (x, y, w, h) que contem todo pixel com mascara > 0 (amostrado a cada ``passo``)."""
    amostra = m[::passo, ::passo] > 0.005
    ys, xs = np.nonzero(amostra)
    if len(xs) == 0:
        return None
    x0, x1 = xs.min() * passo - passo - margem, (xs.max() + 2) * passo + margem
    y0, y1 = ys.min() * passo - passo - margem, (ys.max() + 2) * passo + margem
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)
