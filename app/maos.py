"""Representacao de uma mao detectada e medidas geometricas sobre ela.

Indices dos 21 pontos do MediaPipe:
0 pulso | 1-4 polegar | 5-8 indicador | 9-12 medio | 13-16 anelar | 17-20 minimo
(em cada dedo: base/MCP, PIP, DIP, ponta).

Tudo aqui trabalha em coordenadas da imagem ESPELHADA (a que a pessoa ve).
As medidas de dedo esticado/dobrado usam os pontos 3D "do mundo" (em metros,
centrados na mao), que nao sofrem com perspectiva como os pontos 2D.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

POLEGAR, INDICADOR, MEDIO, ANELAR, MINIMO = range(5)
NOMES_DEDOS = ["polegar", "indicador", "medio", "anelar", "minimo"]
# (base, pip, dip, ponta) de cada dedo
JUNTAS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
CONEXOES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
            (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
            (17, 18), (18, 19), (19, 20)]

ESTICADO = 1
DOBRADO = -1
INDEFINIDO = 0


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0.0


@dataclass
class Mao:
    pts: np.ndarray            # (21, 2) em pixels da imagem exibida
    mundo: np.ndarray          # (21, 3) em metros
    lado: str = "Right"        # lado real da pessoa ("Right"/"Left")
    score: float = 1.0
    extra: dict = field(default_factory=dict)

    # ---------- medidas basicas ----------
    @cached_property
    def escala(self) -> float:
        """Tamanho da mao em pixels (pulso ate a base do dedo medio)."""
        return max(float(np.linalg.norm(self.pts[9] - self.pts[0])), 1.0)

    @cached_property
    def centro(self) -> np.ndarray:
        return self.pts[[0, 5, 9, 13, 17]].mean(axis=0)

    @cached_property
    def centro_palma(self) -> np.ndarray:
        return self.pts[[0, 5, 9, 13, 17]].mean(axis=0) * 0.6 + self.pts[9] * 0.4

    def ponta(self, dedo: int) -> np.ndarray:
        return self.pts[JUNTAS[dedo][3]]

    # ---------- dedos ----------
    @cached_property
    def retidao(self) -> list[float]:
        """Para cada dedo, cosseno entre os segmentos base->meio e meio->ponta.

        ~1 = dedo reto, <= 0 = dedo dobrado. Calculado em 3D.
        """
        r = []
        for i, (b, p, d, t) in enumerate(JUNTAS):
            if i == POLEGAR:
                a, c = self.mundo[p] - self.mundo[b], self.mundo[t] - self.mundo[d]
            else:
                a, c = self.mundo[p] - self.mundo[b], self.mundo[t] - self.mundo[p]
            r.append(float(np.dot(_unit(a), _unit(c))))
        return r

    @cached_property
    def dedos(self) -> list[int]:
        """Estado de cada dedo: ESTICADO, DOBRADO ou INDEFINIDO."""
        est = []
        for i, cosv in enumerate(self.retidao):
            if i == POLEGAR:
                # polegar: reto E longe da base do indicador
                longe = np.linalg.norm(self.mundo[4] - self.mundo[5]) > \
                    0.9 * np.linalg.norm(self.mundo[3] - self.mundo[5])
                est.append(ESTICADO if cosv > 0.7 and longe else
                           DOBRADO if cosv < 0.3 or not longe else INDEFINIDO)
                continue
            # ponta mais perto do pulso que a junta do meio = dobrado com certeza
            b, p, _, t = JUNTAS[i]
            enrolado = np.linalg.norm(self.mundo[t] - self.mundo[0]) < \
                np.linalg.norm(self.mundo[p] - self.mundo[0])
            if cosv > 0.6 and not enrolado:
                est.append(ESTICADO)
            elif cosv < 0.2 or enrolado:
                est.append(DOBRADO)
            else:
                est.append(INDEFINIDO)
        return est

    def esticados(self, *dedos: int) -> bool:
        return all(self.dedos[d] == ESTICADO for d in dedos)

    def dobrados(self, *dedos: int) -> bool:
        return all(self.dedos[d] == DOBRADO for d in dedos)

    def nao_esticados(self, *dedos: int) -> bool:
        return all(self.dedos[d] != ESTICADO for d in dedos)

    @property
    def aberta(self) -> bool:
        return self.esticados(INDICADOR, MEDIO, ANELAR, MINIMO)

    @property
    def punho(self) -> bool:
        return self.dobrados(INDICADOR, MEDIO, ANELAR, MINIMO)

    def direcao_dedo(self, dedo: int) -> np.ndarray:
        """Vetor unitario 2D da base ate a ponta do dedo."""
        b, _, _, t = JUNTAS[dedo]
        return _unit(self.pts[t] - self.pts[b])

    @cached_property
    def direcao_mao(self) -> np.ndarray:
        """Vetor unitario 2D do pulso para a base do dedo medio."""
        return _unit(self.pts[9] - self.pts[0])

    # ---------- orientacao da palma ----------
    @cached_property
    def normal_palma(self) -> np.ndarray:
        """Vetor 3D unitario saindo da palma.

        Eixos: x para a direita, y para baixo, z para longe da camera.
        Palma virada para a camera => z negativo; palma para cima => y negativo.
        """
        v1 = self.mundo[5] - self.mundo[0]
        v2 = self.mundo[17] - self.mundo[0]
        n = _unit(np.cross(v1, v2))
        # Com a imagem espelhada, na mao direita com a palma para a camera o
        # produto vetorial aponta para longe (z+); por isso invertemos.
        return -n if self.lado == "Right" else n

    @property
    def palma_para_camera(self) -> bool:
        return self.normal_palma[2] < -0.5

    @property
    def palma_para_cima(self) -> bool:
        return self.normal_palma[1] < -0.5

    @property
    def palma_para_baixo(self) -> bool:
        return self.normal_palma[1] > 0.5

    def resumo(self) -> str:
        sim = {ESTICADO: "E", DOBRADO: "d", INDEFINIDO: "?"}
        return "".join(sim[d] for d in self.dedos)


@dataclass
class Rosto:
    caixa: tuple[int, int, int, int]       # x, y, w, h
    olho_dir: np.ndarray
    olho_esq: np.ndarray
    nariz: np.ndarray
    boca: np.ndarray
    score: float = 1.0


@dataclass
class EstadoMaos:
    """Tudo que o reconhecedor de gestos enxerga num quadro."""
    maos: list[Mao]
    t: float
    largura: int
    altura: int

    @property
    def duas(self) -> tuple[Mao, Mao] | None:
        if len(self.maos) < 2:
            return None
        a, b = self.maos[0], self.maos[1]
        # ordena: primeiro a que esta mais a esquerda na tela
        return (a, b) if a.centro[0] <= b.centro[0] else (b, a)

    @property
    def uma(self) -> Mao | None:
        return self.maos[0] if self.maos else None

    def por_lado(self, lado: str) -> Mao | None:
        for m in self.maos:
            if m.lado == lado:
                return m
        return None
