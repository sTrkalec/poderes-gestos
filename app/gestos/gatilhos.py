"""Gatilhos genericos: o que precisa acontecer para um poder disparar.

Tres tipos basicos, combinaveis:

- ``Segurar(pose, segundos)``: pose estatica mantida por um tempo.
- ``Sequencia([passo1, passo2, ...], janela)``: combo; cada passo e outro
  gatilho e o combo inteiro tem que caber na janela de tempo.
- ``Movimento(ponto, detector, ...)``: trajetoria de um ponto da mao
  (ex.: ponta do indicador) analisada por uma funcao (circulo, golpe rapido...).

Todos tem ``atualizar(est) -> bool`` (True no quadro em que disparam),
``reiniciar()`` e ``progresso`` (0..1) para a interface mostrar.
"""
from __future__ import annotations

from collections import deque
from typing import Callable, Optional, Sequence as Seq

import numpy as np

from ..maos import EstadoMaos
from .poses import POSES, FuncaoPose


def _resolver_pose(p: str | FuncaoPose) -> tuple[FuncaoPose, str]:
    if isinstance(p, str):
        return POSES[p][0], p
    return p, getattr(p, "nome_pose", getattr(p, "__name__", "pose"))


class Gatilho:
    nome = "gatilho"

    def atualizar(self, est: EstadoMaos) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def reiniciar(self) -> None:
        pass

    @property
    def progresso(self) -> float:
        return 0.0

    def descrever(self) -> str:
        return f"{self.nome} {self.progresso:.0%}"


class Segurar(Gatilho):
    """Dispara quando a pose fica verdadeira por ``segundos`` seguidos.

    ``tolerancia``: falhas curtas de deteccao (mao piscando) nao zeram a contagem.
    """

    def __init__(self, pose: str | FuncaoPose, segundos: float = 0.5, tolerancia: float = 0.15):
        self.fn, self.nome = _resolver_pose(pose)
        self.segundos = segundos
        self.tolerancia = tolerancia
        self.reiniciar()

    def reiniciar(self):
        self._inicio: Optional[float] = None
        self._ultimo_ok: Optional[float] = None
        self._disparou = False
        self._prog = 0.0

    def atualizar(self, est: EstadoMaos) -> bool:
        t = est.t
        if self.fn(est):
            if self._inicio is None:
                self._inicio = t
            self._ultimo_ok = t
        elif self._ultimo_ok is None or t - self._ultimo_ok > self.tolerancia:
            self._inicio = None
            self._ultimo_ok = None
            self._disparou = False   # soltou a pose: pode disparar de novo
        if self._inicio is None:
            self._prog = 0.0
            return False
        dur = t - self._inicio
        self._prog = min(1.0, dur / self.segundos) if self.segundos > 0 else 1.0
        if dur >= self.segundos and not self._disparou:
            self._disparou = True
            return True
        return False

    @property
    def progresso(self) -> float:
        return 0.0 if self._disparou else self._prog


class Sequencia(Gatilho):
    """Combo: passos em ordem, todos dentro de ``janela`` segundos.

    A janela conta a partir do momento em que o primeiro passo completa.
    """

    def __init__(self, passos: Seq[Gatilho], janela: float = 3.0, nome: str = "combo"):
        self.passos = list(passos)
        self.janela = janela
        self.nome = nome
        self.reiniciar()

    def reiniciar(self):
        self.indice = 0
        self._inicio: Optional[float] = None
        for p in self.passos:
            p.reiniciar()

    def atualizar(self, est: EstadoMaos) -> bool:
        if self._inicio is not None and est.t - self._inicio > self.janela:
            self.reiniciar()
        passo = self.passos[self.indice]
        if passo.atualizar(est):
            if self.indice == 0:
                self._inicio = est.t
            self.indice += 1
            if self.indice >= len(self.passos):
                self.reiniciar()
                return True
            self.passos[self.indice].reiniciar()
        return False

    @property
    def progresso(self) -> float:
        n = len(self.passos)
        atual = self.passos[self.indice].progresso if self.indice < n else 0.0
        return (self.indice + atual) / n

    @property
    def tempo_restante(self) -> Optional[float]:
        return None if self._inicio is None else self.janela

    def descrever(self) -> str:
        nomes = [("[x]" if i < self.indice else "[>]" if i == self.indice else "[ ]") + p.nome
                 for i, p in enumerate(self.passos)]
        return " ".join(nomes)


# --------------------------------------------------------------- movimento
Trajetoria = list[tuple[float, np.ndarray]]
FuncaoPonto = Callable[[EstadoMaos], Optional[np.ndarray]]
Detector = Callable[[Trajetoria, EstadoMaos], bool]


class Movimento(Gatilho):
    """Guarda a trajetoria de um ponto e dispara quando ``detector`` aprova.

    - ``ponto(est)`` devolve a posicao (pixels) ou None se nao der para medir
      (ex.: pose errada); None por mais de ``tolerancia`` limpa a trajetoria.
    - ``janela``: so os ultimos N segundos de trajetoria sao analisados.
    - ``intervalo``: depois de disparar, ignora o resto do mesmo movimento.
    """

    def __init__(self, ponto: FuncaoPonto, detector: Detector, janela: float = 1.0,
                 tolerancia: float = 0.15, nome: str = "movimento", intervalo: float = 0.5):
        self.intervalo = intervalo
        self.ponto = ponto
        self.detector = detector
        self.janela = janela
        self.tolerancia = tolerancia
        self.nome = nome
        self.reiniciar()

    def reiniciar(self):
        self.traj: deque[tuple[float, np.ndarray]] = deque()
        self._ultimo_ok: Optional[float] = None
        self._t_disparo = -1e9
        self.ultimo_disparo: Optional[Trajetoria] = None

    def atualizar(self, est: EstadoMaos) -> bool:
        if est.t - self._t_disparo < self.intervalo:
            return False
        p = self.ponto(est)
        if p is None:
            if self._ultimo_ok is not None and est.t - self._ultimo_ok > self.tolerancia:
                self.traj.clear()
            return False
        self._ultimo_ok = est.t
        self.traj.append((est.t, np.asarray(p, dtype=np.float32)))
        while self.traj and est.t - self.traj[0][0] > self.janela:
            self.traj.popleft()
        if len(self.traj) >= 3 and self.detector(list(self.traj), est):
            self.ultimo_disparo = list(self.traj)
            self._t_disparo = est.t
            self.traj.clear()
            return True
        return False

    @property
    def progresso(self) -> float:
        return min(1.0, len(self.traj) / 15) * 0.5 if self.traj else 0.0


class Condicao(Gatilho):
    """Pose instantanea (Segurar com tempo zero), util como passo de combo."""

    def __init__(self, pose: str | FuncaoPose):
        self._s = Segurar(pose, 0.0, 0.0)
        self.nome = self._s.nome

    def reiniciar(self):
        self._s.reiniciar()

    def atualizar(self, est):
        return self._s.atualizar(est)


# --------------------------------------------------------------- detectores prontos
def golpe_rapido(vel_min_escalas: float = 9.0, dist_min_escalas: float = 1.5) -> Detector:
    """Movimento rapido em qualquer direcao (velocidade medida em 'maos por segundo')."""
    def det(traj: Trajetoria, est: EstadoMaos) -> bool:
        m = est.uma
        if m is None:
            return False
        esc = m.escala
        (t0, p0), (t1, p1) = traj[max(0, len(traj) - 5)], traj[-1]
        dt = max(t1 - t0, 1e-3)
        d = float(np.linalg.norm(p1 - p0))
        return d / dt > vel_min_escalas * esc and d > dist_min_escalas * esc
    return det


def circulo(raio_min_escalas: float = 0.8, fechamento: float = 0.45) -> Detector:
    """Trajetoria que da (quase) uma volta completa em torno do proprio centro."""
    def det(traj: Trajetoria, est: EstadoMaos) -> bool:
        if len(traj) < 12:
            return False
        pts = np.array([p for _, p in traj])
        c = pts.mean(axis=0)
        rel = pts - c
        raios = np.linalg.norm(rel, axis=1)
        r = float(raios.mean())
        m = est.uma
        if m is None or r < raio_min_escalas * m.escala:
            return False
        if raios.std() > 0.35 * r:                       # muito irregular
            return False
        ang = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
        volta = abs(float(ang[-1] - ang[0]))
        fecha = float(np.linalg.norm(pts[-1] - pts[0])) < fechamento * 2 * r
        return volta > 1.75 * np.pi and fecha
    return det


def varredura(direcao: Seq[float], dist_min_escalas: float = 3.0,
              desvio_max: float = 0.45) -> Detector:
    """Deslocamento grande e reto numa direcao (ex.: (0, 1) = para baixo)."""
    d = np.asarray(direcao, dtype=np.float32)
    d /= np.linalg.norm(d)

    def det(traj: Trajetoria, est: EstadoMaos) -> bool:
        m = est.uma
        if m is None:
            return False
        desloc = traj[-1][1] - traj[0][1]
        ao_longo = float(np.dot(desloc, d))
        lateral = abs(float(desloc[0] * d[1] - desloc[1] * d[0]))
        return ao_longo > dist_min_escalas * m.escala and lateral < desvio_max * ao_longo
    return det
