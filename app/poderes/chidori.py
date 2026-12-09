"""Chidori: uma mao aberta e a outra segurando o pulso dela -> raios na mao.

Depois de aceso, o Chidori fica preso a mao do raio (pode soltar o pulso, mexer e
girar). Feche a mao (soco) para apagar; some sozinho se a mao sair da tela.

Visual (luz, ver ``app/brilho.py``):
- raios de verdade, gerados a cada poucos quadros por deslocamento do ponto
  medio (o mesmo "zigue-zague fractal" de um relampago), com galhos; cada raio
  vive 1 a 3 quadros, o que da o tremido;
- nucleo branco fino e NITIDO (resolucao cheia) + brilho azul curto e um halo
  maior so em volta da mao;
- arcos pulando entre as pontas dos dedos;
- a luz branco-azulada pisca na cena (mao, rosto, parede).

Sons: ``chidori_inicio`` (estalo), ``chidori`` (os "mil passaros": pios
eletricos + chiado, em loop) e ``chidori_fim``. Gerados por codigo; um
``assets/sounds/<nome>.wav`` substitui o sintetizado.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..brilho import compor_luz, iluminar
from ..gestos import Segurar
from ..gestos.poses import analise_segurar_pulso, dedos_nao_enrolados, mao_do_raio
from ..som import TAXA, _env, ruido_filtrado, tom
from ..ui.desenho_mao import anel_progresso, desenhar_mao, pose_mao, PELE_2
from .base import Passo, Poder

ACENDER = 0.45          # s ate os raios chegarem na forca total
APAGAR = 0.3            # s do fim
SEM_MAO = 0.6
N_RAIOS = {"alta": 9, "baixa": 5}
ALCANCE = 2.6           # comprimento maximo de um raio, em escalas da mao
COR_NUCLEO = np.array([1.0, 1.0, 1.0], np.float32)          # BGR 0..1
COR_BRILHO = np.array([1.0, 0.80, 0.45], np.float32)        # azul claro
COR_HALO = np.array([1.0, 0.55, 0.20], np.float32)          # azul forte
COR_LUZ = (1.0, 0.85, 0.65)
PONTAS = (4, 8, 12, 16, 20)


# ---------------------------------------------------------------- raios
def relampago(p0, p1, rng: np.random.Generator, desvio: float = 0.22,
              niveis: int = 6) -> np.ndarray:
    """Zigue-zague de relampago de ``p0`` a ``p1`` (deslocamento do ponto medio).

    A cada nivel, o meio de cada trecho anda na perpendicular um valor aleatorio
    proporcional ao tamanho do trecho; o desvio cai pela metade por nivel. Devolve
    (2**niveis + 1, 2) pontos.
    """
    pts = np.array([p0, p1], np.float32)
    for _ in range(niveis):
        a, b = pts[:-1], pts[1:]
        meio = (a + b) / 2
        seg = b - a
        comp = np.linalg.norm(seg, axis=1, keepdims=True) + 1e-6
        perp = np.stack([-seg[:, 1], seg[:, 0]], 1) / comp
        meio += perp * rng.normal(0, desvio, (len(meio), 1)).astype(np.float32) * comp
        novo = np.empty((len(pts) * 2 - 1, 2), np.float32)
        novo[0::2], novo[1::2] = pts, meio
        pts = novo
        desvio *= 0.55
    return pts


class _Raio:
    __slots__ = ("pts", "galhos", "morre", "forca")

    def __init__(self, pts, galhos, morre, forca):
        self.pts, self.galhos, self.morre, self.forca = pts, galhos, morre, forca


def _novo_raio(origem, direcao, comp, rng, t) -> _Raio:
    fim = origem + direcao * comp
    pts = relampago(origem, fim, rng)
    galhos = []
    for _ in range(rng.integers(1, 4)):
        i = int(rng.integers(len(pts) // 5, len(pts) * 4 // 5))
        ang = math.atan2(direcao[1], direcao[0]) + rng.choice([-1, 1]) * rng.uniform(0.35, 0.9)
        resto = comp * rng.uniform(0.25, 0.55)
        d = np.array([math.cos(ang), math.sin(ang)], np.float32)
        galhos.append(relampago(pts[i], pts[i] + d * resto, rng, desvio=0.25, niveis=4))
    return _Raio(pts, galhos, t + rng.uniform(0.03, 0.10), rng.uniform(0.6, 1.0))


# ---------------------------------------------------------------- sons
def som_inicio() -> np.ndarray:
    n = int(0.35 * TAXA)
    estalo = ruido_filtrado(0.35, 6000, ataque=0.001, queda=0.06, semente=21)
    return ((estalo * 0.9 + tom(2600, 900, 0.35, queda=0.08) * 0.3) * _env(n, 0.001, 0.3)
            ).astype(np.float32)


def som_passaros(duracao: float = 2.0, semente: int = 22) -> np.ndarray:
    """Os 'mil passaros': muitos pios eletricos curtos + chiado + zumbido. Emenda (loop)."""
    rng = np.random.default_rng(semente)
    n = int(duracao * TAXA)
    s = np.zeros(n, np.float32)
    pio_n = int(0.018 * TAXA)
    tp = np.arange(pio_n) / TAXA
    for _ in range(int(duracao * 110)):                      # ~110 pios por segundo
        f0, f1 = rng.uniform(3200, 5200), rng.uniform(1800, 3000)
        f = np.linspace(f0, f1, pio_n)
        pio = np.sin(2 * np.pi * np.cumsum(f) / TAXA) * np.exp(-tp / 0.006) * rng.uniform(0.3, 1)
        i = int(rng.integers(0, n - pio_n))
        s[i:i + pio_n] += pio.astype(np.float32)
    chiado = ruido_filtrado(duracao, 7000, ataque=0.001, queda=1e6, semente=semente + 1)
    estalos = (rng.random(n) < 0.004).astype(np.float32) * rng.normal(0, 1, n).astype(np.float32)
    t = np.arange(n) / TAXA
    zumbido = np.sign(np.sin(2 * np.pi * 95 * t)) * 0.12
    s = s * 0.55 + chiado * 0.25 + estalos * 1.5 + zumbido
    cruz = int(0.06 * TAXA)
    s[:cruz] = s[:cruz] * np.linspace(0, 1, cruz) + s[-cruz:] * np.linspace(1, 0, cruz)
    s = s[:-cruz]
    return (s / (np.max(np.abs(s)) + 1e-6) * 0.8).astype(np.float32)


def som_fim() -> np.ndarray:
    n = int(0.5 * TAXA)
    return ((ruido_filtrado(0.5, 4000, ataque=0.001, queda=0.12, varredura=-0.8, semente=23)
             * 0.7 + tom(1500, 200, 0.5, queda=0.12) * 0.25) * _env(n, 0.001, 0.4)
            ).astype(np.float32)


# ---------------------------------------------------------------- poder
class Chidori(Poder):
    id = "chidori"
    nome = "Chidori"
    gesto = ("Abra UMA mão (dedos esticados ou em garra) e segure o PULSO dela com a outra "
             "mão. Segure meio segundo: raios estalam na mão. Depois pode soltar o pulso; "
             "feche a mão (soco) para apagar.")
    cor = (255, 230, 170)
    ordem = 4
    duracao = float("inf")
    cooldown = 1.0
    prioridade = 4
    grupo = "mao_energia"

    def __init__(self):
        super().__init__()
        self.rng = np.random.default_rng()
        self._reset()

    def _reset(self):
        self.mao = None             # pontos da mao do raio (21, 2) no quadro atual
        self.escala = 0.0
        self.raios: list[_Raio] = []
        self.ultima_mao = -1.0
        self.viu_mao = False
        self.fim = None
        self.fechada_desde = None

    def criar_gatilho(self):
        return Segurar("segurar_pulso", segundos=0.5)

    # ------------------------------------------------------------ ciclo
    def ao_comecar_gesto(self, ctx):
        ctx.som.tocar("chidori_inicio", som_inicio, volume=0.45)

    def ao_ativar(self, ctx):
        self._reset()
        ctx.som.tocar_loop("chidori", som_passaros, volume=0.5)

    def ao_desativar(self, ctx):
        if ctx is not None:
            ctx.som.parar("chidori", fade=0.15)

    def _comecar_fim(self, ctx):
        if self.fim is None:
            self.fim = ctx.t
            ctx.som.parar("chidori", fade=0.1)
            ctx.som.tocar("chidori_fim", som_fim, volume=0.5)

    def atualizar(self, ctx) -> bool:
        if self.fim is not None:
            return ctx.t - self.fim < APAGAR
        est = ctx.est
        m = None
        if est is not None and est.maos:
            m = mao_do_raio(est)
            if m is None:                       # ja soltou o pulso: segue a mao mais perto
                ref = self.mao.mean(0) if self.mao is not None else None
                m = min(est.maos, key=lambda q: float(np.linalg.norm(q.centro - ref))
                        if ref is not None else 0)
            if dedos_nao_enrolados(m) <= 1:     # soco apaga
                self.fechada_desde = self.fechada_desde or ctx.t
                if ctx.t - self.fechada_desde > 0.12:
                    self._comecar_fim(ctx)
                    return True
            else:
                self.fechada_desde = None
        if m is not None:
            self.viu_mao = True
            self.ultima_mao = ctx.t
            self.mao = m.pts.copy()
            self.escala = max(m.escala, float(np.linalg.norm(m.pts[5] - m.pts[17])) * 1.35)
        elif self.viu_mao:
            if ctx.t - self.ultima_mao > SEM_MAO:
                self._comecar_fim(ctx)
        else:
            # botao Testar / autoteste: mao de mentira no meio da tela, 3 s
            if self.mao is None:
                falsa = pose_mao((ctx.largura * 0.5, ctx.altura * 0.62), ctx.altura * 0.12, 180)
                self.mao, self.escala = falsa.pts.copy(), falsa.escala
            if self.tempo(ctx) > 3.0:
                self._comecar_fim(ctx)
        self._renovar_raios(ctx)
        return True

    def _renovar_raios(self, ctx):
        if self.mao is None:
            return
        t = ctx.t
        self.raios = [r for r in self.raios if r.morre > t]
        forca = min(1.0, self.tempo(ctx) / ACENDER)
        alvo = max(2, int(round(N_RAIOS.get(ctx.qualidade, 9) * (0.35 + 0.65 * forca))))
        centro = self.mao[[0, 5, 9, 13, 17]].mean(0)
        while len(self.raios) < alvo:
            if self.rng.random() < 0.65:                          # sai de uma ponta de dedo
                o = self.mao[PONTAS[int(self.rng.integers(0, 5))]]
            else:                                                 # ou da palma
                o = centro + self.rng.normal(0, 0.25, 2).astype(np.float32) * self.escala
            fora = o - centro
            ang = math.atan2(fora[1], fora[0]) + self.rng.normal(0, 0.9)
            d = np.array([math.cos(ang), math.sin(ang)], np.float32)
            comp = self.escala * self.rng.uniform(0.6, ALCANCE) * (0.5 + 0.5 * forca)
            self.raios.append(_novo_raio(o.astype(np.float32), d, comp, self.rng, t))
        # arcos entre pontas de dedos (curtos, quase sempre ligados)
        if self.rng.random() < 0.7:
            i, j = self.rng.choice(5, 2, replace=False)
            a, b = self.mao[PONTAS[i]], self.mao[PONTAS[j]]
            pts = relampago(a, b, self.rng, desvio=0.3, niveis=4)
            self.raios.append(_Raio(pts, [], t + 0.034, 0.7))

    # ------------------------------------------------------------ desenho
    def desenhar(self, img, ctx):
        if self.mao is None or not self.raios and self.fim is None:
            return
        intens = min(1.0, 0.3 + self.tempo(ctx) / ACENDER)
        if self.fim is not None:
            f = min(1.0, (ctx.t - self.fim) / APAGAR)
            intens *= (1 - f) ** 2
            if f >= 1:
                return
        esc = self.escala
        centro = self.mao[[0, 5, 9, 13, 17]].mean(0)
        pisca = float(self.rng.uniform(0.55, 1.0))

        # so o retangulo onde ha raio (mais folga para o brilho): bem menor que um
        # quadrado fixo em volta da mao
        todos = np.concatenate([r.pts for r in self.raios] + [self.mao], 0)
        folga = int(esc * 0.5) + 8
        x0, y0 = (np.floor(todos.min(0)) - folga).astype(int)
        x1, y1 = (np.ceil(todos.max(0)) + folga).astype(int)
        H, W = img.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        w, h = x1 - x0, y1 - y0

        # fundo claro: menos luz somada e mais "corpo" escuro atras do brilho
        claro = float(np.clip((np.mean(cv2.mean(img[y0:y1:4, x0:x1:4])[:3]) - 110) / 110, 0, 1))
        iluminar(img, centro, esc * 5.0, COR_LUZ, forca=0.35 * intens * pisca * (1 - 0.6 * claro))

        nucleo = np.zeros((h, w), np.uint8)
        desloc = np.array([x0, y0], np.float32)
        for r in self.raios:
            v = int(255 * r.forca)
            q = np.round((r.pts - desloc) * 4).astype(np.int32)        # 2 bits de subpixel
            cv2.polylines(nucleo, [q], False, v, 2, cv2.LINE_AA, shift=2)
            for g in r.galhos:
                q = np.round((g - desloc) * 4).astype(np.int32)
                cv2.polylines(nucleo, [q], False, int(v * 0.7), 1, cv2.LINE_AA, shift=2)
        n = nucleo.astype(np.float32) * (1 / 255)
        perto = cv2.GaussianBlur(n, (0, 0), max(1.5, esc * 0.03))
        peq = cv2.resize(n, (max(2, w // 4), max(2, h // 4)), interpolation=cv2.INTER_AREA)
        longe = cv2.resize(cv2.GaussianBlur(peq, (0, 0), max(1.0, esc * 0.05)), (w, h),
                           interpolation=cv2.INTER_LINEAR)
        # brilho azul de chakra concentrado na mao (fraco: a mao nao pode estourar)
        cx, cy = centro[0] - x0, centro[1] - y0
        gx = (np.arange(w, dtype=np.float32) - cx) / max(esc, 1.0)
        gy = (np.arange(h, dtype=np.float32) - cy) / max(esc, 1.0)
        nuvem = np.exp(-(gx[None, :] ** 2 + gy[:, None] ** 2) / 0.5) * 0.18 * pisca
        em = (n[..., None] * COR_NUCLEO * 1.15 + perto[..., None] * COR_BRILHO * 1.3
              + longe[..., None] * COR_HALO * 1.1 + nuvem[..., None] * COR_HALO)
        corpo = np.clip(perto * 1.8 + longe * 1.0, 0, 0.9) * (0.35 + 0.9 * claro)
        compor_luz(img, em, x0, y0, intensidade=intens * (1 - 0.25 * claro), cobertura=corpo,
                   absorcao=(0.3, 0.6, 0.85))

    # ------------------------------------------------------------ guia
    def passos(self):
        return [
            Passo("Abra UMA mão (dedos esticados ou em garra, pode apontar para baixo) e "
                  "segure o PULSO dela com a outra mão.", _ilustra_gesto),
            Passo("Segure meio segundo: os raios estalam na mão. Pode soltar o pulso e "
                  "mexer a mão; feche a mão (soco) para apagar.", _ilustra_raios),
        ]

    def checklist(self, est):
        a = analise_segurar_pulso(est)
        return [("Duas mãos na câmera", a["duas_maos"]),
                ("Uma mão aberta ou em garra", a["mao_aberta"]),
                ("A outra segurando o pulso dela", a["segurando_pulso"])]

    def desenhar_icone(self, img, x, y, w, h, t):
        _ilustra_raios(img, x, y, w, h, t)


# ---------------------------------------------------------------- ilustracoes
def _maos_ilustracao(x, y, w, h):
    s = min(w, h)
    raio = pose_mao((x + w / 2, y + h * 0.62), s * 0.26, 180)
    pulso = raio.pts[0]
    outra = pose_mao((pulso[0] - s * 0.02, pulso[1] - s * 0.06), s * 0.22, 90, (), False,
                     "Left", espelhar=True)
    return raio, outra


def _ilustra_gesto(img, x, y, w, h, t):
    raio, outra = _maos_ilustracao(x, y, w, h)
    desenhar_mao(img, raio)
    desenhar_mao(img, outra, pele=PELE_2)
    s = min(w, h)
    anel_progresso(img, (x + w * 0.82, y + h * 0.2), s * 0.1, (t % 1.2) / 1.2)


def _ilustra_raios(img, x, y, w, h, t):
    raio, outra = _maos_ilustracao(x, y, w, h)
    desenhar_mao(img, raio)
    desenhar_mao(img, outra, pele=PELE_2)
    rng = np.random.default_rng(int(t * 15))
    esc = raio.escala
    nucleo = np.zeros(img.shape[:2], np.uint8)
    c = raio.pts[[0, 5, 9, 13, 17]].mean(0)
    for k in range(5):
        o = raio.pts[PONTAS[k]]
        ang = math.atan2(o[1] - c[1], o[0] - c[0]) + rng.normal(0, 0.6)
        d = np.array([math.cos(ang), math.sin(ang)], np.float32)
        p = relampago(o, o + d * esc * rng.uniform(0.6, 1.4), rng, niveis=4)
        cv2.polylines(nucleo, [p.astype(np.int32)], False, 255, 1, cv2.LINE_AA)
    n = nucleo.astype(np.float32) / 255
    em = n[..., None] * COR_NUCLEO + cv2.GaussianBlur(n, (0, 0), 2.5)[..., None] * COR_BRILHO * 2
    compor_luz(img, em, 0, 0)
