"""Rasengan: mao aberta com a palma para cima -> uma esfera de energia azul gira na palma.

A esfera cresce em ~1 s e acompanha a mao. Feche a mao (ou vire a palma para
baixo) e ela se desfaz num estouro de luz.

Visual inspirado no anime, mas tratado como LUZ (ver ``app/brilho.py``):
- nucleo branco, casca azul com aro nitido;
- dezenas de riscos de vento em ESPIRAL, nitidos, girando rapido (uma textura
  polar girada por quadro com ``cv2.remap``); uma segunda camada mais fraca gira
  ao contrario, como o lado de tras de uma bola translucida;
- um anel de vento achatado gira em volta (a metade de tras some atras da esfera);
- o ar em volta entorta o fundo e a luz azul bate na mao e no rosto.

Sons: ``rasengan_carga`` (formando), ``rasengan`` (giro continuo, em loop) e
``rasengan_fim`` (estouro). Gerados por codigo; um ``assets/sounds/<nome>.wav``
substitui o sintetizado.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..brilho import compor_luz, distorcer, iluminar
from ..gestos import Segurar
from ..gestos.poses import analise_palma_frente, dedos_nao_enrolados, mao_palma_frente
from ..som import TAXA, _env, ruido_filtrado, tom
from ..ui.desenho_mao import anel_progresso, desenhar_mao, pose_mao
from .base import Passo, Poder

FORMAR = 0.9           # s para a esfera crescer
DESFAZER = 0.35        # s do estouro final
SEM_MAO = 0.6          # s sem ver a mao ate desfazer
PREVISAO = 0.035       # s de movimento previsto (compensa o atraso da deteccao)
TAM = 0.62             # raio da esfera em "escalas" da mao (pulso -> base do medio)
COR_NUCLEO = np.array([1.0, 1.0, 0.98], np.float32)    # BGR 0..1
COR_RISCO = np.array([1.0, 0.95, 0.82], np.float32)    # riscos de vento: branco azulado
COR_CASCA = np.array([1.0, 0.70, 0.32], np.float32)    # corpo azul
COR_BORDA = np.array([1.0, 0.85, 0.55], np.float32)    # aro ciano
COR_LUZ = (1.0, 0.62, 0.25)

EXT = 1.6       # meia largura do quadro da esfera, em raios (sobra para o anel e o brilho)
ANEL_ACHATADO = 0.30    # o anel de vento e um disco visto quase de lado
GIRO_FRENTE = 11.0      # rad/s da camada da frente
GIRO_TRAS = -7.0        # camada de tras gira ao contrario
GIRO_ANEL = 14.0


# ---------------------------------------------------------------- esfera
# Visual do anime: nucleo branco, casca azul com aro nitido e DEZENAS de riscos de
# vento em espiral, nitidos, girando rapido; um anel de vento achatado em volta.
# Os riscos ficam numa TEXTURA polar (linhas = angulo, colunas = raio) gerada uma
# vez. Por quadro so giramos a textura (cv2.remap), em resolucao cheia: nitido e
# barato. (A versao anterior desenhava em meia resolucao com bloom forte e ficava
# uma mancha borrada - teste real de 09/12/2026.)
class _Vortice:
    ANG = 720           # linhas da textura (angulo 0..2pi)
    RAD = 256           # colunas (raio 0..EXT)

    def __init__(self, semente: int = 7, n_riscos: int = 70):
        rng = np.random.default_rng(semente)
        th = (np.arange(self.ANG, dtype=np.float32) / self.ANG * 2 * np.pi)[:, None]
        rho = (np.arange(self.RAD, dtype=np.float32) / self.RAD * EXT)[None, :]
        esf = np.zeros((self.ANG, self.RAD), np.float32)
        for _ in range(n_riscos):
            # espiral: o angulo do risco muda com o raio (torce para o centro)
            th0, torcao = rng.uniform(0, 2 * np.pi), rng.uniform(1.8, 3.6)
            larg = rng.uniform(0.010, 0.028)
            a, b = sorted(rng.uniform(0.12, 1.0, 2))
            if b - a < 0.25:
                b = min(1.0, a + 0.25)
            d = np.angle(np.exp(1j * (th - (th0 + torcao * (1 - rho)))))
            janela = np.clip((rho - a) / 0.08, 0, 1) * np.clip((b - rho) / 0.08, 0, 1)
            esf += np.exp(-(d / larg) ** 2) * janela * rng.uniform(0.5, 1.0)
        anel = np.zeros_like(esf)
        for _ in range(26):
            th0, comp = rng.uniform(0, 2 * np.pi), rng.uniform(0.5, 1.8)
            r0, larg = rng.uniform(1.12, 1.45), rng.uniform(0.012, 0.03)
            d_ang = np.angle(np.exp(1j * (th - th0)))
            arco = np.clip(1 - np.abs(d_ang) / (comp / 2), 0, 1) ** 0.7
            anel += np.exp(-((rho - r0) / larg) ** 2) * arco * rng.uniform(0.4, 1.0)
        self.esfera = np.minimum(esf, 1.3).astype(np.float32)
        self.anel = np.minimum(anel, 1.2).astype(np.float32)


_GRADES: dict[int, dict] = {}


def _grade(lado: int) -> dict:
    """Coordenadas de cada pixel do quadro da esfera (raio 1 = borda), com cache."""
    if lado not in _GRADES:
        g = (np.arange(lado, dtype=np.float32) + 0.5) / lado * 2 * EXT - EXT
        u, v = np.meshgrid(g, g)
        r = np.sqrt(u * u + v * v)
        vf = v / ANEL_ACHATADO
        rf = np.sqrt(u * u + vf * vf)
        k_ang = _Vortice.ANG / (2 * np.pi)
        k_rad = _Vortice.RAD / EXT
        dentro = np.clip((1.0 - r) / 0.015, 0, 1)                 # borda nitida
        _GRADES[lado] = {
            "r": r, "dentro": dentro,
            "ang": (np.mod(np.arctan2(v, u), 2 * np.pi) * k_ang).astype(np.float32),
            "ang_tras": (np.mod(-np.arctan2(v, u), 2 * np.pi) * k_ang).astype(np.float32),
            "rad": np.minimum(r * k_rad, _Vortice.RAD - 1).astype(np.float32),
            "ang_anel": (np.mod(np.arctan2(vf, u), 2 * np.pi) * k_ang).astype(np.float32),
            "rad_anel": np.minimum(rf * k_rad, _Vortice.RAD - 1).astype(np.float32),
            # metade de tras do anel (em cima, v<0) fica escondida atras da esfera
            "anel_visivel": np.where((v < 0) & (r < 1.0), 0.0, 1.0).astype(np.float32),
            "janela": np.clip((EXT - r) / (0.25 * EXT), 0, 1) ** 2,
        }
        if len(_GRADES) > 40:
            _GRADES.pop(next(iter(_GRADES)))
    return _GRADES[lado]


def _girar(textura: np.ndarray, ang: np.ndarray, rad: np.ndarray, desloc: float) -> np.ndarray:
    """Amostra a textura polar girada de ``desloc`` linhas (o angulo da a volta)."""
    return cv2.remap(textura, rad, ang + np.float32(desloc), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)


def emissao_rasengan(raio: float, t: float, vortice: _Vortice, densidade: float = 1.0,
                     agitacao: float = 0.0) -> np.ndarray:
    """Imagem de luz (float BGR, ~0..1.5) da esfera, com lado ~``2*EXT*raio``."""
    lado = max(16, int(round(2 * EXT * raio / 8)) * 8)          # multiplo de 8: cache
    g = _grade(lado)
    r, dentro = g["r"], g["dentro"]
    k = _Vortice.ANG / (2 * np.pi)

    frente = _girar(vortice.esfera, g["ang"], g["rad"], -GIRO_FRENTE * t * k)
    tras = _girar(vortice.esfera, g["ang_tras"], g["rad"], -GIRO_TRAS * t * k + 211)
    riscos = (frente * (0.55 + 0.45 * r) + tras * 0.30) * dentro * densidade
    anel = _girar(vortice.anel, g["ang_anel"], g["rad_anel"], -GIRO_ANEL * t * k)
    anel *= g["anel_visivel"] * (0.65 + agitacao) * min(1.0, densidade * 1.3)

    nucleo = np.clip(1 - (r / 0.45) ** 2, 0, 1) ** 1.6 * (1.05 + 0.08 * math.sin(t * 31))
    casca = dentro * (0.16 + 0.55 * np.clip(r, 0, 1) ** 3)          # mais forte na borda
    aro = np.exp(-((r - 1) / 0.03) ** 2) * 0.85
    brilho_fora = np.exp(-((r - 1) / 0.12) ** 2) * (r > 1) * 0.30

    em = (nucleo[..., None] * COR_NUCLEO + casca[..., None] * COR_CASCA
          + (aro + brilho_fora)[..., None] * COR_BORDA
          + np.minimum(riscos + anel, 1.4)[..., None] * COR_RISCO)
    # brilho leve (so um halo curto): os detalhes continuam nitidos por cima
    halo = cv2.GaussianBlur(em, (0, 0), max(1.0, raio * 0.10))
    em = em + halo * 0.45
    return em * g["janela"][..., None]


# ---------------------------------------------------------------- sons
def som_carga() -> np.ndarray:
    """Vento subindo rapido (a esfera juntando energia)."""
    s = ruido_filtrado(1.0, 500, ataque=0.5, queda=0.6, varredura=4.0, semente=11) * 0.7
    return (s + tom(220, 660, 1.0, queda=0.9) * 0.15).astype(np.float32)


def som_giro(duracao: float = 2.0) -> np.ndarray:
    """Zumbido de turbina + vento girando; o fim emenda no comeco (loop)."""
    n = int(duracao * TAXA)
    t = np.arange(n) / TAXA
    vento = ruido_filtrado(duracao, 900, ataque=0.001, queda=1e6, semente=12)
    tremor = 0.65 + 0.35 * np.sin(2 * np.pi * 16 * t)                 # 16 Hz: giro rapido
    zumbido = (np.sin(2 * np.pi * 110 * t) * 0.35 + np.sin(2 * np.pi * 220 * t) * 0.18
               + np.sin(2 * np.pi * 330 * t + np.sin(2 * np.pi * 4 * t)) * 0.10)
    s = vento * tremor * 0.75 + zumbido * 0.45
    cruz = int(0.08 * TAXA)                                            # emenda suave
    s[:cruz] = s[:cruz] * np.linspace(0, 1, cruz) + s[-cruz:] * np.linspace(1, 0, cruz)
    s = s[:-cruz]
    return (s / (np.max(np.abs(s)) + 1e-6) * 0.8).astype(np.float32)


def som_fim() -> np.ndarray:
    """Estouro de ar: baque grave + chiado que some."""
    n = int(0.7 * TAXA)
    baque = tom(160, 45, 0.7, queda=0.18) * 0.9
    chiado = ruido_filtrado(0.7, 2500, ataque=0.002, queda=0.15, semente=13) * 0.7
    return ((baque + chiado) * _env(n, 0.001, 0.5)).astype(np.float32)


# ---------------------------------------------------------------- poder
class Rasengan(Poder):
    id = "rasengan"
    nome = "Rasengan"
    gesto = ("Mostre UMA mão aberta para a câmera, palma de frente e dedos afastados "
             "(como quem diz \"pare\"). Segure quase 1 segundo: a esfera gira na palma e "
             "acompanha a mão. Feche a mão (soco) para desfazer.")
    cor = (255, 190, 90)
    ordem = 3
    duracao = float("inf")    # dura enquanto a mao estiver aberta
    cooldown = 1.0
    prioridade = 4
    grupo = "mao_energia"

    def __init__(self):
        super().__init__()
        self._vortice = None        # textura dos riscos, gerada em preparar() (~0,3 s)
        self._reset()

    def _reset(self):
        self.pos = None             # centro suavizado da esfera (px)
        self.raio = 0.0             # raio alvo suavizado (px)
        self.ultima_mao = -1.0      # instante em que a mao foi vista pela ultima vez
        self.viu_mao = False
        self.fim = None             # instante em que comecou a se desfazer
        self.fechada_desde = None
        self._alvo_ant = None       # ultimo alvo (para estimar a velocidade da mao)
        self._vel = np.zeros(2, np.float32)

    def criar_gatilho(self):
        return Segurar("palma_frente", segundos=0.8)   # gesto comum: segurar mais

    def preparar(self):
        self._vortice = _Vortice()
        emissao_rasengan(80, 0.0, self._vortice)                  # aquece o cache das grades

    # ------------------------------------------------------------ ciclo
    def ao_comecar_gesto(self, ctx):
        ctx.som.tocar("rasengan_carga", som_carga, volume=0.5)

    def ao_ativar(self, ctx):
        self._reset()
        ctx.som.tocar_loop("rasengan", som_giro, volume=0.45)

    def ao_desativar(self, ctx):
        if ctx is not None:
            ctx.som.parar("rasengan", fade=0.15)

    def _comecar_fim(self, ctx):
        if self.fim is None:
            self.fim = ctx.t
            ctx.som.parar("rasengan", fade=0.12)
            ctx.som.tocar("rasengan_fim", som_fim, volume=0.6)

    def atualizar(self, ctx) -> bool:
        if self.fim is not None:
            return ctx.t - self.fim < DESFAZER
        est = ctx.est
        m = None
        if est is not None and est.maos:
            # Depois de formada, a esfera fica presa a MAO, em qualquer posicao: girar,
            # virar a palma ou mexer rapido nao a desfaz. So a mao FECHADA desfaz.
            m = mao_palma_frente(est)
            if m is None:
                m = min(est.maos, key=lambda q: _dist(q.centro_palma, self.pos)
                        if self.pos is not None else 0)
            fechou = dedos_nao_enrolados(m) <= 1           # soco: pontas voltam para a palma
            if fechou:
                self.fechada_desde = self.fechada_desde or ctx.t
                if ctx.t - self.fechada_desde > 0.12:
                    self._comecar_fim(ctx)
                    return True
            else:
                self.fechada_desde = None
        if m is not None:
            self.viu_mao = True
            self.ultima_mao = ctx.t
            alvo_r = TAM * _tamanho_mao(m)
            # gesto "pare" (palma de frente): a esfera fica no meio da palma. Nao usamos
            # a normal da palma para deslocar: na mao real ela inclina com os dedos e
            # empurrava a esfera para o pulso.
            alvo = m.centro_palma.astype(np.float32)
            self._seguir(alvo, alvo_r, ctx.dt)
        elif self.viu_mao:
            if ctx.t - self.ultima_mao > SEM_MAO:
                self._comecar_fim(ctx)
        else:
            # nunca viu a mao (botao Testar / autoteste): esfera parada no meio, 3 s
            if self.pos is None:
                self.pos = np.array([ctx.largura * 0.5, ctx.altura * 0.62], np.float32)
                self.raio = ctx.altura * 0.11
            if self.tempo(ctx) > 3.0:
                self._comecar_fim(ctx)
        return True

    def _seguir(self, alvo: np.ndarray, alvo_r: float, dt: float):
        """Gruda a esfera na mao: preve o movimento e so suaviza o tremor parado.

        A deteccao chega ~1 quadro atrasada; somando a velocidade da mao, a esfera
        nao fica para tras. Mexendo rapido, segue direto (k=1); parada, suaviza
        (k~0,5) para nao tremer.
        """
        dt = max(dt, 1e-3)
        if self.pos is None or self._alvo_ant is None:
            self.pos, self.raio = alvo.astype(np.float32), alvo_r
            self._vel = np.zeros(2, np.float32)
        else:
            vel = (alvo - self._alvo_ant) / dt
            self._vel = self._vel * 0.4 + vel * 0.6
            previsto = alvo + self._vel * PREVISAO
            dist = _dist(previsto, self.pos)
            k = float(np.clip(dist / (0.12 * max(self.raio, 1.0)), 0.5, 1.0))
            self.pos = self.pos + (previsto - self.pos) * k
            self.raio += (alvo_r - self.raio) * (1 - math.exp(-dt * 8))   # tamanho: sem pulos
        self._alvo_ant = np.asarray(alvo, np.float32).copy()

    # ------------------------------------------------------------ desenho
    def desenhar(self, img, ctx):
        if self.pos is None or self.raio <= 1:
            return
        t = self.tempo(ctx)
        cresc = _sair_com_folga(min(1.0, t / FORMAR))
        intens = 1.0
        agit = 0.0
        if self.fim is not None:
            f = min(1.0, (ctx.t - self.fim) / DESFAZER)
            cresc *= 1 + 0.6 * f
            intens = (1 - f) ** 1.5 * (1 + 1.5 * math.exp(-f * 8))      # clarao e some
            agit = 0.8 * f
        raio = max(3.0, self.raio * cresc)
        pulso = 1 + 0.04 * math.sin(t * 23) + 0.02 * math.sin(t * 57)
        raio *= pulso
        cx, cy = float(self.pos[0]), float(self.pos[1])

        distorcer(img, (cx, cy), raio * 0.95, raio * 1.45, t * 9, forca=raio * 0.07 * intens)
        iluminar(img, (cx, cy), raio * 4.5, COR_LUZ,
                 forca=0.55 * intens * min(1.0, t / 0.4) * (0.92 + 0.08 * math.sin(t * 37)))
        if self._vortice is None:
            self._vortice = _Vortice()
        em = emissao_rasengan(raio, t, self._vortice, densidade=min(1.0, 0.35 + t / FORMAR),
                              agitacao=agit)
        lado = em.shape[0]
        x0, y0 = int(cx - lado / 2), int(cy - lado / 2)
        # fundo claro (parede branca) estoura a luz: baixa a emissao ate 35%
        # Fundo claro (parede branca): a luz sozinha lava tudo. Quanto mais claro o
        # fundo, mais solido o corpo da esfera (escurece mais o que esta atras) e
        # menos luz somada; assim os riscos continuam aparecendo.
        claro = float(np.clip((_luminancia(img, x0, y0, lado) - 110) / 110, 0, 1))
        cob = _disco(lado) * (1 + 0.22 * claro)
        compor_luz(img, em, x0, y0, intensidade=intens * (1 - 0.3 * claro), cobertura=cob,
                   absorcao=(0.25 + 0.15 * claro, 0.55 + 0.25 * claro, 0.8 + 0.15 * claro))

    # ------------------------------------------------------------ guia
    def passos(self):
        return [
            Passo("Mostre UMA mão aberta para a câmera: palma de frente, os 4 dedos "
                  "esticados e afastados, como quem diz \"pare\".", _ilustra_palma),
            Passo("Segure meio segundo: a esfera cresce e gira na palma e vai junto se você "
                  "mexer ou girar a mão. Feche a mão (soco) para ela estourar.", _ilustra_esfera),
        ]

    def checklist(self, est):
        a = analise_palma_frente(est)
        return [("Uma mão na câmera", a["mao"]), ("Os 4 dedos esticados", a["aberta"]),
                ("Palma de frente para a câmera", a["palma_frente"]),
                ("Dedos apontando para cima", a["dedos_cima"])]

    def desenhar_icone(self, img, x, y, w, h, t):
        _ilustra_esfera(img, x, y, w, h, t)


_DISCOS: dict[int, np.ndarray] = {}


def _disco(lado: int) -> np.ndarray:
    """Corpo da esfera (0..1) num quadro de ``lado``: cheio dentro, borda suave."""
    if lado not in _DISCOS:
        g = ((np.arange(lado, dtype=np.float32) + 0.5) / lado * 2 - 1) * EXT
        d = np.sqrt(g[None, :] ** 2 + g[:, None] ** 2)
        _DISCOS[lado] = np.clip((1.02 - d) / 0.12, 0, 1) * 0.8
        if len(_DISCOS) > 40:
            _DISCOS.pop(next(iter(_DISCOS)))
    return _DISCOS[lado]


def _luminancia(img, x0: int, y0: int, lado: int) -> float:
    H, W = img.shape[:2]
    a, b = max(0, x0), max(0, y0)
    c, d = min(W, x0 + lado), min(H, y0 + lado)
    if c <= a or d <= b:
        return 0.0
    return float(np.mean(cv2.mean(img[b:d:4, a:c:4])[:3]))


def _tamanho_mao(m) -> float:
    """Tamanho da mao que nao encolhe ao deitar ou girar a mao.

    ``escala`` (pulso -> base do medio) encolhe quando a mao deita na frente da
    camera; a largura da palma (base do indicador -> base do minimo) encolhe quando
    a mao fica de lado. O maior dos dois quase nao muda.
    """
    largura = float(np.linalg.norm(m.pts[5] - m.pts[17]))
    return max(m.escala, largura * 1.35)


def _dist(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def _sair_com_folga(x: float) -> float:
    """Ease-out com um leve passar do ponto (a esfera "incha" e assenta)."""
    c = 1.6
    return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2


# ---------------------------------------------------------------- ilustracoes
_VORT_ICONE: list = []


def _ilustra_palma(img, x, y, w, h, t):
    s = min(w, h)
    m = pose_mao((x + w / 2, y + h * 0.58), s * 0.3, 0, polegar=True)   # mao em pe, palma de frente
    desenhar_mao(img, m)
    anel_progresso(img, (x + w * 0.82, y + h * 0.2), s * 0.1, (t % 1.2) / 1.2)


def _ilustra_esfera(img, x, y, w, h, t):
    s = min(w, h)
    m = pose_mao((x + w / 2, y + h * 0.6), s * 0.3, 0, polegar=True)
    desenhar_mao(img, m)
    r = s * 0.2
    if not _VORT_ICONE:
        _VORT_ICONE.append(_Vortice(semente=3, n_riscos=40))
    em = emissao_rasengan(r, t, _VORT_ICONE[0])
    lado = em.shape[0]
    compor_luz(img, em, int(x + w / 2 - lado / 2), int(y + h * 0.6 - lado / 2))
