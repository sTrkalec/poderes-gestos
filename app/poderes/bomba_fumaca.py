"""Bomba de Fumaca: uma mao com indicador e medio para cima -> PUF, voce some e
um tronco de madeira cai no seu lugar.

Fica sumido o tempo que quiser: so volta quando o gesto e repetido.
Sons: ``bomba_fumaca`` (puf) e ``tronco`` (madeira batendo). Ambos sao gerados
por codigo; um ``assets/sounds/<nome>.wav`` substitui o som sintetizado.
"""
from __future__ import annotations

import math
import threading

import cv2
import numpy as np

from ..gestos import Segurar
from ..gestos.poses import analise_dois_dedos_cima
from ..som import madeira, puf_ninja, tom
from ..tronco import Tronco, sprite_tronco
from ..ui.desenho_mao import PELE, anel_progresso, desenhar_mao, pose_mao, seta
from .base import Passo, Poder

ESPERA = 0.15     # a fumaca cobre o centro antes de voce comecar a sumir
SUMIR = 0.40      # duracao da transicao para a foto do fundo
VOLTAR = 0.45
APARECE_TRONCO = 0.12   # o tronco surge dentro da fumaca, nao antes dela
ATRASO_TOC = 0.18       # depois de sair da tela, quanto demora o "toc" no chao


def _som_puf():
    return puf_ninja()


class BombaFumaca(Poder):
    id = "bomba_fumaca"
    nome = "Bomba de Fumaça"
    gesto = ("Levante UMA mão com só o indicador e o médio esticados para cima (os outros "
             "dedos dobrados). Segure meio segundo: PUF, você some e cai um tronco no seu "
             "lugar. Você fica sumido até repetir o gesto.")
    cor = (190, 190, 200)
    ordem = 1
    duracao = float("inf")   # sem volta automatica
    cooldown = 1.2
    prioridade = 5
    grupo = "sumir"
    usa_mascara = False    # some trocando pela foto do fundo inteira (sem recorte)
    repetivel = True

    def criar_gatilho(self):
        return Segurar("dois_dedos_cima", segundos=0.5)

    # ------------------------------------------------------------ efeito
    def ao_comecar_gesto(self, ctx):
        # som do selo de mao (assets/sounds/selo.wav; sem o arquivo, um "tlin" curto)
        ctx.som.tocar("selo", lambda: tom(1800, 1500, 0.25, queda=0.08), volume=0.8)
        # prepara o desenho do tronco em segundo plano (~80 ms) para nao travar o PUF
        comp = self._tamanho_tronco(ctx, self._centro(ctx)[1])
        threading.Thread(target=sprite_tronco, args=(comp, int(comp * 0.5)), daemon=True).start()

    @staticmethod
    def _tamanho_tronco(ctx, tam) -> int:
        """Comprimento do tronco: ~1/3 da altura da tela, arredondado para reaproveitar o desenho."""
        comp = float(np.clip(tam * 0.45, ctx.altura * 0.26, ctx.altura * 0.34))
        return int(round(comp / 24) * 24)

    def ao_ativar(self, ctx):
        self.t_volta = None            # instante em que comecou a reaparecer
        ctx.fumaca.tingir()            # fumaca branca (outro poder pode ter escurecido)
        self._centro_fixo = self._centro(ctx)
        (cx, cy), tam = self._centro_fixo
        comp = self._tamanho_tronco(ctx, tam)
        # surge no alto da nuvem e cai direto, saindo por baixo da tela (o chao nao aparece)
        self.tronco = Tronco(cx, cy - tam * 0.2, comp, chao=None,
                             lado=1 if ctx.fumaca.rng.random() < 0.5 else -1)
        self._t_saiu = None
        self.tronco.alfa = 0.0
        self._explosao(ctx, forte=True)

    def ao_repetir(self, ctx):
        if self.t_volta is None:
            self._voltar(ctx)
        else:                          # ja estava voltando: some de novo
            self.ativar(ctx)

    def _centro(self, ctx):
        caixa = ctx.caixa_pessoa()
        if caixa:
            x, y, w, h = caixa
            return (x + w / 2, y + h * 0.45), max(w, h)
        est = ctx.est
        if est and est.maos:
            c = np.mean([m.centro for m in est.maos], axis=0)
            return (float(c[0]), float(c[1])), ctx.altura * 0.6
        return (ctx.largura / 2, ctx.altura / 2), ctx.altura * 0.6

    def _explosao(self, ctx, forte: bool):
        (cx, cy), tam = self._centro(ctx) if not forte else self._centro_fixo
        # nuvem de fluido: varios puffs irregulares a partir do peito
        ctx.fumaca.explosao(cx, cy, tam * (0.55 if forte else 0.45), forca=1.0 if forte else 0.75)
        if forte:
            ctx.fumaca.explosao(cx, cy + tam * 0.15, tam * 0.4, forca=0.8)
        # clarao rapido no centro (vende o "estouro")
        ctx.particulas.emitir("aditivo", 30, (cx, cy), espalhar_pos=tam * 0.12,
                              espalhar_vel=tam * 1.0, angulo_aleatorio=True, vida=(0.08, 0.25),
                              tam=(3, 7), cor=(190, 225, 255), atrito=0.85, brilho=0.8)
        ctx.som.tocar("bomba_fumaca", _som_puf, volume=0.9)

    def _voltar(self, ctx):
        self.t_volta = ctx.t
        if self.tronco is not None:
            # o tronco some na mesma fumaca em que voce volta
            ctx.fumaca.explosao(self.tronco.x, self.tronco.y, self.tronco.L * 0.6, forca=0.6)
        self._explosao(ctx, forte=False)

    def atualizar(self, ctx):
        t = self.tempo(ctx)
        if self.t_volta is not None and ctx.t - self.t_volta > VOLTAR + 0.1:
            self.tronco = None
            return False
        if self.tronco is not None:
            if t >= APARECE_TRONCO:
                self.tronco.passo(ctx.dt)
            if self.t_volta is None:
                self.tronco.alfa = float(np.clip((t - APARECE_TRONCO) / 0.1, 0, 1))
            else:
                self.tronco.alfa = min(self.tronco.alfa,
                                       float(np.clip(1 - (ctx.t - self.t_volta) / 0.25, 0, 1)))
            # saiu por baixo da tela: um instante depois, o "toc" no chao (fora da imagem)
            if self._t_saiu is None and self.tronco.saiu(ctx.altura):
                self._t_saiu = ctx.t
        if self._t_saiu is not None and ctx.t - self._t_saiu >= ATRASO_TOC:
            ctx.som.tocar("tronco", lambda: madeira(1.0), volume=0.9)
            self._t_saiu = None
            self.tronco = None
        # a nuvem continua soltando fumaca por um instante (fica densa enquanto voce some)
        if self.t_volta is None and t < 0.9:
            (cx, cy), tam = self._centro_fixo
            r = ctx.fumaca.rng
            ctx.fumaca.injetar(cx + r.uniform(-0.25, 0.25) * tam, cy + r.uniform(-0.2, 0.35) * tam,
                               tam * 0.18, densidade=0.25, vel=(0, -40), radial=60,
                               calor=0.4, turbulencia=500)
        return True

    def ao_desativar(self, ctx):
        self.tronco = None

    def quantidade(self, ctx) -> float:
        if self.t_volta is not None:
            x = (ctx.t - self.t_volta) / VOLTAR
            return float(np.clip(1 - x, 0, 1))
        x = (self.tempo(ctx) - ESPERA) / SUMIR
        x = float(np.clip(x, 0, 1))
        return x * x * (3 - 2 * x)

    def desenhar_corpo(self, img, ctx):
        q = self.quantidade(ctx)
        if q > 0:
            ctx.sumir(img, q, usar_foto=True)

    def desenhar(self, img, ctx):
        # o tronco fica NA FRENTE da fumaca, como na cena do anime: da para ver ele caindo
        if getattr(self, "tronco", None) is not None:
            self.tronco.desenhar(img)

    # ------------------------------------------------------------ guia do gesto
    def passos(self):
        return [
            Passo("Levante UMA mão. Estique só o INDICADOR e o MÉDIO, juntinhos, "
                  "apontando para CIMA.", _ilustra_levantar),
            Passo("Anelar e mínimo ficam dobrados (o polegar pode segurar eles).",
                  _ilustra_dedos),
            Passo("Segure parado meio segundo... PUF! Você some e cai um tronco. "
                  "Fica sumido até você fazer o gesto de novo.", _ilustra_segurar),
        ]

    def checklist(self, est):
        r = analise_dois_dedos_cima(est)
        return [
            ("Uma mão na câmera", r["mao"]),
            ("Indicador e médio esticados", r["esticados"]),
            ("Anelar e mínimo dobrados", r["dobrados"]),
            ("Dedos apontando para cima", r["para_cima"]),
        ]

    def desenhar_icone(self, img, x, y, w, h, t):
        _desenhar_mao_sinal(img, x, y, w, h)


# ---------------------------------------------------------------- ilustracoes
DOIS = ("indicador", "medio")


def _desenhar_mao_sinal(img, x, y, w, h, escala=0.36, dy=0.1):
    s = min(w, h)
    m = pose_mao((x + w / 2, y + h / 2 + s * dy), s * escala, 0, DOIS, polegar=False)
    desenhar_mao(img, m, PELE)


def _ilustra_levantar(img, x, y, w, h, t):
    ciclo = (t % 2.0) / 2.0
    sobe = min(1.0, ciclo / 0.5)
    _desenhar_mao_sinal(img, x, y, w, h, dy=0.1 + (1 - sobe) * 0.35)
    if sobe < 1:
        seta(img, (x + w * 0.85, y + h * 0.8), (x + w * 0.85, y + h * 0.3))


def _ilustra_dedos(img, x, y, w, h, t):
    _desenhar_mao_sinal(img, x, y, w, h)
    s = min(w, h)
    # destaca os dois dedos esticados
    cx = x + w / 2
    pulso = 0.5 + 0.5 * math.sin(t * 5)
    cv2.ellipse(img, (int(cx - s * 0.03), int(y + h * 0.26)), (int(s * 0.16), int(s * 0.24)), 0, 0,
                360, (80, int(180 + 60 * pulso), 255), 3, cv2.LINE_AA)


def _ilustra_segurar(img, x, y, w, h, t):
    ciclo = t % 2.6
    s = min(w, h)
    if ciclo < 1.2:
        _desenhar_mao_sinal(img, x, y, w, h)
        anel_progresso(img, (x + w * 0.84, y + h * 0.18), s * 0.11, ciclo / 0.8)
        return
    k = min(1.0, (ciclo - 1.2) / 0.5)
    # tronco caindo dentro da fumaca
    spr = sprite_tronco(int(s * 0.5), int(s * 0.25))
    ang = -30 + 60 * k
    hh, ww = spr.shape[:2]
    M = cv2.getRotationMatrix2D((ww / 2, hh / 2), -ang, 1.0)
    dst = cv2.warpAffine(spr, M, (ww, hh), borderValue=(0, 0, 0, 0))
    ox, oy = int(x + w / 2 - ww / 2), int(y + h * (0.2 + 0.3 * k))
    oy = min(oy, y + h - hh)
    sub = img[oy:oy + hh, ox:ox + ww]
    a = dst[:sub.shape[0], :sub.shape[1], 3:4] / 255.0
    sub[:] = (sub * (1 - a) + dst[:sub.shape[0], :sub.shape[1], :3] * a).astype(np.uint8)
    for i in range(9):
        ang_n = i * 0.7 + 0.3
        r = s * (0.15 + 0.25 * k)
        c = (int(x + w / 2 + math.cos(ang_n) * r), int(y + h / 2 + math.sin(ang_n) * r * 0.8))
        cor = int(185 + 40 * math.sin(i))
        cv2.circle(img, c, int(s * (0.08 + 0.05 * k)), (cor, cor, cor + 5), -1, cv2.LINE_AA)
