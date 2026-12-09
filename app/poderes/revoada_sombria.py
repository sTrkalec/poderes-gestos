"""Revoada Sombria (inspirado no Itachi): abra bem a boca -> um corvo de olho Sharingan
forca a saida de cabeca, de DENTRO da sua boca (pelo contorno real dos labios), pula
para o seu ombro e explode; ai o seu corpo se desfaz aos pedacos em corvos, que
voam para fora da tela soltando penas. Voce fica sumido ate abrir a boca de novo; ai o
corpo se refaz com outra revoada.

Sons: ``corvo`` (grasnado) e ``revoada`` (asas batendo), gerados por codigo; um
``assets/sounds/<nome>.wav`` substitui o sintetizado.
"""
from __future__ import annotations

import math
from functools import lru_cache
import threading

import cv2
import numpy as np

from ..corvo import (Corvo, _canais, colar, desenhar_pena, quadros_corvo, sprite_pousado,
                     sprites_pena)
from ..gestos import Segurar
from ..gestos.poses import BOCA_ABERTA
from ..som import bater_asas, grasnar
from ..ui.desenho_mao import anel_progresso
from .base import Passo, Poder

N_CORPO = {"alta": 22, "baixa": 12}    # corvos que saem do corpo
N_BOCA = 2                              # corvos menores que saem da boca junto da revoada
ENGASGO = 0.12      # s de engasgo: o rosto treme e a boca comeca a esticar
EMPURRA = 0.45      # s do corvo forcando a saida de cabeca, aos trancos
PULO = 0.2          # s do pulo da boca para o ombro
POUSO = 0.05        # s parado no ombro antes de explodir
SAIR = ENGASGO + EMPURRA                     # ate aqui o corvo esta (parte) dentro da boca
SUMIR = ENGASGO + EMPURRA * 0.35             # o corpo ja comeca a se desfazer com ele saindo
INICIO = SAIR + PULO + POUSO                 # ai ele explode em revoada
TRANCOS = 2         # empurroes ate sair
VERMELHO_ENTRA = 0.25   # s para o fundo ficar vermelho quando voce comeca a sumir
VERMELHO_SAI = 0.6      # s para voltar ao normal depois que o ultimo corvo sai
# fundo vermelho do Sharingan: sombras quase pretas, luzes vermelho-sangue (curva em S)
_g = np.arange(256, dtype=np.float32) / 255
_s = np.clip(_g * _g * (3 - 2 * _g) * 1.15, 0, 1)
LUT_R = np.clip(18 + 235 * _s, 0, 255).astype(np.uint8)
LUT_G = np.clip(4 + 28 * _s ** 2, 0, 255).astype(np.uint8)
LUT_B = np.clip(6 + 30 * _s ** 2, 0, 255).astype(np.uint8)
ESTICA_RAIO = 2.6   # raio da deformacao da boca, em meias-larguras da boca
SAINDO = 0.3        # s em que os corvos menores ainda estao "dentro" da boca
DISSOLVE = 0.4      # s para o corpo inteiro virar corvos
FOTO = 0.2          # no fim, troca suave pela foto do fundo (some sem sobrar contorno)
VOLTA = 0.9         # s para o corpo se refazer ao repetir o gesto
ESCURO = np.array([20, 16, 20], np.float32)      # o corpo escurece como pena antes de sumir
FUMACA_COR = ((74, 64, 70), (12, 10, 12))         # fumaca escura (parte clara, sombra)


class RevoadaSombria(Poder):
    id = "revoada_sombria"
    nome = "Revoada Sombria"
    gesto = ("Abra BEM a boca e segure um instante: um corvo força a saída de dentro dela, "
             "pula para o seu ombro e explode, e o seu corpo se desfaz em corvos. Você fica "
             "sumido até abrir a boca de novo.")
    cor = (200, 150, 185)
    ordem = 2
    duracao = float("inf")      # fica sumido ate repetir o gesto
    cooldown = 1.5
    prioridade = 4
    grupo = "sumir"             # nao roda junto com a Bomba de Fumaca
    usa_rosto = True
    usa_malha = True            # o gatilho e a boca aberta (malha do rosto)
    usa_mascara = True
    repetivel = True

    def criar_gatilho(self):
        return Segurar("boca_aberta", segundos=0.35)

    # ------------------------------------------------------------ efeito
    def preparar(self):
        _canais()
        sprites_pena()
        sprite_pousado()

    def ao_comecar_gesto(self, ctx):
        # desenha o ciclo de asas em segundo plano (~100 ms) para nao travar o disparo
        threading.Thread(target=_canais, daemon=True).start()

    def _boca(self, ctx):
        """(x, y) da boca e tamanho do rosto; sem rosto, estima pelo corpo/maos."""
        r = ctx.rosto()
        if r is not None:
            return (float(r.boca[0]), float(r.boca[1])), float(r.caixa[2])
        caixa = ctx.caixa_pessoa()
        if caixa:
            x, y, w, h = caixa
            return (x + w / 2, y + h * 0.2), w * 0.35
        est = ctx.est
        if est and est.maos:
            c = np.mean([m.centro for m in est.maos], axis=0)
            return (float(c[0]), float(c[1]) - ctx.altura * 0.25), ctx.altura * 0.25
        return (ctx.largura / 2, ctx.altura * 0.35), ctx.altura * 0.25

    def _novo_ruido(self, ctx):
        """Ordem em que cada pedaco do corpo vira corvo: manchas irregulares, 0..1 uniforme."""
        r = self._rng
        h, w = ctx.altura // 8, ctx.largura // 8
        g = cv2.resize(r.normal(0, 1, (max(2, h // 5), max(2, w // 5))).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC)
        g += 0.45 * cv2.resize(r.normal(0, 1, (max(2, h // 2), max(2, w // 2))).astype(np.float32),
                               (w, h), interpolation=cv2.INTER_CUBIC)
        ordem = np.empty(g.size, np.float32)
        ordem[np.argsort(g.ravel())] = np.linspace(0, 1, g.size, dtype=np.float32)
        self._ruido = ordem.reshape(h, w)
        self._ruido_full = cv2.resize(self._ruido, (ctx.largura, ctx.altura),
                                      interpolation=cv2.INTER_LINEAR)
        # fios finos e compridos (textura de pena) para o escurecimento do corpo
        f = r.normal(0, 1, (ctx.altura // 10, ctx.largura // 3)).astype(np.float32)
        f = cv2.resize(f, (ctx.largura, ctx.altura), interpolation=cv2.INTER_CUBIC)
        self._fios = np.clip(0.75 + 0.25 * f, 0.3, 1.0)

    def _revoada_do_corpo(self, ctx, inicio: float, janela: float):
        """Corvos nascendo de pontos do corpo, cada um quando o seu pedaco se desfaz."""
        r = self._rng
        m = ctx.mascara_pequena()
        ys, xs = np.nonzero(m > 0.5)
        (_, _), rosto = self._boca(ctx)
        n = N_CORPO.get(ctx.qualidade, 22)
        if len(xs) < 20:
            return
        sx, sy = ctx.largura / m.shape[1], ctx.altura / m.shape[0]
        cx, cy = xs.mean() * sx, ys.mean() * sy
        amostra = r.choice(len(xs), size=min(500, len(xs)), replace=False)
        px_, py_ = xs[amostra] * sx, ys[amostra] * sy
        nz_ = self._ruido[np.minimum((py_ / 8).astype(int), self._ruido.shape[0] - 1),
                          np.minimum((px_ / 8).astype(int), self._ruido.shape[1] - 1)]
        self._pts = np.stack([px_, py_, nz_], 1)
        idx = r.choice(len(xs), size=min(n, len(xs)), replace=False)
        for k in idx:
            px, py = xs[k] * sx, ys[k] * sy
            nz = self._ruido[min(int(py / 8), self._ruido.shape[0] - 1),
                             min(int(px / 8), self._ruido.shape[1] - 1)]
            ang_saida = math.degrees(math.atan2(py - cy, px - cx))
            lado = 1 if px >= cx else -1
            ang = 0.45 * ang_saida + 0.55 * (-90 + lado * r.uniform(20, 75))
            tam = rosto * r.uniform(0.5, 0.85)
            atraso = inicio + float(nz) * janela * 0.9
            c = Corvo((px, py), tam, ang, r.uniform(480, 780), atraso, r)
            self.corvos.append((c, False))

    def ao_ativar(self, ctx):
        _canais()                                   # garante os sprites prontos
        self._rng = np.random.default_rng()
        self.t_volta = None
        self.corvos: list[tuple[Corvo, bool]] = []  # (corvo, segue a boca?)
        self.penas: list[dict] = []
        (bx, by), rosto = self._boca(ctx)
        self._boca_atual = (bx, by)
        self._rosto_w = rosto
        r = ctx.rosto()
        self._labios = None if r is None or r.labios is None else r.labios.copy()
        # o corvo principal: sai de cabeca pela boca, pula para o ombro e explode
        lado = 1 if bx < ctx.largura / 2 else -1        # vai para o lado com mais espaco
        self._lado0 = lado
        cor, alfa, info = sprite_pousado()
        ys, xs = np.nonzero(alfa > 0.5)
        maior = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
        self._esc = rosto * 1.2 / maior                 # corvo do tamanho do rosto
        d = np.array([lado * 0.35, 1.0])
        self._d = d / np.linalg.norm(d)                 # sai para baixo, puxando para o lado
        c, p = np.array(info["centro"]), np.array(info["ponta"])
        v = p - c
        self._L = float(np.linalg.norm(v))              # centro -> ponta do bico (px sprite)
        ys, xs = np.nonzero(alfa > 0.5)
        proj = (np.stack([xs, ys], 1) - c) @ (-v / self._L)
        self._cauda = float(proj.max())                 # centro -> fim da cauda
        esp = lado < 0
        phi = math.degrees(math.atan2(v[1], -v[0] if esp else v[0]))
        self._ang_saida = math.degrees(math.atan2(self._d[1], self._d[0])) - phi
        self._lp = {"pos": (bx, by), "ang": self._ang_saida, "esp": esp, "vis": False}
        self._estica = 0.0
        self._tremor = 0.0
        self._ombro = None
        self._decolou = False
        self._sumindo = False
        self._vermelho = 0.0
        self._grasnou = False
        self._novo_ruido(ctx)
        self._pts_mao = None
        ctx.fumaca.tingir(*FUMACA_COR)
        ctx.som.tocar("bater_asas_leve", lambda: bater_asas(0.9, batidas_por_s=3.5, semente=4),
                      volume=0.35)

    def _comecar_revoada(self, ctx):
        """O corvo do ombro explode: vira um corvo voando, saem outros da boca e o corpo
        se desfaz em revoada."""
        self._decolou = True
        x, y = self._lp["pos"]
        ctx.fumaca.injetar(x, y, self._rosto_w * 0.5, densidade=0.8, vel=(0, -80), radial=160,
                           calor=0.4, turbulencia=500)
        c = Corvo((x, y), self._rosto_w * 1.15, -90 + self._lado0 * 50, 560, 0.0, self._rng)
        c.t = 0.2
        self.corvos.append((c, False))
        bx, by = self._boca_atual
        for i in range(N_BOCA):
            lado = 1 if i % 2 == 0 else -1
            self.corvos.append((Corvo((bx, by), self._rosto_w * 0.8,
                                      -90 + lado * self._rng.uniform(30, 70),
                                      self._rng.uniform(420, 600), 0.05 + 0.18 * i, self._rng),
                                True))

    def _comecar_a_sumir(self, ctx):
        self._sumindo = True
        self._revoada_do_corpo(ctx, inicio=0.0, janela=DISSOLVE)
        self._sons(ctx)

    def _achar_ombro(self, ctx):
        """Ponto de cima do ombro (pela mascara da pessoa), do lado para onde o corvo foi."""
        bx, by = self._boca_atual
        x = int(np.clip(bx + self._lado0 * self._rosto_w * 0.95, 0, ctx.largura - 1))
        y_ini = int(min(ctx.altura - 1, by + self._rosto_w * 0.3))
        ys = np.nonzero(ctx.mascara()[y_ini:, x] > 0.5)[0]
        y = y_ini + ys[0] if len(ys) else by + self._rosto_w
        return float(x), float(min(y, ctx.altura - 5))

    def _sons(self, ctx):
        # revoada.wav trazido pelo usuario ja tem asas + grasnados: toca so ele
        so_arquivo = ctx.som.tem_arquivo("revoada")
        ctx.som.tocar("revoada", lambda: bater_asas(2.2, semente=2),
                      volume=0.95 if so_arquivo else 0.55)
        if not so_arquivo:
            ctx.som.tocar("corvo", lambda: grasnar(semente=1), volume=0.75)

    def ao_repetir(self, ctx):
        if self.t_volta is None and not self._decolou:
            return                                  # ainda na abertura: ignora
        if self.t_volta is None:
            self.t_volta = ctx.t
            self._novo_ruido(ctx)
            self._revoada_do_corpo(ctx, inicio=0.0, janela=VOLTA)
            self._sons(ctx)
        else:                                       # ja estava voltando: some de novo
            self.ativar(ctx)

    def dissolvido(self, ctx) -> float:
        """0 = corpo inteiro, 1 = todo virou corvo."""
        if self.t_volta is not None:
            return float(np.clip(1 - (ctx.t - self.t_volta) / VOLTA, 0, 1))
        return float(np.clip((self.tempo(ctx) - SUMIR) / DISSOLVE, 0, 1))

    def _foto(self, ctx) -> float:
        if self.t_volta is not None:
            return float(np.clip(1 - (ctx.t - self.t_volta) / 0.2, 0, 1))
        return float(np.clip((self.tempo(ctx) - SUMIR - DISSOLVE * 0.9) / FOTO, 0, 1))

    def atualizar(self, ctx):
        r = ctx.rosto()
        if r is not None:
            self._boca_atual = (float(r.boca[0]), float(r.boca[1]))
            if r.labios is not None:
                self._labios = r.labios.copy()
        if self.t_volta is None and not self._decolou:
            self._atualizar_lider(ctx)
        for c, boca in self.corvos:
            antes = c.saiu
            c.passo(ctx.dt, self._boca_atual if boca else None, ctx.largura, ctx.altura)
            if c.saiu and not antes:
                for _ in range(int(self._rng.integers(1, 3))):
                    self._soltar_pena(c)
        self.corvos = [(c, b) for c, b in self.corvos if not c.fora]
        # na frente do desmanche: fumaca escura subindo e penas se soltando
        q = self.dissolvido(ctx)
        if 0 < q < 1 and getattr(self, "_pts", None) is not None:
            lim = q * 1.12
            perto = self._pts[np.abs(self._pts[:, 2] - lim) < 0.06]
            if len(perto):
                for k in self._rng.choice(len(perto), size=min(3, len(perto)), replace=False):
                    x, y, _ = perto[k]
                    ctx.fumaca.injetar(x, y, self._rosto_w * 0.22, densidade=0.2, vel=(0, -50),
                                       radial=40, calor=0.35, turbulencia=350)
                if self._rng.random() < 0.5:
                    x, y, _ = perto[self._rng.integers(len(perto))]
                    self._soltar_pena_em(x, y, self._rosto_w * self._rng.uniform(0.25, 0.4))
        for p in self.penas:
            p["t"] += ctx.dt
            p["vy"] = min(p["vy"] + 160 * ctx.dt, 70)
            p["x"] += (p["vx"] + 60 * math.sin(p["t"] * 3 + p["fase"])) * ctx.dt
            p["y"] += p["vy"] * ctx.dt
            p["ang"] += 70 * math.sin(p["t"] * 2.2 + p["fase"]) * ctx.dt
            p["giro"] += p["vgiro"] * ctx.dt
        self.penas = [p for p in self.penas if p["t"] < 3.5 and p["y"] < ctx.altura + 40]
        em_revoada = (self._sumindo or self.t_volta is not None) and bool(self.corvos) or (
            self._sumindo and not self._decolou)
        alvo = 1.0 if em_revoada else 0.0
        vel = 1 / VERMELHO_ENTRA if alvo > getattr(self, "_vermelho", 0.0) else 1 / VERMELHO_SAI
        self._vermelho = float(np.clip(getattr(self, "_vermelho", 0.0)
                                       + np.sign(alvo - getattr(self, "_vermelho", 0.0))
                                       * vel * ctx.dt, 0, 1))
        if self.t_volta is not None and ctx.t - self.t_volta > VOLTA:
            return bool(self.corvos or self.penas)        # acaba quando o ultimo sai
        return True

    def _atualizar_lider(self, ctx):
        t = self.tempo(ctx)
        if not self._sumindo and t >= SUMIR:
            self._comecar_a_sumir(ctx)
        lp = self._lp
        bx, by = self._boca_atual
        _, _, info = sprite_pousado()
        L, T = self._L * self._esc, self._cauda * self._esc
        if t < ENGASGO:                                   # engasgo: so treme e estica
            k = t / ENGASGO
            self._tremor = 2 + 4 * k
            self._estica = 0.3 * k
            lp["vis"] = False
        elif t < SAIR:                                    # forca a saida, de cabeca
            u = (t - ENGASGO) / EMPURRA
            p, empurrao = _trancos(u, TRANCOS)
            ponta = np.array([bx, by]) + self._d * (p * (L + T) * 1.08)
            lp["pos"] = tuple(ponta - self._d * L)
            lp["ang"] = self._ang_saida + 9 * math.sin(t * 11) * (1 - p)   # se debatendo
            lp["vis"] = True
            self._estica = 0.3 + 0.35 * math.sin(math.pi * min(1.0, p * 1.15))
            self._tremor = 3 + 6 * math.sin(math.pi * p) + 8 * empurrao
            if not self._grasnou and p > 0.3:             # grasnado abafado ao por a cabeca
                self._grasnou = True
                if not ctx.som.tem_arquivo("revoada"):
                    ctx.som.tocar("corvo", lambda: grasnar(semente=3), volume=0.5)
        elif t < SAIR + PULO:                             # pula para o ombro
            if self._ombro is None:
                self._ombro = self._achar_ombro(ctx)
                self._p0 = lp["pos"]
                ctx.som.tocar("bater_asas_leve",
                              lambda: bater_asas(0.5, batidas_por_s=7, semente=4), volume=0.4)
            k = (t - SAIR) / PULO
            e = k * k * (3 - 2 * k)
            ox, oy = self._ombro
            alvo = (ox, oy - (info["pes"][1] - info["centro"][1]) * self._esc)
            x = self._p0[0] + (alvo[0] - self._p0[0]) * e
            y = (self._p0[1] + (alvo[1] - self._p0[1]) * e
                 - self._rosto_w * 0.5 * math.sin(math.pi * k))
            lp["pos"] = (x, y)
            lp["ang"] = self._ang_saida * (1 - e)
            lp["esp"] = self._lado0 < 0                   # olha para fora
            self._estica = max(0.0, self._estica - ctx.dt * 3)
            self._tremor = 0.0
        else:                                             # pousa no ombro e explode
            tt = t - SAIR - PULO
            if self._ombro is None:
                self._ombro = self._achar_ombro(ctx)
            ox, oy = self._ombro
            lp["pos"] = (ox, oy - (info["pes"][1] - info["centro"][1]) * self._esc
                         + 2 * math.sin(tt * 7))
            lp["ang"] = 0.0
            lp["esp"] = self._lado0 < 0
            self._estica = 0.0
            if t >= INICIO:
                self._comecar_revoada(ctx)

    def _soltar_pena(self, c: Corvo):
        r = self._rng
        self._soltar_pena_em(c.x + r.uniform(-25, 25), c.y + r.uniform(-15, 15),
                             c.tam * r.uniform(0.3, 0.45))

    def _soltar_pena_em(self, x, y, tam):
        r = self._rng
        self.penas.append({"x": x, "y": y, "vx": r.uniform(-50, 50), "vy": r.uniform(-80, 0),
                           "ang": r.uniform(0, 360), "t": 0.0, "fase": r.uniform(0, 6),
                           "tam": tam, "giro": r.uniform(0, 3), "vgiro": r.uniform(2, 5),
                           "tipo": int(r.integers(3))})

    def desenhar_corpo(self, img, ctx):
        if self.t_volta is None and not self._decolou and self._estica > 0.01:
            if self._labios is None:              # sem malha: desenha uma boca aberta
                _desenhar_boca_aberta(img, self._boca_atual, self._rosto_w, 1.0 + self._estica)
            else:                                 # boca real esticada + garganta escura
                c, hw = self._centro_boca()
                _esticar(img, c, hw, self._estica)
                _escurecer_boca(img, self._labios_esticados())
        q = self.dissolvido(ctx)
        foto = self._foto(ctx)
        if foto >= 1:
            ctx.sumir(img, 1.0)
            self._tingir_vermelho(img)
            return
        if q > 0:
            m = ctx.mascara_apagar()
            from ..contexto import _caixa_da_mascara
            caixa = _caixa_da_mascara(m, margem=8)
            if caixa is not None:
                H, W = img.shape[:2]
                x, y, w, h = caixa
                x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
                mm = m[y0:y1, x0:x1]
                nz = self._ruido_full[y0:y1, x0:x1]
                lim = q * 1.12
                tirar = np.clip((lim - nz) / 0.04, 0, 1) * mm
                # antes de sumir, o pedaco escurece como pena (textura de fios), do claro ao preto
                perto = np.clip(1 - (nz - lim) / 0.2, 0, 1) * (nz >= lim - 0.04)
                esc = (perto ** 1.6) * mm * self._fios[y0:y1, x0:x1] * 0.95
                sub = img[y0:y1, x0:x1]
                a = esc[..., None]
                sub[:] = (sub * (1 - a) + ESCURO * a).astype(np.uint8)
                cheio = np.zeros(m.shape, np.float32)
                cheio[y0:y1, x0:x1] = tirar
                ctx.apagar_com_mascara(img, cheio, caixa=(x0, y0, x1 - x0, y1 - y0))
        if foto > 0:
            ctx.sumir(img, foto)
        self._tingir_vermelho(img)

    def _tingir_vermelho(self, img):
        """Fundo vermelho e preto do Sharingan (como o mundo do Tsukuyomi) enquanto os corvos
        voam. Vem antes dos corvos e das penas, entao so o fundo fica vermelho."""
        v = getattr(self, "_vermelho", 0.0)
        if v <= 0.01:
            return
        cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        tinto = cv2.merge([cv2.LUT(cinza, LUT_B), cv2.LUT(cinza, LUT_G), cv2.LUT(cinza, LUT_R)])
        H, W = cinza.shape
        vin = _vinheta(W, H)
        tinto = cv2.multiply(tinto, vin, dtype=cv2.CV_8U)
        cv2.addWeighted(tinto, v, img, 1 - v, 0, dst=img)

    def _centro_boca(self):
        lb = self._labios
        return lb.mean(0), float(lb[:, 0].max() - lb[:, 0].min()) / 2 + 1

    def _labios_esticados(self):
        """Contorno dos labios depois de esticar (onde a deformacao jogou cada ponto)."""
        c, hw = self._centro_boca()
        R = hw * ESTICA_RAIO
        off = self._labios - c
        r = np.linalg.norm(off, axis=1, keepdims=True) / R
        f = 1 - self._estica * np.clip(1 - r, 0, 1) ** 2
        return (c + off / np.maximum(f, 0.3)).astype(np.float32)

    def _janela_boca(self, ctx, saida: float, tam: float):
        """Por onde o corvo aparece ao sair: o contorno REAL dos labios, crescendo conforme
        ele sai (``saida`` 0..1). Assim ele surge de dentro da boca, sem fantasma."""
        m = np.zeros((ctx.altura, ctx.largura), np.uint8)
        extra = int((saida ** 2) * tam * 1.8)
        if self._labios is not None:
            cv2.fillPoly(m, [self._labios.astype(np.int32)], 255, cv2.LINE_AA)
        else:
            bx, by = self._boca_atual
            cv2.ellipse(m, (int(bx), int(by)), (int(self._rosto_w * 0.17) + 1,
                        int(self._rosto_w * 0.13) + 1), 0, 0, 360, 255, -1, cv2.LINE_AA)
        if extra > 1:                            # a janela abre em volta da boca
            bx, by = self._boca_atual
            cv2.ellipse(m, (int(bx), int(by)), (extra, int(extra * 0.8)), 0, 0, 360, 255, -1,
                        cv2.LINE_AA)
        return cv2.GaussianBlur(m, (0, 0), 1.5).astype(np.float32) * (1 / 255)

    def desenhar(self, img, ctx):
        for p in self.penas:
            desenhar_pena(img, p["x"], p["y"], p["ang"], p["tam"], p["giro"], p["tipo"])
        # os que estao nascendo (pequenos) por cima dos que ja estao longe
        for c, boca in sorted(self.corvos, key=lambda cb: -cb[0].t):
            if boca and 0 <= c.t < SAINDO and self.t_volta is None:
                self._desenhar_pela_boca(img, ctx, c, c.t / SAINDO)
            else:
                c.desenhar(img)
        if self.t_volta is None and not self._decolou:
            lp = self._lp
            if lp["vis"] and self.tempo(ctx) < SAIR:
                self._desenhar_saindo(img)
            elif self.tempo(ctx) >= SAIR:
                cor, alfa, info = sprite_pousado()
                colar(img, cor, alfa, info["centro"], lp["pos"], lp["ang"], self._esc, lp["esp"])
            if self._tremor > 0.5:                # engasgo: a imagem toda treme
                dx, dy = self._rng.normal(0, self._tremor * 0.6, 2)
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                img[:] = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                                        borderMode=cv2.BORDER_REFLECT)

    def _desenhar_saindo(self, img):
        """Corvo atravessando a boca: aparece so pelo buraco da boca e da boca para fora."""
        cor, alfa, info = sprite_pousado()
        lp = self._lp
        bx, by = self._boca_atual
        alcance = (self._L + self._cauda) * self._esc * 1.3
        H, W = img.shape[:2]
        x0, y0 = int(max(0, bx - alcance)), int(max(0, by - alcance))
        x1, y1 = int(min(W, bx + alcance)), int(min(H, by + alcance))
        if x1 <= x0 or y1 <= y0:
            return
        roi = img[y0:y1, x0:x1]
        tmp = roi.copy()
        colar(tmp, cor, alfa, info["centro"], (lp["pos"][0] - x0, lp["pos"][1] - y0), lp["ang"],
              self._esc, lp["esp"])
        boca = np.zeros(roi.shape[:2], np.uint8)
        if self._labios is not None:
            lb = self._labios_esticados()
            cv2.fillPoly(boca, [(lb - [x0, y0]).astype(np.int32)], 255, cv2.LINE_AA)
            meia = float(np.abs((lb - [bx, by]) @ self._d).max())
        else:
            meia = self._rosto_w * 0.13 * (1 + self._estica)
            cv2.ellipse(boca, (int(bx - x0), int(by - y0)), (int(self._rosto_w * 0.17 *
                        (1 + self._estica)), int(meia)), 0, 0, 360, 255, -1, cv2.LINE_AA)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        proj = (xx - bx) * self._d[0] + (yy - by) * self._d[1]
        fora = np.clip((proj - meia * 0.85) / 4, 0, 1)
        vis = np.maximum(cv2.GaussianBlur(boca, (0, 0), 1.2).astype(np.float32) / 255,
                         fora).astype(np.float32)
        roi[:] = cv2.blendLinear(roi, tmp, 1 - vis, vis)

    def _desenhar_pela_boca(self, img, ctx, c: Corvo, saida: float):
        vis = self._janela_boca(ctx, min(1.0, saida), c.tam)
        tmp = img.copy()
        c.desenhar(tmp)
        img[:] = cv2.blendLinear(img, tmp, 1 - vis, vis)

    def ao_desativar(self, ctx):
        self.corvos, self.penas = [], []
        self._decolou = True
        self._tremor = 0.0
        self._vermelho = 0.0

    # ------------------------------------------------------------ guia do gesto
    def passos(self):
        return [
            Passo("Olhe para a câmera e ABRA BEM a boca (como quem boceja).", _ilustra_boca),
            Passo("Segure aberta um instante: um corvo força a saída de dentro dela, pula para "
                  "o seu ombro e explode. Aí você se desfaz em corvos! Abra a boca de novo "
                  "para voltar.",
                  _ilustra_corvos),
        ]

    def checklist(self, est):
        r = est.rosto
        return [
            ("Rosto na câmera", r is not None),
            ("Boca bem aberta", r is not None and r.abertura >= BOCA_ABERTA),
        ]

    def desenhar_icone(self, img, x, y, w, h, t):
        s = min(w, h)
        cv2.circle(img, (int(x + w / 2), int(y + h / 2)), int(s * 0.42), (150, 140, 150), -1,
                   cv2.LINE_AA)
        _desenhar_corvo_em(img, x + w / 2, y + h / 2 + s * 0.04, s * 1.25, t)


# ---------------------------------------------------------------- ilustracoes
def _desenhar_boca_aberta(img, boca, rosto_w, ab):
    """Boca escancarada: buraco escuro com borda interna avermelhada e fundo preto."""
    bx, by = boca
    rx, ry = rosto_w * 0.17 * ab, rosto_w * 0.13 * ab
    if rx < 2:
        return
    r = int(max(rx, ry) * 1.6) + 4
    x0, y0 = int(bx) - r, int(by) - r
    H, W = img.shape[:2]
    ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + 2 * r), min(H, y0 + 2 * r)
    if ax1 <= ax0 or ay1 <= ay0:
        return
    yy, xx = np.mgrid[ay0:ay1, ax0:ax1].astype(np.float32)
    d = np.sqrt(((xx - bx) / rx) ** 2 + ((yy - by) / ry) ** 2)
    a = np.clip((1.0 - d) * min(rx, ry) / 2.5, 0, 1)                   # borda macia
    fundo = np.clip(d / 0.9, 0, 1)[..., None]                           # preto no fundo
    cor = np.array([6, 4, 8], np.float32) * (1 - fundo) + np.array([40, 34, 80], np.float32) * fundo
    sub = img[ay0:ay1, ax0:ax1]
    sub[:] = (sub * (1 - a[..., None]) + cor * a[..., None]).astype(np.uint8)


def _desenhar_corvo_em(img, cx, cy, largura, t, espelhar=False):
    q = quadros_corvo()
    spr = q[int(t * 8 * len(q)) % len(q)]
    if espelhar:
        spr = spr[:, ::-1]
    esc = largura / spr.shape[1]
    spr = cv2.resize(spr, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
    h, w = spr.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    H, W = img.shape[:2]
    ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if ax1 <= ax0 or ay1 <= ay0:
        return
    p = spr[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    a = p[..., 3:4] / 255.0
    sub = img[ay0:ay1, ax0:ax1]
    sub[:] = (sub * (1 - a) + p[..., :3] * a).astype(np.uint8)


def _rosto_ilustrado(img, cx, cy, s, abertura):
    cv2.circle(img, (int(cx), int(cy)), int(s * 0.22), (150, 175, 205), -1, cv2.LINE_AA)
    for dx in (-1, 1):
        cv2.circle(img, (int(cx + dx * s * 0.08), int(cy - s * 0.04)), max(2, int(s * 0.02)),
                   (40, 30, 30), -1, cv2.LINE_AA)
    cv2.ellipse(img, (int(cx), int(cy + s * 0.1)),
                (int(s * 0.06), max(1, int(s * 0.075 * abertura))), 0, 0, 360, (40, 30, 60), -1,
                cv2.LINE_AA)


def _ilustra_boca(img, x, y, w, h, t):
    s = min(w, h)
    k = min(1.0, (t % 2.0) / 0.8)
    _rosto_ilustrado(img, x + w / 2, y + h * 0.5, s, 0.1 + 0.9 * k)


def _ilustra_corvos(img, x, y, w, h, t):
    ciclo = t % 2.6
    s = min(w, h)
    cx, cy = x + w / 2, y + h * 0.5
    _rosto_ilustrado(img, cx, cy, s, 1.0 if ciclo < 1.2 else 0.15)
    if ciclo < 0.5:
        anel_progresso(img, (x + w * 0.84, y + h * 0.18), s * 0.11, ciclo / 0.4)
        return
    if ciclo < 1.2:                                   # sai da boca e pula para o ombro
        k = min(1.0, (ciclo - 0.5) / 0.6)
        px, py = cx + s * 0.25 * k, cy + s * 0.1 + s * 0.2 * k
        _desenhar_corvo_em(img, px, py, s * (0.12 + 0.4 * k), t)
        return
    k = (ciclo - 1.2) / 1.4
    for i in range(4):
        kk = k - i * 0.12
        if kk <= 0:
            continue
        lado = 1 if i % 2 == 0 else -1
        _desenhar_corvo_em(img, cx + lado * kk * w * 0.42, cy + s * 0.25 - kk * h * 0.5,
                           s * 0.45, t + i * 0.3, espelhar=lado < 0)


@lru_cache(maxsize=2)
def _vinheta(w: int, h: int) -> np.ndarray:
    """Bordas escuras (3 canais, 0..1) para o vermelho ficar mais dramatico no centro."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / (w * 0.62)) ** 2 + ((yy - h / 2) / (h * 0.62)) ** 2)
    m = np.clip(1.15 - d * d * 0.85, 0.25, 1).astype(np.float32)
    return cv2.merge([m, m, m])


def _trancos(u: float, n: int) -> tuple[float, float]:
    """Progresso 0..1 aos empurroes: ``n`` avancos rapidos com pausas entre eles.
    Devolve (progresso, forca do empurrao agora 0..1)."""
    u = min(max(u, 0.0), 1.0)
    i = min(int(u * n), n - 1)
    f = (u * n - i) / 0.45                         # avanca em 45% do trecho, depois pausa
    k = min(1.0, f)
    k = k * k * (3 - 2 * k)
    return (i + k) / n, (math.sin(math.pi * k) if f < 1 else 0.0)


def _esticar(img, centro, hw, s):
    """Estica a boca para fora (lente de aumento local): como se algo forcasse a saida."""
    R = hw * ESTICA_RAIO
    cx, cy = float(centro[0]), float(centro[1])
    H, W = img.shape[:2]
    x0, y0 = int(max(0, cx - R)), int(max(0, cy - R))
    x1, y1 = int(min(W, cx + R + 1)), int(min(H, cy + R + 1))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    ox, oy = xx - cx, yy - cy
    r = np.sqrt(ox * ox + oy * oy) / R
    f = 1 - s * np.clip(1 - r, 0, 1) ** 2
    img[y0:y1, x0:x1] = cv2.remap(img, cx + ox * f, cy + oy * f, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT)


def _escurecer_boca(img, labios):
    """Escurece o interior real da boca: quase preto no fundo (garganta) e suave perto dos
    labios. A margem cobre todo o desfoque, entao nao sobra borda reta (o "quadrado")."""
    x, y, w, h = cv2.boundingRect(labios.astype(np.int32))
    if w < 3 or h < 3:
        return
    sig = max(1.0, min(w, h) * 0.12)
    mg = int(3 * sig) + 3
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x - mg), max(0, y - mg), min(W, x + w + mg), min(H, y + h + mg)
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [(labios - [x0, y0]).astype(np.int32)], 255, cv2.LINE_AA)
    prof = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5)
    a = np.clip(prof / (min(w, h) * 0.3 + 1), 0, 1) ** 0.7 * 0.85
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), sig)
    sub = img[y0:y1, x0:x1]
    sub[:] = (sub * (1 - a[..., None])).astype(np.uint8)
