"""Tronco de madeira realista (desenhado por codigo), que cai girando e tomba no chao.

Desenho (sprite BGRA gerado uma vez por tamanho, em resolucao dobrada):
- cilindro grosso (comprimento ~2x o diametro), eixo na vertical do sprite,
- casca com sulcos longos no comprimento (fusos claros e escuros),
- sombreado de cilindro (lado direito mais escuro),
- ponta de baixo cortada: madeira clara com aneis; ponta de cima arredondada.

Fisica sem chao (``chao=None``, usado na Bomba): cai girando ate sair por baixo da
tela; quem usa toca o "toc" um instante depois (o chao fica fora da imagem).

Fisica com chao (por fases):
1. ``caindo``: aparece inclinado no ar, gira e cai com gravidade;
2. bate a ponta no chao -> ``ao_bater`` (som "toc" + poeira) e comeca a tombar;
3. ``tombando``: gira pela base ate deitar -> segundo "toc", mais fraco;
4. ``parado``: deitado, com um leve balanco amortecido.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

GRAVIDADE = 1900.0      # px/s^2 (um pouco "camera lenta", para ver a queda)

# paleta estilo anime (BGR): verde-acinzentado chapado, sombra em 2 tons
BASE = (128, 168, 132)
SOMBRA = (96, 132, 104)
SOMBRA_2 = (74, 104, 82)
LUZ = (156, 192, 160)
LINHA = (44, 66, 52)
PONTA = (120, 150, 136)
PONTA_ESCURA = (70, 88, 80)
METAL = (58, 56, 60)
METAL_LUZ = (120, 118, 124)


def _kunai(img, mask, base, ang, tam, S):
    """Kunai cravada: so o cabo com anel aparece (a lamina esta dentro do tronco)."""
    d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    n = np.array([-d[1], d[0]])
    b = np.array(base, float)
    # ``d`` aponta para FORA do tronco: a lamina entra (-d), o cabo sai (+d)
    lam = np.array([b - n * tam * 0.09, b - d * tam * 0.12, b + n * tam * 0.09])
    cv2.fillPoly(img, [lam.astype(np.int32)], METAL, cv2.LINE_AA)
    cv2.fillPoly(mask, [lam.astype(np.int32)], 255, cv2.LINE_AA)
    fim = b + d * tam * 0.4
    cv2.line(img, tuple(b.astype(int)), tuple(fim.astype(int)), METAL, int(tam * 0.07), cv2.LINE_AA)
    cv2.line(mask, tuple(b.astype(int)), tuple(fim.astype(int)), 255, int(tam * 0.07), cv2.LINE_AA)
    for k in np.linspace(0.06, 0.36, 4):              # faixas do cabo enrolado
        q = b + d * tam * k
        cv2.line(img, tuple((q - n * tam * 0.04).astype(int)), tuple((q + n * tam * 0.04).astype(int)),
                 METAL_LUZ, max(1, S), cv2.LINE_AA)
    anel = fim + d * tam * 0.1
    cv2.circle(img, tuple(anel.astype(int)), int(tam * 0.09), METAL, int(tam * 0.035) + 1, cv2.LINE_AA)
    cv2.circle(mask, tuple(anel.astype(int)), int(tam * 0.09) + int(tam * 0.02), 255, -1, cv2.LINE_AA)
    cv2.circle(mask, tuple(anel.astype(int)), max(1, int(tam * 0.05)), 0, -1, cv2.LINE_AA)


def _shuriken(img, mask, c, r, giro):
    pts = []
    for k in range(8):
        a = np.radians(giro + k * 45)
        rr = r if k % 2 == 0 else r * 0.32
        pts.append((c[0] + np.cos(a) * rr, c[1] + np.sin(a) * rr))
    pts = np.array(pts, np.int32)
    cv2.fillPoly(img, [pts], METAL, cv2.LINE_AA)
    cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
    cv2.circle(img, (int(c[0]), int(c[1])), max(1, int(r * 0.13)), METAL_LUZ, -1, cv2.LINE_AA)


def _ruido(rng, h, w, celula_y, celula_x, oitavas=3):
    """Ruido suave (soma de oitavas de ruido gaussiano ampliado), media 0 e desvio ~1."""
    tot = np.zeros((h, w), np.float32)
    amp, peso = 1.0, 0.0
    for _ in range(oitavas):
        g = rng.normal(0, 1, (max(2, int(h / celula_y)), max(2, int(w / celula_x)))).astype(np.float32)
        tot += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        peso += amp
        amp *= 0.5
        celula_y, celula_x = celula_y / 2, celula_x / 2
    tot /= peso
    return tot / (tot.std() + 1e-6)


def _casca_plana(rng, h, w):
    """Textura da casca "desenrolada": relevo (0..1) e variacao de cor."""
    # fissuras: onde o ruido esticado na vertical passa perto de zero (rede de rachaduras)
    n = _ruido(rng, h, w, celula_y=w * 0.7, celula_x=w / 16, oitavas=2)
    n2 = _ruido(rng, h, w, celula_y=w * 0.5, celula_x=w / 26, oitavas=2)
    fissura = np.minimum(np.clip(np.abs(n) / 0.3, 0, 1), 0.35 + 0.65 * np.clip(np.abs(n2) / 0.25, 0, 1))
    fissura = fissura ** 0.6
    placas = _ruido(rng, h, w, celula_y=w * 0.35, celula_x=w / 10, oitavas=2)
    fino = _ruido(rng, h, w, celula_y=w / 10, celula_x=w / 40, oitavas=2)
    relevo = fissura * (0.75 + 0.15 * placas) + 0.06 * fino
    cor = _ruido(rng, h, w, celula_y=w * 0.6, celula_x=w / 3, oitavas=2)
    return relevo.astype(np.float32), cor.astype(np.float32)


@lru_cache(maxsize=6)
def sprite_tronco(comprimento: int, diametro: int, semente: int = 5) -> np.ndarray:
    """BGRA de um tronco realista com o eixo na vertical; ponta cortada embaixo.

    A casca e gerada "desenrolada" e enrolada no cilindro (arcsen), com relevo
    iluminado por normal (luz de cima-esquerda) e oclusao nas fissuras.
    """
    S = 2
    L, D = int(comprimento) * S, int(diametro) * S
    ry = int(D * 0.24)
    margem = int(D * 0.6)                           # espaco para os cabos das kunais
    W, H = D + 2 * margem, L + 2 * ry + 2 * S
    rng = np.random.default_rng(semente)
    cx = W // 2
    y_top, y_bot = ry + S, ry + S + L
    esq = cx - D // 2

    # ---- casca enrolada no cilindro
    larg_plana = int(D * 1.6)
    relevo, varcor = _casca_plana(rng, H, larg_plana)
    xs = np.arange(W, dtype=np.float32)
    u = np.clip((xs - cx) / (D / 2), -0.999, 0.999)
    mapa_x = ((np.arcsin(u) / np.pi + 0.5) * (larg_plana - 1)).astype(np.float32)
    mapa_x = np.repeat(mapa_x[None, :], H, 0)
    mapa_y = np.repeat(np.arange(H, dtype=np.float32)[:, None], W, 1)
    # o cilindro visto de leve por cima: a textura curva junto com as pontas elipticas
    nz = np.sqrt(np.clip(1 - u * u, 0, 1))
    mapa_y = mapa_y - (nz * ry)[None, :] * 0.0
    rel = cv2.remap(relevo, mapa_x, mapa_y, cv2.INTER_LINEAR)
    cor_v = cv2.remap(varcor, mapa_x, mapa_y, cv2.INTER_LINEAR)

    # normal = normal do cilindro + inclinacao do relevo
    gx = cv2.Sobel(rel, cv2.CV_32F, 1, 0, ksize=3) * 2.2
    gy = cv2.Sobel(rel, cv2.CV_32F, 0, 1, ksize=3) * 2.2
    nxc = np.repeat(u[None, :], H, 0)
    nzc = np.repeat(nz[None, :], H, 0)
    nx, ny, nzn = nxc - gx * nzc, -gy, nzc + 0.0
    norma = np.sqrt(nx * nx + ny * ny + nzn * nzn) + 1e-6
    luz = np.array([-0.55, -0.45, 0.70]); luz /= np.linalg.norm(luz)
    difusa = np.clip((nx * luz[0] + ny * luz[1] + nzn * luz[2]) / norma, 0, 1)
    ao = 0.35 + 0.65 * np.clip(rel / 0.8, 0, 1)            # fundo das fissuras escuro
    borda = 0.55 + 0.45 * nzc ** 0.6                         # escurece nas laterais
    brilho = (0.18 + 0.95 * difusa) * ao * borda

    # cor da casca: cinza-marrom, com manchas mais acinzentadas (liquen) e mais quentes
    marrom = np.array([60, 76, 92], np.float32)              # BGR
    cinza = np.array([98, 104, 108], np.float32)
    quente = np.array([50, 68, 92], np.float32)
    t1 = np.clip(cor_v * 0.5 + 0.5, 0, 1)[..., None]
    t2 = np.clip(-cor_v * 0.6, 0, 1)[..., None]
    base = marrom * (1 - t1 * 0.6) + cinza * t1 * 0.6
    base = base * (1 - t2) + quente * t2
    # topo das placas um pouco mais claro e acinzentado (gasto)
    topo = np.clip((rel - 0.7) / 0.3, 0, 1)[..., None]
    base = base * (1 - topo * 0.35) + cinza * 1.25 * topo * 0.35
    img = np.clip(base * brilho[..., None] * 1.45, 0, 255).astype(np.uint8)

    # ---- silhueta (com bordas levemente irregulares pela casca)
    mask = np.zeros((H, W), np.uint8)
    ys = np.arange(y_top, y_bot + 1, 4)
    onda_e = _ruido(rng, len(ys), 1, celula_y=6, celula_x=1, oitavas=2)[:, 0] * S * 1.2
    onda_d = _ruido(rng, len(ys), 1, celula_y=6, celula_x=1, oitavas=2)[:, 0] * S * 1.2
    corpo = np.concatenate([np.stack([esq + onda_e, ys], 1),
                            np.stack([esq + D + onda_d, ys], 1)[::-1]]).astype(np.int32)
    cv2.fillPoly(mask, [corpo], 255, cv2.LINE_AA)
    cv2.ellipse(mask, (cx, y_top), (D // 2, ry), 0, 180, 360, 255, -1, cv2.LINE_AA)
    # ponta de cima: casca quebrada/arredondada, mais escura
    topo_m = np.zeros((H, W), np.uint8)
    cv2.ellipse(topo_m, (cx, y_top), (D // 2, ry), 0, 0, 360, 255, -1, cv2.LINE_AA)

    # ---- ponta de baixo cortada: madeira com aneis, cerne mais escuro e rachaduras
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = (xx - cx - D * 0.04) / (D / 2), (yy - y_bot) / ry
    r = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    face = np.zeros((H, W), np.uint8)
    cv2.ellipse(face, (cx, y_bot), (D // 2, ry), 0, 0, 360, 255, -1, cv2.LINE_AA)
    ond = _ruido(rng, 64, 1, celula_y=8, celula_x=1, oitavas=2)[:, 0]
    perturb = np.interp((ang + np.pi) / (2 * np.pi) * 63, np.arange(64), ond) * 0.025
    rr = r + perturb
    aneis = 0.5 + 0.5 * np.cos(rr * 2 * np.pi * 13)
    aneis = aneis ** 3
    alburno = np.array([120, 172, 205], np.float32)
    cerne = np.array([78, 120, 165], np.float32)
    k = np.clip((rr - 0.45) / 0.15, 0, 1)[..., None]
    madeira = cerne * (1 - k) + alburno * k
    madeira = madeira * (1 - 0.22 * aneis[..., None])
    grao = _ruido(rng, H, W, celula_y=3, celula_x=3, oitavas=1)
    madeira = madeira * (0.94 + 0.04 * grao[..., None])
    madeira = madeira * (0.92 - 0.12 * dy[..., None].clip(-1, 1))    # luz de cima
    # anel de casca em volta da face
    casca_borda = (rr > 0.9)[..., None]
    madeira = np.where(casca_borda, np.array([40, 56, 72], np.float32), madeira)
    sel = face > 0
    img[sel] = np.clip(madeira[sel], 0, 255).astype(np.uint8)
    mask[sel] = 255
    # rachaduras radiais do centro
    for _ in range(3):
        a0 = rng.uniform(0, 2 * np.pi); comp = rng.uniform(0.35, 0.8)
        pts = []
        for t in np.linspace(0.03, comp, 8):
            a1 = a0 + rng.normal(0, 0.06)
            pts.append((cx + D * 0.04 + np.cos(a1) * t * D / 2, y_bot + np.sin(a1) * t * ry))
        cv2.polylines(img, [np.array(pts, np.int32)], False, (34, 48, 62), max(1, S), cv2.LINE_AA)
    cv2.ellipse(img, (cx, y_bot), (D // 2, ry), 0, 0, 360, (28, 38, 48), S, cv2.LINE_AA)

    # sombra de contato suave na borda da silhueta (some o recorte "adesivo")
    img[mask == 0] = 0

    # armas cravadas
    _kunai(img, mask, (esq + D * 0.08, y_top + L * 0.28), 200, D * 0.9, S)
    _kunai(img, mask, (esq + D * 0.12, y_top + L * 0.52), 195, D * 0.8, S)
    _kunai(img, mask, (cx + D * 0.25, y_top + L * 0.1), -110, D * 0.7, S)
    _shuriken(img, mask, (cx + D * 0.08, y_top + L * 0.38), D * 0.15, 20)
    _shuriken(img, mask, (cx - D * 0.15, y_top + L * 0.66), D * 0.13, 50)

    bgra = np.dstack([img, mask])
    return cv2.resize(bgra, (W // S, H // S), interpolation=cv2.INTER_AREA)


class Tronco:
    """``(x, y)`` = centro do tronco; ``ang`` em graus (0 = em pe, 90 = deitado)."""

    def __init__(self, x: float, y: float, comprimento: float, chao: float | None = None,
                 ao_bater=None, lado: int = 1):
        """``chao=None``: nao ha chao na tela; o tronco so cai (girando) ate sair por baixo."""
        self.L = int(max(80, comprimento))
        self.D = int(self.L) // 2
        self.x, self.y = float(x), float(y)
        self.vx, self.vy = 0.0, -150.0            # pulinho ao aparecer
        self.lado = 1 if lado >= 0 else -1        # para que lado tomba
        self.ang = -32.0 * self.lado              # ja surge inclinado
        self.vang = 70.0 * self.lado
        # chega ao chao levemente inclinado para -lado e tomba para esse lado. O sprite e
        # espelhado conforme o lado para as kunais ficarem viradas para CIMA quando deitar.
        self.lado_tombo = -self.lado
        self.espelhar = self.lado_tombo < 0
        self.chao = None if chao is None else float(chao)
        self.ao_bater = ao_bater
        self.fase = "caindo"
        self.alfa = 1.0

    @property
    def _meio_comp(self) -> float:
        return self.L / 2 + self.D * 0.2

    def _altura_ponta(self) -> float:
        """Distancia do centro ate o ponto mais baixo do tronco girado."""
        a = np.radians(self.ang)
        return abs(np.cos(a)) * self._meio_comp + abs(np.sin(a)) * self.D / 2

    def passo(self, dt: float):
        if self.fase == "caindo":
            self.vy += GRAVIDADE * dt
            self.y += self.vy * dt
            self.x += self.vx * dt
            self.ang += self.vang * dt
            if self.chao is not None and self.y + self._altura_ponta() >= self.chao:
                self.y = self.chao - self._altura_ponta()
                if self.ao_bater:
                    self.ao_bater(self, min(1.0, self.vy / 1200))
                self.fase = "tombando"
                self.vang = 60.0 * self.lado if abs(self.ang) < 20 else self.vang * 0.6
                self.lado = self.lado_tombo
                self.vang = abs(self.vang) * self.lado
        elif self.fase == "tombando":
            # torque da gravidade cresce com a inclinacao (pivo na ponta de baixo)
            self.vang += 900.0 * np.sin(np.radians(abs(self.ang)) + 0.15) * self.lado * dt
            self.ang += self.vang * dt
            self.y = self.chao - self._altura_ponta()
            if abs(self.ang) >= 90:
                self.ang = 90.0 * self.lado
                if self.ao_bater:
                    self.ao_bater(self, 0.55)
                self.vang = -self.vang * 0.12
                self.fase = "parado"
                self.y = self.chao - self._altura_ponta()
        else:
            self.vang += (-60.0 * (self.ang - 90 * self.lado) - 8.0 * self.vang) * dt
            self.ang += self.vang * dt
            self.y = self.chao - self._altura_ponta()

    def saiu(self, altura_tela: float) -> bool:
        """True quando o tronco inteiro ja passou da borda de baixo da tela."""
        return self.y - self._altura_ponta() - self.D * 0.6 > altura_tela

    def desenhar(self, img: np.ndarray):
        if self.alfa <= 0.01:
            return
        spr = sprite_tronco(self.L, self.D)
        if self.espelhar:
            spr = spr[:, ::-1]
        h, w = spr.shape[:2]
        H, W = img.shape[:2]
        # sombra no chao
        perto = 0.0 if self.chao is None else \
            float(np.clip(1 - (self.chao - self.y - self._altura_ponta()) / 350, 0, 1))
        if perto > 0:
            meia = int(abs(np.sin(np.radians(self.ang))) * self._meio_comp + self.D * 0.6)
            sh = max(4, int(self.D * 0.18))
            sx0, sy0, sx1, sy1 = int(self.x - meia), int(self.chao - sh), int(self.x + meia), \
                int(self.chao + sh)
            ax0, ay0, ax1, ay1 = max(0, sx0), max(0, sy0), min(W, sx1), min(H, sy1)
            if ax1 > ax0 and ay1 > ay0:
                som = np.zeros((sy1 - sy0, sx1 - sx0), np.float32)
                cv2.ellipse(som, (meia, sh), (max(2, int(meia * 0.85)), max(2, sh // 2)), 0, 0, 360,
                            1, -1)
                som = cv2.GaussianBlur(som, (0, 0), max(3, sh * 0.6)) * 0.5 * perto * self.alfa
                som = som[ay0 - sy0:ay1 - sy0, ax0 - sx0:ax1 - sx0]
                sub = img[ay0:ay1, ax0:ax1]
                sub[:] = (sub * (1 - som[..., None])).astype(np.uint8)
        diag = int(np.hypot(w, h)) + 4
        M = cv2.getRotationMatrix2D((w / 2, h / 2), -self.ang, 1.0)
        M[0, 2] += diag / 2 - w / 2
        M[1, 2] += diag / 2 - h / 2
        rot = cv2.warpAffine(spr, M, (diag, diag), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        x0, y0 = int(self.x - diag / 2), int(self.y - diag / 2)
        ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + diag), min(H, y0 + diag)
        if ax1 <= ax0 or ay1 <= ay0:
            return
        pedaco = rot[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
        a = pedaco[..., 3:4].astype(np.float32) / 255 * self.alfa
        sub = img[ay0:ay1, ax0:ax1]
        sub[:] = (sub * (1 - a) + pedaco[..., :3] * a).astype(np.uint8)
