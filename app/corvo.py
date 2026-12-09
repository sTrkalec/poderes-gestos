"""Corvo realista com olho Sharingan (mistura de realismo e anime), desenhado por codigo.

Desenho: um ciclo de batida de asa (``QUADROS`` quadros) e gerado uma vez como
sprites BGRA, visto de lado e virado para a direita. Cada pena e desenhada como
relevo (cupula, haste, barbas) e o quadro e iluminado: sombra nas dobras e o
reflexo azul-violeta das penas de corvo. A asa e vista de lado: o comprimento aparente e
``L * |sen(elevacao)|``, entao quando a asa passa pela horizontal ela fica fina
(de perfil), como num passaro de verdade.

Voo: o corvo nasce pequeno num ponto (a boca), cresce rapido como se viesse
na direcao da camera e depois voa para fora da tela, balancando e batendo asa.
"""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

QUADROS = 12
BASE = 140                       # comprimento do corpo no sprite (px)

ALBEDO = 20.0                    # penas de corvo: quase preto
ALB_BICO = 34.0
LUZ = np.array([-0.45, -0.65, 0.62]); LUZ /= np.linalg.norm(LUZ)
MEIO = LUZ + np.array([0, 0, 1.0]); MEIO /= np.linalg.norm(MEIO)
IRIS_A = np.array([210, 120, 70], np.float32)    # reflexo azul (BGR)
IRIS_B = np.array([190, 70, 120], np.float32)    # reflexo violeta


class _Tela:
    """Buffers do desenho em relevo: altura, albedo, brilho especular e cobertura."""

    def __init__(self, h, w):
        self.h = np.zeros((h, w), np.float32)
        self.alb = np.zeros((h, w), np.float32)
        self.spec = np.zeros((h, w), np.float32)     # 1 = pena (brilho furta-cor), 0.3 = bico
        self.a = np.zeros((h, w), np.float32)

    def pintar(self, y0, x0, m, h, alb, spec):
        """Pinta por cima (pintor): onde ``m`` (0..1) cobre, troca altura/albedo/brilho."""
        H, W = self.a.shape
        y1, x1 = y0 + m.shape[0], x0 + m.shape[1]
        cy0, cx0, cy1, cx1 = max(0, y0), max(0, x0), min(H, y1), min(W, x1)
        if cy1 <= cy0 or cx1 <= cx0:
            return
        sl = (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))
        mm = m[sl]
        alvo = (slice(cy0, cy1), slice(cx0, cx1))
        for buf, val in ((self.h, h), (self.alb, alb), (self.spec, spec)):
            v = val[sl] if isinstance(val, np.ndarray) else val
            buf[alvo] = buf[alvo] * (1 - mm) + v * mm
        self.a[alvo] = np.maximum(self.a[alvo], mm)


def _pena(tela: _Tela, centro, comp, larg, ang, altura, tom, rng, S, barba=1.0, alb=None,
          spec=1.0):
    """Pena realista: lamina em cupula, raque (haste) saltada, barbas finas e ponta gasta."""
    r = int(max(comp, larg) / 2) + 3
    cx, cy = centro
    x0, y0 = int(cx) - r, int(cy) - r
    yy, xx = np.mgrid[0:2 * r, 0:2 * r].astype(np.float32)
    dx, dy = xx + x0 - cx, yy + y0 - cy
    a = math.radians(ang)
    u = dx * math.cos(a) + dy * math.sin(a)          # ao longo da pena (+ = ponta)
    v = -dx * math.sin(a) + dy * math.cos(a)         # atravessado
    hl, hw = comp / 2, larg / 2
    un = u / hl
    # largura afina na ponta e na base; ponta irregular (barbas separadas)
    perfil = np.sqrt(np.clip(1 - un ** 2, 0, 1)) * (1 - 0.25 * np.clip(un, 0, 1))
    franja = 1 + 0.08 * np.sin(v / max(1.0, hw) * 9 + rng.uniform(0, 6)) * np.clip(un, 0, 1)
    vn = np.abs(v) / (hw * perfil * franja + 1e-3)
    m = np.clip((1 - vn) * hw / 1.2, 0, 1) * (np.abs(un) < 1)
    if not m.any():
        return
    cupula = np.sqrt(np.clip(1 - vn ** 2, 0, 1))
    raque = np.exp(-(v / max(0.8 * S, hw * 0.07)) ** 2) * (un < 0.95)
    barbas = np.sin((v * 0.9 - u * 0.5) * (2.6 / S) + rng.uniform(0, 6))
    h = altura + hw * (0.16 * cupula + 0.08 * raque) + 0.35 * S * barba * barbas * (1 - raque)
    alb = (ALBEDO if alb is None else alb) * tom * (1 + 0.1 * barba * barbas + 0.35 * raque)
    tela.pintar(y0, x0, m, h, alb, spec)


def _elipsoide(tela: _Tela, centro, rx, ry, ang, altura, alb, spec, textura=0.0, rng=None, S=2,
               uniao=True):
    r = int(max(rx, ry)) + 2
    cx, cy = centro
    x0, y0 = int(cx) - r, int(cy) - r
    yy, xx = np.mgrid[0:2 * r, 0:2 * r].astype(np.float32)
    dx, dy = xx + x0 - cx, yy + y0 - cy
    a = math.radians(ang)
    u = (dx * math.cos(a) + dy * math.sin(a)) / rx
    v = (-dx * math.sin(a) + dy * math.cos(a)) / ry
    d = u * u + v * v
    m = np.clip((1 - d) * min(rx, ry) / 2.0, 0, 1)
    h = altura + np.sqrt(np.clip(1 - d, 0, 1)) * min(rx, ry) * 0.9
    if textura and rng is not None:
        # plumagem do corpo: fios finos e compridos (ruido esticado ao longo do corpo)
        g = rng.normal(0, 1, (max(2, 2 * r // (2 * S)), max(2, 2 * r // (10 * S)))).astype(np.float32)
        g = cv2.resize(g, (2 * r, 2 * r), interpolation=cv2.INTER_CUBIC)
        M = cv2.getRotationMatrix2D((r, r), -ang + 90, 1.0)
        g = cv2.warpAffine(g, M, (2 * r, 2 * r), borderMode=cv2.BORDER_REFLECT)
        h = h + textura * S * g
    if uniao:
        # junta com o que ja existe pelo MAIOR relevo: cabeca, pescoco e corpo viram uma forma so
        H, W = tela.a.shape
        cy0, cx0 = max(0, y0), max(0, x0)
        cy1, cx1 = min(H, y0 + 2 * r), min(W, x0 + 2 * r)
        sl = (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))
        alvo = (slice(cy0, cy1), slice(cx0, cx1))
        velho = tela.h[alvo] * (tela.a[alvo] > 0.5)
        h = h.copy()
        h[sl] = np.where(m[sl] > 0, np.maximum(h[sl], velho), h[sl])
        m = m.copy()
        m[sl] = np.maximum(m[sl], 0)
    tela.pintar(y0, x0, m, h, alb, spec)


def _asa(tela, ombro, elev, B, S, longe: bool, rng, altura):
    """Asa vista de lado. ``elev`` em graus (+ = para cima)."""
    L = B * 1.25
    se = math.sin(math.radians(elev))
    v = np.array([-0.18 * L, -L * se])
    tom = 0.6 if longe else 1.0
    sinal = 1 if se >= 0 else -1
    # primarias primeiro (ficam por baixo), depois secundarias, depois coberteiras
    for i in range(7):
        f = i / 6
        base = ombro + v * (0.66 + 0.09 * f)
        dv = v / (np.linalg.norm(v) + 1e-6)
        d = dv * (1 - f * 0.75) + np.array([-1.0, 0.0]) * (0.25 + f * 0.75)
        d /= np.linalg.norm(d) + 1e-6
        comp = B * (0.64 - 0.12 * f) * (0.45 + 0.55 * abs(se)) + B * 0.14
        _pena(tela, base + d * comp * 0.5, comp, B * 0.1, math.degrees(math.atan2(d[1], d[0])),
              altura + i * 0.5 * S, tom, rng, S)
    n_sec = 14
    dv = v / (np.linalg.norm(v) + 1e-6)
    for i in range(n_sec):
        s = 0.1 + 0.6 * i / (n_sec - 1)
        base = ombro + v * s
        comp = B * 0.56 * (1.0 - 0.1 * s)
        # leque: as de perto do corpo apontam para tras, as de fora puxam para a ponta da asa
        d = np.array([-1.0, 0.18 * sinal]) + dv * (0.15 + 0.5 * s)
        d /= np.linalg.norm(d)
        ang = math.degrees(math.atan2(d[1], d[0])) + rng.uniform(-3, 3)
        _pena(tela, base + d * comp * 0.45, comp, B * 0.095, ang, altura + 6 * S + i * 0.25 * S,
              tom, rng, S)
    for fila in range(2):                                # coberteiras: 2 filas de penas curtas
        for i in range(9):
            s = 0.06 + 0.58 * i / 8
            base = ombro + v * s + np.array([-B * 0.07 * fila, 0])
            comp = B * (0.22 - 0.05 * fila)
            ang = math.degrees(math.atan2(0.22 * sinal, -1.0)) + rng.uniform(-8, 8)
            _pena(tela, base + np.array([-comp * 0.35, 0]), comp, B * 0.085, ang,
                  altura + (12 + 4 * fila) * S + i * 0.2 * S, tom * 1.05, rng, S)


def _iluminar(tela: _Tela, S) -> np.ndarray:
    """Luz de cima-esquerda + reflexo furta-cor azul/violeta + oclusao nas dobras."""
    h = cv2.GaussianBlur(tela.h, (0, 0), 0.7 * S)
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8
    n = np.stack([-gx, -gy, np.ones_like(h) * 0.9], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
    dif = np.clip(n @ LUZ, 0, 1)
    esp = np.clip(n @ MEIO, 0, 1) ** 7
    oclu = np.clip(1 - (cv2.GaussianBlur(h, (0, 0), 6 * S) - h) / (10.0 * S), 0.5, 1)
    t = np.clip(0.5 + n[..., 0] * 1.5, 0, 1)[..., None]
    furta = IRIS_A * (1 - t) + IRIS_B * t
    base = tela.alb[..., None] * (0.55 + 0.9 * dif[..., None]) * oclu[..., None]
    brilho = esp[..., None] * tela.spec[..., None] * (furta * 0.22 + 10)
    return base + brilho


def _olho(img, centro, r, S, sharingan: bool):
    """Olho vidrado com reflexo; com ``sharingan``: iris vermelha, pupila e 3 tomoe."""
    cx, cy = centro
    c = (int(cx), int(cy))
    cv2.circle(img, c, int(r * 1.35), (14, 12, 14), -1, cv2.LINE_AA)      # pele em volta
    if sharingan:
        yy, xx = np.mgrid[-int(r) - 1:int(r) + 2, -int(r) - 1:int(r) + 2].astype(np.float32)
        d = np.sqrt(xx * xx + yy * yy) / r
        iris = np.stack([20 + 30 * d, 15 + 25 * d, 120 + 90 * (1 - d * 0.6)], -1)  # vermelho fundo
        m = np.clip((1 - d) * r, 0, 1)[..., None]
        y0, x0 = c[1] - int(r) - 1, c[0] - int(r) - 1
        sub = img[y0:y0 + iris.shape[0], x0:x0 + iris.shape[1]]
        sub[:] = sub * (1 - m) + iris * m
        cv2.circle(img, c, int(r * 0.62), (10, 10, 60), max(1, S // 2), cv2.LINE_AA)
        cv2.circle(img, c, max(1, int(r * 0.22)), (8, 6, 8), -1, cv2.LINE_AA)
        for k in range(3):
            a = math.radians(-90 + k * 120)
            p = (cx + math.cos(a) * r * 0.62, cy + math.sin(a) * r * 0.62)
            cv2.circle(img, (int(p[0]), int(p[1])), max(1, int(r * 0.16)), (8, 6, 8), -1, cv2.LINE_AA)
            a2 = a + math.radians(42)
            q = (cx + math.cos(a2) * r * 0.66, cy + math.sin(a2) * r * 0.66)
            cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), (8, 6, 8),
                     max(1, int(r * 0.08)), cv2.LINE_AA)
    else:
        cv2.circle(img, c, int(r), (25, 22, 26), -1, cv2.LINE_AA)
    # reflexo de vidro (a luz vem de cima-esquerda)
    cv2.ellipse(img, (int(cx - r * 0.35), int(cy - r * 0.4)), (max(1, int(r * 0.3)),
                max(1, int(r * 0.18))), -30, 0, 360, (235, 235, 240), -1, cv2.LINE_AA)
    cv2.circle(img, (int(cx + r * 0.35), int(cy + r * 0.35)), max(1, int(r * 0.08)),
               (160, 160, 170), -1, cv2.LINE_AA)


@lru_cache(maxsize=2)
def quadros_corvo(olho_vermelho: bool = True) -> tuple[np.ndarray, ...]:
    """Ciclo de batida de asa: ``QUADROS`` sprites BGRA (corvo de lado, virado para a direita).

    Cada pena vira relevo (altura) e o quadro e iluminado como uma foto: sombra nas
    dobras, barbas das penas e o reflexo azul-violeta tipico do corvo.
    """
    S = 2
    B = BASE * S
    W, H = int(B * 2.5), int(B * 3.0)
    centro = np.array([W * 0.5, H * 0.5])
    saida = []
    for k in range(QUADROS):
        rng = np.random.default_rng(11)
        fase = 2 * math.pi * k / QUADROS
        elev = 15 + 62 * math.cos(fase) - 8 * math.sin(2 * fase)
        corpo_dy = -B * 0.04 * math.cos(fase + 0.6)
        tela = _Tela(H, W)
        c = centro + np.array([0, corpo_dy])
        ombro = c + np.array([B * 0.08, -B * 0.1])

        _asa(tela, ombro + np.array([B * 0.14, -B * 0.05]), elev - 14, B, S, True, rng, 0.0)
        for i in range(6):                                           # cauda em leque
            f = (i - 2.5) / 2.5
            _pena(tela, c + np.array([-B * 0.62, B * 0.03 + f * B * 0.035]), B * 0.46, B * 0.12,
                  180 + f * 10, 20.0 * S + i * 0.4 * S, 0.95, rng, S)
        _elipsoide(tela, tuple(c), B * 0.52, B * 0.19, -4, 0.0, ALBEDO, 1.0, 0.5, rng, S,
                   uniao=False)
        cab = c + np.array([B * 0.5, -B * 0.11])
        _elipsoide(tela, tuple(c * 0.45 + cab * 0.55), B * 0.24, B * 0.165, -18, 2.0 * S, ALBEDO,
                   1.0, 0.4, rng, S)
        _elipsoide(tela, tuple(cab), B * 0.165, B * 0.145, -5, 4.0 * S, ALBEDO, 1.0, 0.35, rng, S)
        # bico: grosso, comprido e afinando (mesma forma da pena, sem barbas), com cerdas
        _pena(tela, cab + np.array([B * 0.29, B * 0.005]), B * 0.42, B * 0.12, 6, 40.0 * S, 1.0,
              rng, S, barba=0.0, alb=ALB_BICO, spec=0.4)
        for j in range(5):                                            # cerdas sobre o bico
            _pena(tela, cab + np.array([B * (0.13 + 0.02 * j), -B * (0.04 - 0.012 * j)]),
                  B * 0.11, B * 0.035, 12 + 5 * j, 48.0 * S, 1.2, rng, S, barba=0.5)

        _asa(tela, ombro, elev, B, S, False, rng, 30.0 * S)

        img = _iluminar(tela, S)
        # boca: risco escuro entre as metades do bico
        p0 = cab + np.array([B * 0.13, B * 0.025])
        p1 = cab + np.array([B * 0.42, B * 0.03])
        cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), (6, 6, 8), max(1, S),
                 cv2.LINE_AA)
        _olho(img, cab + np.array([B * 0.05, -B * 0.04]), B * 0.036, S, olho_vermelho)

        # borda macia, com pontas das penas levemente desfiadas
        alfa = cv2.GaussianBlur(tela.a, (0, 0), 0.6 * S)
        bgra = np.dstack([np.clip(img, 0, 255).astype(np.uint8),
                          np.clip(alfa * 255, 0, 255).astype(np.uint8)])
        saida.append(cv2.resize(bgra, (W // S, H // S), interpolation=cv2.INTER_AREA))
    # recorta a sobra vazia (a mesma caixa em todos os quadros, para o centro nao pular)
    uniao = np.max([q[..., 3] for q in saida], axis=0)
    ys, xs = np.nonzero(uniao > 0)
    cx, cy = (W // S) / 2, (H // S) / 2
    mx = int(max(cx - xs.min(), xs.max() + 1 - cx)) + 2
    my = int(max(cy - ys.min(), ys.max() + 1 - cy)) + 2
    x0, y0 = int(cx - mx), int(cy - my)
    return tuple(np.ascontiguousarray(q[max(0, y0):y0 + 2 * my, max(0, x0):x0 + 2 * mx])
                 for q in saida)


@lru_cache(maxsize=1)
def sprites_pena() -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """3 penas soltas realistas (cor BGR, alfa 0..1), ponta para a direita.

    Lamina assimetrica (um lado mais estreito), haste aparecendo na base e
    penugem fofa e rala perto da base.
    """
    S = 2
    saida = []
    for k, (comp, larg) in enumerate(((70, 22), (58, 19), (46, 17))):
        rng = np.random.default_rng(30 + k)
        W, H = (comp + 24) * S, (larg + 16) * S
        cx, cy = W / 2 + 6 * S, H / 2
        tela = _Tela(H, W)
        # dois meios-veus deslocados = assimetria (o de baixo mais largo)
        _pena(tela, (cx, cy + larg * 0.12 * S), comp * S, larg * 1.05 * S, 0, 0.0, 1.1, rng, S)
        _pena(tela, (cx + 2 * S, cy - larg * 0.1 * S), comp * 0.94 * S, larg * 0.75 * S, -2, 1.0,
              1.15, rng, S)
        img = _iluminar(tela, S)
        a = tela.a.copy()
        # haste (raque) clara saindo pela base
        x_base = cx - comp * S / 2
        cv2.line(img, (int(x_base - 9 * S), int(cy + S)), (int(cx + comp * S * 0.42), int(cy)),
                 (70, 66, 70), max(1, S), cv2.LINE_AA)
        cv2.line(a, (int(x_base - 9 * S), int(cy + S)), (int(x_base + 4 * S), int(cy + S)), 1.0,
                 max(1, S), cv2.LINE_AA)
        # penugem: fios finos e ralos perto da base
        for _ in range(26):
            x = x_base + rng.uniform(-2, 12) * S
            y = cy + rng.uniform(-0.4, 0.4) * larg * S
            dx, dy = rng.uniform(-4, 4) * S, rng.uniform(-6, 6) * S
            cv2.line(img, (int(x), int(y)), (int(x + dx), int(y + dy)), (48, 44, 48), 1, cv2.LINE_AA)
            cv2.line(a, (int(x), int(y)), (int(x + dx), int(y + dy)), 0.55, 1, cv2.LINE_AA)
        a = cv2.GaussianBlur(a, (0, 0), 0.5 * S)
        img = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (W // S, H // S),
                         interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, (W // S, H // S), interpolation=cv2.INTER_AREA)
        saida.append((img, a.astype(np.float32)))
    return tuple(saida)


def desenhar_pena(img, x, y, ang, comp, giro, tipo=0):
    """Pena caindo em ``(x, y)``: ``giro`` (rad) achata a largura, como se rodasse no ar."""
    cor, alf = sprites_pena()[tipo % 3]
    h, w = cor.shape[:2]
    esc = comp / w
    if esc < 0.05:
        return
    k = max(0.12, abs(math.cos(giro)))
    a = math.radians(ang)
    ca, sa = math.cos(a), math.sin(a)
    # A = Rotacao(ang) * Escala(esc, esc*k): achata no eixo transversal da propria pena
    A = np.array([[ca * esc, -sa * esc * k], [sa * esc, ca * esc * k]])
    lado = int(max(w, h) * esc) + 4
    centro_dst = np.array([lado / 2, lado / 2])
    t = centro_dst - A @ np.array([w / 2, h / 2])
    H, W = img.shape[:2]
    x0, y0 = int(x - lado / 2), int(y - lado / 2)
    ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + lado), min(H, y0 + lado)
    if ax1 <= ax0 or ay1 <= ay0:
        return
    M = np.hstack([A, (t - [ax0 - x0, ay0 - y0])[:, None]]).astype(np.float32)
    tam = (ax1 - ax0, ay1 - ay0)
    rgb = cv2.warpAffine(cor, M, tam, flags=cv2.INTER_LINEAR)
    al = cv2.warpAffine(alf, M, tam, flags=cv2.INTER_LINEAR)
    sub = img[ay0:ay1, ax0:ax1]
    sub[:] = cv2.blendLinear(sub, rgb, 1 - al, al)


@lru_cache(maxsize=2)
def _canais(olho_vermelho: bool = True):
    """Cor (BGR) e alfa separados e contiguos: girar e misturar sem copias por quadro."""
    q = quadros_corvo(olho_vermelho)
    cores = tuple(np.ascontiguousarray(x[..., :3]) for x in q)
    alfas = tuple(np.ascontiguousarray(x[..., 3]) for x in q)
    return cores, alfas, tuple(np.ascontiguousarray(c[:, ::-1]) for c in cores), \
        tuple(np.ascontiguousarray(a[:, ::-1]) for a in alfas)


class Corvo:
    """Um corvo saindo de ``origem`` e voando na direcao ``ang`` (graus, 0 = direita)."""

    def __init__(self, origem, tamanho: float, ang: float, velocidade: float, atraso: float,
                 rng: np.random.Generator):
        self.x, self.y = float(origem[0]), float(origem[1])
        self.tam = float(tamanho)                # comprimento do corpo na tela (px)
        a = math.radians(ang)
        self.vx, self.vy = math.cos(a) * velocidade, math.sin(a) * velocidade
        self.t = -float(atraso)                  # negativo = ainda nao saiu
        self.fase = rng.uniform(0, 1)
        self.freq = rng.uniform(5.5, 7.5)        # batidas por segundo
        self.balanco = rng.uniform(0, 6.28)
        self.fora = False
        # controle manual (corvo "pousado no ar" olhando para os lados)
        self.escala_fixa: float | None = None    # sobrepoe a escala de nascimento
        self.lado: int | None = None             # 1 = virado para a direita, -1 = esquerda

    @property
    def saiu(self) -> bool:
        return self.t >= 0

    def escala(self) -> float:
        """Nasce minusculo na boca e cresce (vindo na direcao da camera)."""
        k = min(1.0, max(0.0, self.t / 0.35))
        return 0.06 + 0.94 * (1 - (1 - k) ** 3)

    def passo(self, dt: float, origem=None, largura=1280, altura=720):
        self.t += dt
        if self.t < 0:
            if origem is not None:                # ainda dentro da boca: acompanha o rosto
                self.x, self.y = float(origem[0]), float(origem[1])
            return
        acel = min(1.0, self.t / 0.3)             # sai devagar e acelera
        self.x += self.vx * dt * acel
        self.y += (self.vy + 40 * math.sin(self.t * 4 + self.balanco)) * dt * acel
        self.vy -= 30 * dt                        # tende a subir
        m = self.tam * 1.5
        self.fora = (self.x < -m or self.x > largura + m or self.y < -m or self.y > altura + m)

    def desenhar(self, img: np.ndarray):
        if self.t < 0 or self.fora:
            return
        cores, alfas, cores_e, alfas_e = _canais()
        k = int((self.fase + self.t * self.freq) * QUADROS) % QUADROS
        esc = self.tam / BASE * (self.escala() if self.escala_fixa is None else self.escala_fixa)
        if esc < 0.02:
            return
        esquerda = self.vx < 0 if self.lado is None else self.lado < 0
        cor, alf = (cores_e[k], alfas_e[k]) if esquerda else (cores[k], alfas[k])
        h, w = cor.shape[:2]
        if self.lado is not None:
            ang = 0.0                             # parado no ar: corpo reto
        else:                                     # inclina na direcao do voo (max 35 graus)
            ang = math.degrees(math.atan2(self.vy, abs(self.vx) + 1e-6))
            ang = max(-35.0, min(35.0, ang)) * (1 if self.vx >= 0 else -1)
        # caixa justa do sprite girado (nada de quadrado gigante: menos pixels por corvo)
        ca, sa = abs(math.cos(math.radians(ang))), abs(math.sin(math.radians(ang)))
        lw = int((w * ca + h * sa) * esc) + 4
        lh = int((w * sa + h * ca) * esc) + 4
        M = cv2.getRotationMatrix2D((w / 2, h / 2), -ang, esc)
        M[0, 2] += lw / 2 - w / 2
        M[1, 2] += lh / 2 - h / 2
        H, W = img.shape[:2]
        x0, y0 = int(self.x - lw / 2), int(self.y - lh / 2)
        ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + lw), min(H, y0 + lh)
        if ax1 <= ax0 or ay1 <= ay0:
            return
        # gira ja recortado na parte visivel da tela
        M[0, 2] -= ax0 - x0
        M[1, 2] -= ay0 - y0
        tam = (ax1 - ax0, ay1 - ay0)
        rgb = cv2.warpAffine(cor, M, tam, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        a = cv2.warpAffine(alf, M, tam, flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT).astype(np.float32) * (1 / 255)
        sub = img[ay0:ay1, ax0:ax1]
        sub[:] = cv2.blendLinear(sub, rgb, 1 - a, a)


# ------------------------------------------------------------------ corvo principal (pousado)
@lru_cache(maxsize=1)
def sprite_pousado():
    """Corvo principal (o que sai da boca): ``(cor BGR, alfa 0..1, info)``.

    Se existir ``assets/corvo/pousado.png`` (imagem trazida pelo usuario), usa ela: o fundo
    claro (branco ou quadriculado) e recortado, o corvo e virado para a direita e ganha o
    olho Sharingan. Sem o arquivo, usa o corvo desenhado por codigo com as asas fechadas.
    ``info``: ``centro`` (meio do corpo), ``ponta`` (ponta do bico) e ``pes`` (base), em px
    do sprite.
    """
    from .caminhos import recurso
    arq = recurso("assets", "corvo", "pousado.png")
    if arq.exists():
        img = cv2.imread(str(arq), cv2.IMREAD_UNCHANGED)
        if img is not None:
            return _preparar_imagem_corvo(img)
    # sem imagem: quadro do ciclo com as asas mais fechadas
    cores, alfas, _, _ = _canais()
    k = int(np.argmin([int((a > 40).any(1).sum()) for a in alfas]))
    alfa = alfas[k].astype(np.float32) / 255
    ys, xs = np.nonzero(alfa > 0.3)
    info = {"centro": (float(xs.mean()), float(ys.mean())),
            "ponta": (float(xs.max()), float(ys[xs == xs.max()].mean())),
            "pes": (float(xs.mean()), float(ys.max()))}
    return cores[k], alfa, info


def _preparar_imagem_corvo(img: np.ndarray):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4 and img[..., 3].min() < 250:
        cor, alfa = img[..., :3].copy(), img[..., 3].astype(np.float32) / 255
    else:
        cor = img[..., :3].copy()
        alfa = _recortar_fundo_claro(cor)
    ys, xs = np.nonzero(alfa > 0.5)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = 4
    cor = cv2.copyMakeBorder(cor[y0:y1, x0:x1], m, m, m, m, cv2.BORDER_REPLICATE)
    alfa = cv2.copyMakeBorder(alfa[y0:y1, x0:x1], m, m, m, m, cv2.BORDER_CONSTANT, value=0)
    # resolucao de trabalho: ~420 px de altura (sobra para o corvo grande na tela)
    esc = 420 / cor.shape[0]
    cor = cv2.resize(cor, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA if esc < 1
                     else cv2.INTER_CUBIC)
    alfa = cv2.resize(alfa, (cor.shape[1], cor.shape[0]), interpolation=cv2.INTER_LINEAR)
    cabeca = _achar_cabeca(alfa)
    if cabeca["virado"] < 0:                       # padroniza: bico para a direita
        cor, alfa = np.ascontiguousarray(cor[:, ::-1]), np.ascontiguousarray(alfa[:, ::-1])
        cabeca = _achar_cabeca(alfa)
    h, w = alfa.shape
    ox, oy, r_olho = _achar_olho(cor, alfa, cabeca)
    _olho(cor, (ox, oy), r_olho, 1, True)
    ys, xs = np.nonzero(alfa > 0.5)
    info = {"centro": (float(xs.mean()), float(ys.mean())), "ponta": cabeca["ponta"],
            "pes": (float(xs[ys > ys.max() - 6].mean()), float(ys.max()))}
    return np.ascontiguousarray(cor), np.ascontiguousarray(alfa.astype(np.float32)), info


def _recortar_fundo_claro(cor: np.ndarray) -> np.ndarray:
    """Alfa 0..1: tudo que e claro e pouco colorido E encosta na borda vira fundo."""
    hsv = cv2.cvtColor(cor, cv2.COLOR_BGR2HSV)
    claro = ((hsv[..., 2] > 150) & (hsv[..., 1] < 40)).astype(np.uint8)
    n, rot = cv2.connectedComponents(claro, connectivity=4)
    borda = np.unique(np.concatenate([rot[0], rot[-1], rot[:, 0], rot[:, -1]]))
    fundo = np.isin(rot, borda[borda > 0])
    alfa = (~fundo).astype(np.float32)
    alfa = cv2.erode(alfa, np.ones((3, 3), np.uint8))       # tira o halo claro da borda
    return cv2.GaussianBlur(alfa, (0, 0), 0.8)


def _achar_cabeca(alfa: np.ndarray) -> dict:
    """Cabeca = faixa de cima do corvo. O bico e o lado que se estica mais longe dela."""
    ys, xs = np.nonzero(alfa > 0.5)
    topo, base = ys.min(), ys.max()
    altura = base - topo
    faixa = ys < topo + altura * 0.22
    hx, hy = xs[faixa], ys[faixa]
    cx = float(np.median(hx))
    esq, dir_ = cx - hx.min(), hx.max() - cx
    virado = 1 if dir_ >= esq else -1
    px = hx.max() if virado > 0 else hx.min()
    py = float(hy[hx == px].mean())
    return {"virado": virado, "ponta": (float(px), py), "centro": (cx, float(hy.mean())),
            "altura": float(altura), "topo": float(topo)}


def _achar_olho(cor, alfa, cabeca) -> tuple[float, float, float]:
    """Olho ``(x, y, raio)``: o miolo da cabeca e o ponto mais grosso da faixa de cima
    (o bico e fino); o olho e o ponto mais claro um pouco a frente e acima dele."""
    h, w = alfa.shape
    faixa = (alfa > 0.5).astype(np.uint8)
    faixa[int(cabeca["topo"] + cabeca["altura"] * 0.3):] = 0
    dist = cv2.distanceTransform(faixa, cv2.DIST_L2, 5)
    hy, hx = np.unravel_index(int(np.argmax(dist)), dist.shape)
    R = float(dist[hy, hx])
    px, py = cabeca["ponta"]
    d = np.array([px - hx, py - hy], np.float32)
    d /= np.linalg.norm(d) + 1e-6
    gx, gy = hx + d[0] * R * 0.4, hy + d[1] * R * 0.4 - R * 0.15
    r = R * 0.45
    lum = cv2.GaussianBlur(cv2.cvtColor(cor, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    y0, y1 = int(max(0, gy - r)), int(min(h, gy + r))
    x0, x1 = int(max(0, gx - r)), int(min(w, gx + r))
    janela = lum[y0:y1, x0:x1] * (dist[y0:y1, x0:x1] > R * 0.45)
    if janela.size and janela.max() > 0:
        yy, xx = np.unravel_index(int(np.argmax(janela)), janela.shape)
        gx, gy = float(x0 + xx), float(y0 + yy)
    return gx, gy, R * 0.26


def colar(img, cor, alfa, ancora, pos, ang=0.0, esc=1.0, espelhar=False):
    """Cola o sprite com o ponto ``ancora`` (px do sprite) em ``pos`` (px da tela),
    girado ``ang`` graus (sentido da tela: positivo = horario) e escalado. So mexe na
    parte visivel."""
    h, w = alfa.shape
    ax, ay = ancora
    a = math.radians(ang)
    ca, sa = math.cos(a) * esc, math.sin(a) * esc
    sx = -1.0 if espelhar else 1.0
    A = np.array([[ca * sx, -sa], [sa * sx, ca]], np.float64)
    t = np.array(pos, np.float64) - A @ np.array([ax, ay])
    cantos = A @ np.array([[0, w, 0, w], [0, 0, h, h]], np.float64) + t[:, None]
    H, W = img.shape[:2]
    x0, y0 = max(0, int(cantos[0].min()) - 1), max(0, int(cantos[1].min()) - 1)
    x1, y1 = min(W, int(cantos[0].max()) + 2), min(H, int(cantos[1].max()) + 2)
    if x1 <= x0 or y1 <= y0:
        return
    M = np.hstack([A, (t - [x0, y0])[:, None]]).astype(np.float32)
    tam = (x1 - x0, y1 - y0)
    rgb = cv2.warpAffine(cor, M, tam, flags=cv2.INTER_LINEAR)
    al = cv2.warpAffine(alfa, M, tam, flags=cv2.INTER_LINEAR)
    sub = img[y0:y1, x0:x1]
    sub[:] = cv2.blendLinear(sub, rgb, 1 - al, al)
