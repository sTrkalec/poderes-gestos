"""Fumaca realista com simulacao de fluido 2D ("stable fluids", Jos Stam, 1999).

Por que nao particulas: fumaca de verdade e um fluido. Ela e empurrada pelo
proprio movimento, forma redemoinhos, sobe porque esta quente e fica mais
escura por dentro porque faz sombra em si mesma. Particulas borradas viram
"algodao". Aqui simulamos isso numa grade pequena, o que cabe no CPU:

1. ``injetar``: coloca densidade, calor e velocidade numa regiao (a bomba).
2. Forcas: empuxo (calor sobe, densidade pesa) e *confinamento de vorticidade*,
   que realimenta os redemoinhos pequenos que a grade grossa apagaria.
3. Adveccao semi-Lagrangiana: cada celula "pergunta" de onde veio o fluido
   (``cv2.remap``, rapido e estavel).
4. Projecao: remove a divergencia da velocidade (Jacobi), o que da o aspecto
   de fluido incompressivel, com volutas.
5. Render: densidade em resolucao 2x a da velocidade, opacidade de
   Beer-Lambert (``1 - exp(-k*d)``) e sombra propria vinda de cima.
"""
from __future__ import annotations

import cv2
import numpy as np

RESOLUCAO = {"alta": 200, "baixa": 128}   # colunas da grade de velocidade


def _bordas(a: np.ndarray) -> np.ndarray:
    return cv2.copyMakeBorder(a, 1, 1, 1, 1, cv2.BORDER_REPLICATE)


def _ruido_fractal(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Ruido suave em varias escalas (0..1), usado como detalhe da fumaca."""
    total = np.zeros((h, w), np.float32)
    amp, soma = 1.0, 0.0
    for div in (5, 10, 20):
        base = rng.random((max(2, h // div * 2), max(2, w // div * 2))).astype(np.float32)
        total += cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC) * amp
        soma += amp
        amp *= 0.55
    return np.clip(total / soma, 0, 1)


class Fumaca:
    def __init__(self, largura: int, altura: int, qualidade: str = "alta"):
        self.rng = np.random.default_rng()
        self.configurar(largura, altura, qualidade)
        # parametros visuais/fisicos (ajustaveis por poder)
        self.empuxo = 18.0          # quanto o calor sobe (celulas/s^2)
        self.peso = 2.0             # quanto a densidade pesa
        self.vorticidade = 5.0      # forca dos redemoinhos
        self.dissipa_dens = 0.28    # fracao da densidade que some por segundo
        self.dissipa_calor = 0.9
        self.dissipa_vel = 0.35
        self.cor = np.array([236, 234, 232], np.float32)    # BGR: parte iluminada
        self.cor_sombra = np.array([62, 64, 72], np.float32)  # miolo na sombra
        self.opacidade = 1.6
        self.sombra = 0.045           # quanto a fumaca escurece o que esta embaixo

    COR_PADRAO = ((236, 234, 232), (62, 64, 72))

    def tingir(self, cor=None, sombra=None):
        """Muda a cor da fumaca (BGR). Sem argumentos, volta a fumaca branca padrao."""
        self.cor = np.array(cor if cor is not None else self.COR_PADRAO[0], np.float32)
        self.cor_sombra = np.array(sombra if sombra is not None else self.COR_PADRAO[1], np.float32)

    def configurar(self, largura: int, altura: int, qualidade: str):
        self.W, self.H = largura, altura
        gw = RESOLUCAO.get(qualidade, RESOLUCAO["alta"])
        gh = max(8, int(round(gw * altura / largura)))
        self.gw, self.gh = gw, gh
        self.cel = largura / gw                  # pixels por celula
        z = lambda a, b: np.zeros((a, b), np.float32)
        self.u, self.v, self.calor = z(gh, gw), z(gh, gw), z(gh, gw)
        self.dw, self.dh = gw * 2, gh * 2        # densidade em resolucao dobrada
        self.dens = z(self.dh, self.dw)
        self.p = z(gh, gw)
        self._gx, self._gy = np.meshgrid(np.arange(gw, dtype=np.float32),
                                         np.arange(gh, dtype=np.float32))
        self._dx, self._dy = np.meshgrid(np.arange(self.dw, dtype=np.float32),
                                         np.arange(self.dh, dtype=np.float32))
        # turbulencia pre-calculada (evita gerar e borrar ruido no quadro da explosao)
        t = self.rng.normal(0, 1, (gh * 2, gw * 2, 2)).astype(np.float32)
        t = cv2.GaussianBlur(t, (0, 0), 1.5)
        self._turb = (t / (t.std() + 1e-6)).transpose(2, 0, 1).copy()
        self._fila: list[tuple] = []
        self.detalhe = _ruido_fractal(self.dh, self.dw, self.rng)
        # textura de detalhe que viaja com o fluxo (vira fiapos e volutas)
        self.det = self.detalhe.copy()
        self._det_base = [_ruido_fractal(self.dh, self.dw, self.rng) for _ in range(2)]
        self.ativa = False

    def limpar(self):
        for a in (self.u, self.v, self.calor, self.dens, self.p):
            a[:] = 0
        self._fila = []
        self.ativa = False

    def explosao(self, x: float, y: float, raio: float, forca: float = 1.0):
        """Bomba: varios 'puffs' irregulares saindo do centro.

        Os puffs entram numa fila e saem ~4 por quadro: espalha o custo (sem
        engasgo no quadro do disparo) e a nuvem cresce em ondas, como de verdade.
        """
        r = self.rng
        self.ativa = True
        for _ in range(10):
            a = r.uniform(0, 2 * np.pi)
            dist = r.uniform(0, raio * 0.6)
            px, py = x + np.cos(a) * dist, y + np.sin(a) * dist * 0.8
            self._fila.append((px, py, raio * r.uniform(0.25, 0.45), 0.55 * forca,
                               (np.cos(a) * 260 * forca, np.sin(a) * 180 * forca - 60),
                               220 * forca))

    # ------------------------------------------------------------ fontes
    def injetar(self, x: float, y: float, raio: float, densidade: float = 1.0,
                vel=(0.0, 0.0), radial: float = 0.0, calor: float = 1.0,
                turbulencia: float = 0.0):
        """Joga fumaca num circulo (coordenadas e raio em pixels da tela).

        ``vel`` e ``radial`` em pixels/s; ``radial`` empurra para fora do centro.
        ``turbulencia`` sacode a velocidade com ruido (deixa a nuvem irregular).
        """
        self.ativa = True
        c = self.cel
        gx, gy, gr = x / c, y / c, max(1.0, raio / c)
        x0, x1 = int(max(0, gx - 2 * gr)), int(min(self.gw, gx + 2 * gr + 1))
        y0, y1 = int(max(0, gy - 2 * gr)), int(min(self.gh, gy + 2 * gr + 1))
        if x1 > x0 and y1 > y0:
            dx = self._gx[y0:y1, x0:x1] - gx
            dy = self._gy[y0:y1, x0:x1] - gy
            r2 = dx * dx + dy * dy
            g = np.exp(-r2 / (gr * gr))
            dist = np.sqrt(r2) + 1e-3
            self.calor[y0:y1, x0:x1] += g * calor
            self.u[y0:y1, x0:x1] += g * (vel[0] / c + radial / c * dx / dist)
            self.v[y0:y1, x0:x1] += g * (vel[1] / c + radial / c * dy / dist)
            if turbulencia:
                hh, ww = y1 - y0, x1 - x0
                oy = int(self.rng.integers(0, self._turb.shape[1] - hh + 1))
                ox = int(self.rng.integers(0, self._turb.shape[2] - ww + 1))
                n = self._turb[:, oy:oy + hh, ox:ox + ww] * (turbulencia / c)
                self.u[y0:y1, x0:x1] += g * n[0]
                self.v[y0:y1, x0:x1] += g * n[1]
        # densidade na grade dobrada, com detalhe de ruido (bordas irregulares)
        gx2, gy2, gr2 = gx * 2, gy * 2, gr * 2
        x0, x1 = int(max(0, gx2 - 3 * gr2)), int(min(self.dw, gx2 + 3 * gr2 + 1))
        y0, y1 = int(max(0, gy2 - 3 * gr2)), int(min(self.dh, gy2 + 3 * gr2 + 1))
        if x1 > x0 and y1 > y0:
            dx = self._dx[y0:y1, x0:x1] - gx2
            dy = self._dy[y0:y1, x0:x1] - gy2
            g = np.exp(-(dx * dx + dy * dy) / (gr2 * gr2))
            self.dens[y0:y1, x0:x1] += g * densidade

    def empurrar(self, x: float, y: float, raio: float, vx: float, vy: float,
                 radial: float = 0.0):
        """Aplica forca no fluido sem criar fumaca (ex.: mao passando).

        ``vx``/``vy``/``radial`` em pixels/s. So tem efeito se ha fumaca na tela.
        """
        if not self.ativa:
            return
        c = self.cel
        gx, gy, gr = x / c, y / c, max(1.0, raio / c)
        x0, x1 = int(max(0, gx - 2 * gr)), int(min(self.gw, gx + 2 * gr + 1))
        y0, y1 = int(max(0, gy - 2 * gr)), int(min(self.gh, gy + 2 * gr + 1))
        if x1 <= x0 or y1 <= y0:
            return
        dx = self._gx[y0:y1, x0:x1] - gx
        dy = self._gy[y0:y1, x0:x1] - gy
        r2 = dx * dx + dy * dy
        g = np.exp(-r2 / (gr * gr)) * 0.35        # mistura parcial: a mao "arrasta" o ar
        dist = np.sqrt(r2) + 1e-3
        alvo_u = vx / c + radial / c * dx / dist
        alvo_v = vy / c + radial / c * dy / dist
        self.u[y0:y1, x0:x1] += (alvo_u - self.u[y0:y1, x0:x1]) * g
        self.v[y0:y1, x0:x1] += (alvo_v - self.v[y0:y1, x0:x1]) * g

    # ------------------------------------------------------------ simulacao
    def _adveccao(self, campo, u, v, dt, gx, gy, borda):
        mx = gx - u * dt
        my = gy - v * dt
        return cv2.remap(campo, mx, my, cv2.INTER_LINEAR, borderMode=borda, borderValue=0)

    def passo(self, dt: float):
        if not self.ativa:
            return
        for px, py, rr, dens, vel, rad in self._fila[:4]:
            self.injetar(px, py, rr, densidade=dens, vel=vel, radial=rad, calor=0.8,
                         turbulencia=900)
        del self._fila[:4]
        dt = float(min(dt, 1 / 20))
        u, v = self.u, self.v
        dens_g = cv2.resize(self.dens, (self.gw, self.gh), interpolation=cv2.INTER_AREA)
        # empuxo: calor sobe (y negativo), fumaca densa pesa
        v += (-self.empuxo * self.calor + self.peso * dens_g) * dt
        # confinamento de vorticidade
        if self.vorticidade:
            up, vp = _bordas(u), _bordas(v)
            w = (vp[1:-1, 2:] - vp[1:-1, :-2]) * 0.5 - (up[2:, 1:-1] - up[:-2, 1:-1]) * 0.5
            aw = _bordas(np.abs(w))
            nx = (aw[1:-1, 2:] - aw[1:-1, :-2]) * 0.5
            ny = (aw[2:, 1:-1] - aw[:-2, 1:-1]) * 0.5
            norma = np.sqrt(nx * nx + ny * ny) + 1e-5
            nx /= norma
            ny /= norma
            u += self.vorticidade * ny * w * dt
            v -= self.vorticidade * nx * w * dt
        # adveccao da velocidade e do calor
        u2 = self._adveccao(u, u, v, dt, self._gx, self._gy, cv2.BORDER_REPLICATE)
        v2 = self._adveccao(v, u, v, dt, self._gx, self._gy, cv2.BORDER_REPLICATE)
        self.calor = self._adveccao(self.calor, u, v, dt, self._gx, self._gy, cv2.BORDER_CONSTANT)
        u, v = u2, v2
        # projecao (deixa o fluxo sem divergencia)
        up, vp = _bordas(u), _bordas(v)
        div = (up[1:-1, 2:] - up[1:-1, :-2] + vp[2:, 1:-1] - vp[:-2, 1:-1]) * 0.5
        p = self.p * 0.9                       # reaproveita a pressao anterior (converge mais rapido)
        k = np.array([[0, .25, 0], [.25, 0, .25], [0, .25, 0]], np.float32)
        for _ in range(16):
            p = cv2.filter2D(p, -1, k, borderType=cv2.BORDER_REPLICATE) - div * 0.25
        self.p = p
        pp = _bordas(p)
        u -= (pp[1:-1, 2:] - pp[1:-1, :-2]) * 0.5
        v -= (pp[2:, 1:-1] - pp[:-2, 1:-1]) * 0.5
        # densidade em resolucao dobrada, com a velocidade ampliada
        U = cv2.resize(u, (self.dw, self.dh)) * 2
        V = cv2.resize(v, (self.dw, self.dh)) * 2
        self.dens = self._adveccao(self.dens, U, V, dt, self._dx, self._dy, cv2.BORDER_CONSTANT)
        self.det = self._adveccao(self.det, U, V, dt, self._dx, self._dy, cv2.BORDER_REFLECT)
        # o detalhe esticado demais vai sendo renovado devagar por ruido novo
        self._t_det = getattr(self, "_t_det", 0.0) + dt
        fase = 0.5 + 0.5 * np.sin(self._t_det * 0.7)
        alvo = self._det_base[0] * fase + self._det_base[1] * (1 - fase)
        self.det += (alvo - self.det) * min(1.0, 0.25 * dt)
        # dissipacao
        self.dens *= (1 - self.dissipa_dens) ** dt
        self.calor *= (1 - self.dissipa_calor) ** dt
        f = (1 - self.dissipa_vel) ** dt
        self.u, self.v = u * f, v * f
        if not self._fila and float(self.dens.max(initial=0)) < 0.01:
            self.limpar()

    # ------------------------------------------------------------ desenho
    def desenhar(self, img: np.ndarray):
        if not self.ativa:
            return
        d = self.dens
        ys, xs = np.nonzero(d > 0.01)
        if len(xs) == 0:
            return
        H, W = img.shape[:2]
        e = W / self.dw
        x0, x1 = max(0, xs.min() - 2), min(self.dw, xs.max() + 3)
        y0, y1 = max(0, ys.min() - 2), min(self.dh, ys.max() + 3)
        # densidade com detalhe (fiapos que viajam com o fluxo)
        dd = d * (0.5 + 1.0 * self.det)
        # sombra propria: luz vem de cima, cada celula atravessada escurece
        prof = np.cumsum(dd, axis=0) * self.sombra
        sombra = np.exp(-prof)
        # relevo: normal a partir do gradiente da densidade borrada (luz do alto a esquerda)
        db = cv2.GaussianBlur(dd, (0, 0), 2.4)
        gx = cv2.Sobel(db, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(db, cv2.CV_32F, 0, 1, ksize=3)
        nz = 0.6
        n = np.sqrt(gx * gx + gy * gy + nz * nz)
        lamb = np.clip((gx * 0.45 + gy * 0.75 + nz * 0.5) / n, 0, 1)
        luz = 0.30 + 0.70 * (0.35 + 0.65 * lamb) * (0.25 + 0.75 * sombra)
        sub_d = dd[y0:y1, x0:x1]
        sub_l = luz[y0:y1, x0:x1]
        X0, Y0, X1, Y1 = int(x0 * e), int(y0 * e), min(W, int(x1 * e)), min(H, int(y1 * e))
        if X1 <= X0 or Y1 <= Y0:
            return
        tam = (X1 - X0, Y1 - Y0)
        alfa = 1 - np.exp(-self.opacidade * cv2.resize(sub_d, tam, interpolation=cv2.INTER_CUBIC))
        np.clip(alfa, 0, 1, out=alfa)
        luz_g = cv2.resize(sub_l, tam, interpolation=cv2.INTER_CUBIC)[..., None]
        cor = self.cor_sombra + (self.cor - self.cor_sombra) * np.clip(luz_g, 0, 1.2)
        sub = img[Y0:Y1, X0:X1]
        cor_u8 = np.clip(cor, 0, 255).astype(np.uint8)
        sub[:] = cv2.blendLinear(sub, cor_u8, (1 - alfa).astype(np.float32),
                                 alfa.astype(np.float32))

    def cobertura(self, x: float, y: float) -> float:
        """Opacidade da fumaca num ponto da tela (0..1)."""
        gx, gy = int(x / self.W * self.dw), int(y / self.H * self.dh)
        if 0 <= gx < self.dw and 0 <= gy < self.dh:
            return float(1 - np.exp(-self.opacidade * self.dens[gy, gx]))
        return 0.0
