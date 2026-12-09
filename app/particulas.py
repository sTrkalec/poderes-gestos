"""Sistema de particulas reutilizavel (fumaca, fogo, faiscas, brilho) e raios.

Ideia de desempenho:
- Todas as particulas de um estilo ficam em arrays numpy (posicao, velocidade,
  vida...), entao a fisica e vetorizada.
- O desenho e feito numa camada reduzida (1/2 ou 1/4 da tela), borrada e
  ampliada. O borrao da o aspecto macio/brilhante quase de graca.

Estilos:
- ``"fumaca"``: mistura por alfa (cobre a imagem), particulas crescem.
- ``"aditivo"``: soma luz (fogo, faiscas, brilho, energia).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

CAMPOS = ("x", "y", "vx", "vy", "vida", "vida_max", "tam", "cresce", "r", "g", "b",
          "atrito", "gravidade", "brilho")


@dataclass
class Qualidade:
    escala_camada: float = 0.5
    max_particulas: int = 3000
    fator_emissao: float = 1.0


QUALIDADES = {
    "alta": Qualidade(0.5, 3500, 1.0),
    "baixa": Qualidade(0.25, 1200, 0.45),
}


class _Pool:
    def __init__(self, capacidade: int):
        self.cap = capacidade
        self.n = 0
        self.d = {c: np.zeros(capacidade, dtype=np.float32) for c in CAMPOS}

    def adicionar(self, valores: dict[str, np.ndarray]):
        k = len(valores["x"])
        livre = self.cap - self.n
        if k > livre:                          # sem espaco: descarta as mais velhas
            self._remover(np.arange(min(self.n, k - livre)))
            livre = self.cap - self.n
            k = min(k, livre)
        for c in CAMPOS:
            self.d[c][self.n:self.n + k] = valores[c][:k]
        self.n += k

    def _remover(self, idx: np.ndarray):
        manter = np.ones(self.n, dtype=bool)
        manter[idx] = False
        m = int(manter.sum())
        for c in CAMPOS:
            self.d[c][:m] = self.d[c][:self.n][manter]
        self.n = m

    def passo(self, dt: float):
        if self.n == 0:
            return
        d, n = self.d, self.n
        atr = np.power(np.clip(d["atrito"][:n], 0.0, 1.0), dt * 60.0)
        d["vx"][:n] *= atr
        d["vy"][:n] = d["vy"][:n] * atr + d["gravidade"][:n] * dt
        d["x"][:n] += d["vx"][:n] * dt
        d["y"][:n] += d["vy"][:n] * dt
        d["tam"][:n] += d["cresce"][:n] * dt
        d["vida"][:n] -= dt
        mortos = np.nonzero(d["vida"][:n] <= 0)[0]
        if len(mortos):
            self._remover(mortos)


class Particulas:
    def __init__(self, qualidade: str = "alta"):
        self.definir_qualidade(qualidade)
        self.rng = np.random.default_rng()

    def definir_qualidade(self, nome: str):
        self.q = QUALIDADES.get(nome, QUALIDADES["alta"])
        self.pools = {"fumaca": _Pool(self.q.max_particulas // 3),
                      "aditivo": _Pool(self.q.max_particulas)}

    @property
    def total(self) -> int:
        return sum(p.n for p in self.pools.values())

    def limpar(self):
        for p in self.pools.values():
            p.n = 0

    # ------------------------------------------------------------ emissao
    def emitir(self, estilo: str, n: int, pos, vel=(0, 0), espalhar_pos: float = 0.0,
               espalhar_vel: float = 0.0, vida=(0.5, 1.0), tam=(4, 8), cresce: float = 0.0,
               cor=(255, 255, 255), variacao_cor: float = 0.0, atrito: float = 0.98,
               gravidade: float = 0.0, brilho: float = 1.0, angulo_aleatorio: bool = False):
        """Cria ``n`` particulas.

        ``pos``/``vel`` podem ser um ponto (x, y) ou arrays (n, 2) por particula.
        ``vida`` e ``tam`` sao intervalos (min, max). ``cor`` em BGR.
        ``angulo_aleatorio``: velocidade com modulo ``espalhar_vel`` em direcao aleatoria.
        """
        n = int(max(0, round(n * self.q.fator_emissao)))
        if n == 0:
            return
        r = self.rng
        pos = np.broadcast_to(np.asarray(pos, dtype=np.float32), (n, 2))
        vel = np.broadcast_to(np.asarray(vel, dtype=np.float32), (n, 2))
        if espalhar_pos:
            ang = r.uniform(0, 2 * math.pi, n)
            rad = espalhar_pos * np.sqrt(r.uniform(0, 1, n))
            pos = pos + np.stack([np.cos(ang) * rad, np.sin(ang) * rad], 1)
        if angulo_aleatorio:
            ang = r.uniform(0, 2 * math.pi, n)
            mod = r.uniform(0.3, 1.0, n) * espalhar_vel
            vel = vel + np.stack([np.cos(ang) * mod, np.sin(ang) * mod], 1)
        elif espalhar_vel:
            vel = vel + r.normal(0, espalhar_vel, (n, 2))
        vmin, vmax = vida
        cor = np.asarray(cor, dtype=np.float32)
        var = 1.0 + r.uniform(-variacao_cor, variacao_cor, n) if variacao_cor else np.ones(n)
        v = r.uniform(vmin, vmax, n)
        valores = {
            "x": pos[:, 0], "y": pos[:, 1], "vx": vel[:, 0], "vy": vel[:, 1],
            "vida": v, "vida_max": v, "tam": r.uniform(tam[0], tam[1], n),
            "cresce": np.full(n, cresce), "b": np.clip(cor[0] * var, 0, 255),
            "g": np.clip(cor[1] * var, 0, 255), "r": np.clip(cor[2] * var, 0, 255),
            "atrito": np.full(n, atrito), "gravidade": np.full(n, gravidade),
            "brilho": np.full(n, brilho),
        }
        self.pools[estilo].adicionar({k: np.asarray(val, dtype=np.float32)
                                      for k, val in valores.items()})

    def passo(self, dt: float):
        for p in self.pools.values():
            p.passo(dt)

    # ------------------------------------------------------------ desenho
    def desenhar(self, img: np.ndarray):
        h, w = img.shape[:2]
        s = self.q.escala_camada
        cw, ch = max(1, int(w * s)), max(1, int(h * s))
        fum = self.pools["fumaca"]
        if fum.n:
            self._desenhar_fumaca(img, fum, s, cw, ch)
        adi = self.pools["aditivo"]
        if adi.n:
            camada = np.zeros((ch, cw, 3), np.float32)
            self._pintar(camada, adi, s, alfa_por_vida=True)
            nitido = camada
            borrado = cv2.GaussianBlur(camada, (0, 0), max(1.0, 6 * s))
            camada = nitido + borrado * 1.6
            camada = cv2.resize(camada, (w, h), interpolation=cv2.INTER_LINEAR)
            np.clip(camada, 0, 255, out=camada)
            cv2.add(img, camada.astype(np.uint8), dst=img)

    def _pintar(self, camada, pool: _Pool, s: float, alfa_por_vida: bool):
        d, n = pool.d, pool.n
        frac = np.clip(d["vida"][:n] / np.maximum(d["vida_max"][:n], 1e-3), 0, 1)
        a = frac * d["brilho"][:n] if alfa_por_vida else frac
        xs = (d["x"][:n] * s).astype(np.int32)
        ys = (d["y"][:n] * s).astype(np.int32)
        rs = np.maximum(1, (d["tam"][:n] * s)).astype(np.int32)
        cb, cg, cr = d["b"][:n] * a, d["g"][:n] * a, d["r"][:n] * a
        for i in range(n):
            cv2.circle(camada, (int(xs[i]), int(ys[i])), int(rs[i]),
                       (float(cb[i]), float(cg[i]), float(cr[i])), -1, cv2.LINE_8)

    def _desenhar_fumaca(self, img, pool: _Pool, s, cw, ch):
        d, n = pool.d, pool.n
        frac = np.clip(d["vida"][:n] / np.maximum(d["vida_max"][:n], 1e-3), 0, 1)
        # aparece rapido no comeco e some suavemente no fim
        a = np.minimum(1.0, (1 - frac) * 8.0) * np.power(frac, 0.6) * d["brilho"][:n]
        xs = d["x"][:n] * s
        ys = d["y"][:n] * s
        rs = np.maximum(1, d["tam"][:n] * s)
        # so processa o retangulo que contem a fumaca (+ margem do borrao)
        k = max(1.0, 7 * s)
        mg = 3 * k
        bx0 = int(max(0, np.min(xs - rs) - mg)); by0 = int(max(0, np.min(ys - rs) - mg))
        bx1 = int(min(cw, np.max(xs + rs) + mg)); by1 = int(min(ch, np.max(ys + rs) + mg))
        if bx1 <= bx0 or by1 <= by0:
            return
        dens = np.zeros((by1 - by0, bx1 - bx0), np.float32)
        cor = np.zeros((by1 - by0, bx1 - bx0, 3), np.float32)   # cor pre-multiplicada pelo alfa
        ordem = np.argsort(-d["vida"][:n])
        for i in ordem:
            c = (int(xs[i]) - bx0, int(ys[i]) - by0)
            ai = float(a[i])
            cv2.circle(dens, c, int(rs[i]), ai, -1)
            cv2.circle(cor, c, int(rs[i]), (float(d["b"][i]) * ai, float(d["g"][i]) * ai,
                                            float(d["r"][i]) * ai), -1)
        dens = cv2.GaussianBlur(dens, (0, 0), k)
        cor = cv2.GaussianBlur(cor, (0, 0), k)
        h, w = img.shape[:2]
        X0, Y0 = int(bx0 / s), int(by0 / s)
        X1, Y1 = min(w, int(bx1 / s)), min(h, int(by1 / s))
        if X1 <= X0 or Y1 <= Y0:
            return
        dens = cv2.resize(dens, (X1 - X0, Y1 - Y0))
        cor = cv2.resize(cor, (X1 - X0, Y1 - Y0))
        np.clip(dens, 0, 1, out=dens)
        sub = img[Y0:Y1, X0:X1]
        # img*(1-dens) + cor (cor ja pre-multiplicada: sem borda escura)
        base = cv2.blendLinear(sub, np.zeros_like(sub), 1.0 - dens, dens)
        cv2.add(base, np.clip(cor, 0, 255).astype(np.uint8), dst=sub)


# ------------------------------------------------------------------ raios
def caminho_raio(p0, p1, rng: np.random.Generator, rugosidade: float = 0.25,
                 niveis: int = 5) -> np.ndarray:
    """Polilinha zigue-zague entre p0 e p1 (deslocamento do ponto medio)."""
    pts = [np.asarray(p0, np.float32), np.asarray(p1, np.float32)]
    desloc = float(np.linalg.norm(pts[1] - pts[0])) * rugosidade
    for _ in range(niveis):
        novos = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            meio = (a + b) / 2
            dirv = b - a
            normal = np.array([-dirv[1], dirv[0]], np.float32)
            normal /= np.linalg.norm(normal) + 1e-6
            novos += [meio + normal * rng.uniform(-desloc, desloc), b]
        pts = novos
        desloc *= 0.55
    return np.array(pts, np.float32)


def desenhar_raio(img: np.ndarray, pts: np.ndarray, cor=(255, 200, 120), espessura: int = 2,
                  brilho: float = 1.0):
    """Desenha um raio com halo (aditivo) direto na imagem."""
    if len(pts) < 2:
        return
    x0, y0 = np.floor(pts.min(axis=0)).astype(int) - 20
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + 20
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return
    camada = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    p = (pts - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)
    halo = tuple(int(c * 0.6 * brilho) for c in cor)
    cv2.polylines(camada, [p], False, halo, espessura * 4, cv2.LINE_AA)
    camada = cv2.GaussianBlur(camada, (0, 0), 5)
    cv2.polylines(camada, [p], False, tuple(int(c * brilho) for c in cor), espessura, cv2.LINE_AA)
    cv2.polylines(camada, [p], False, (int(255 * brilho),) * 3, max(1, espessura // 2), cv2.LINE_AA)
    cv2.add(img[y0:y1, x0:x1], camada, dst=img[y0:y1, x0:x1])
