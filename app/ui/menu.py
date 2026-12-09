"""Menu visual desenhado com OpenCV: cartoes dos poderes e botoes de opcoes.

Interacao pelo mouse (``cv2.setMouseCallback``). Cada elemento clicavel vira
um ``Botao`` com retangulo e acao; o app principal consome as acoes.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .texto import escrever, quebrar_linhas

AZUL = (255, 170, 60)
FUNDO_CARTAO = (40, 32, 28)


@dataclass
class Botao:
    x: int
    y: int
    w: int
    h: int
    acao: str
    arg: str | None = None

    def contem(self, px, py) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h


def retangulo_arredondado(img, x, y, w, h, r, cor, espessura=-1):
    r = int(max(1, min(r, w // 2, h // 2)))
    if espessura < 0:
        cv2.rectangle(img, (x + r, y), (x + w - r, y + h), cor, -1)
        cv2.rectangle(img, (x, y + r), (x + w, y + h - r), cor, -1)
        for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
            cv2.circle(img, (cx, cy), r, cor, -1, cv2.LINE_AA)
    else:
        e = espessura
        cv2.line(img, (x + r, y), (x + w - r, y), cor, e, cv2.LINE_AA)
        cv2.line(img, (x + r, y + h), (x + w - r, y + h), cor, e, cv2.LINE_AA)
        cv2.line(img, (x, y + r), (x, y + h - r), cor, e, cv2.LINE_AA)
        cv2.line(img, (x + w, y + r), (x + w, y + h - r), cor, e, cv2.LINE_AA)
        cv2.ellipse(img, (x + r, y + r), (r, r), 180, 0, 90, cor, e, cv2.LINE_AA)
        cv2.ellipse(img, (x + w - r, y + r), (r, r), 270, 0, 90, cor, e, cv2.LINE_AA)
        cv2.ellipse(img, (x + r, y + h - r), (r, r), 90, 0, 90, cor, e, cv2.LINE_AA)
        cv2.ellipse(img, (x + w - r, y + h - r), (r, r), 0, 0, 90, cor, e, cv2.LINE_AA)


def painel(img, x, y, w, h, alfa=0.75, cor=(20, 16, 14), r=14):
    x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = img[y0:y1, x0:x1]
    cam = sub.copy()
    retangulo_arredondado(cam, x - x0, y - y0, w, h, r, cor)
    cv2.addWeighted(cam, alfa, sub, 1 - alfa, 0, dst=sub)


class Menu:
    def __init__(self):
        self.botoes: list[Botao] = []
        self.mouse = (-1, -1)
        self.cliques: list[tuple[int, int]] = []
        self.selecionado: str | None = None

    # chamado pelo OpenCV
    def ao_mouse(self, evento, x, y, _flags, _param):
        self.mouse = (x, y)
        if evento == cv2.EVENT_LBUTTONUP:
            self.cliques.append((x, y))

    def acoes(self) -> list[tuple[str, str | None]]:
        saida = []
        for (x, y) in self.cliques:
            for b in reversed(self.botoes):
                if b.contem(x, y):
                    saida.append((b.acao, b.arg))
                    break
        self.cliques.clear()
        return saida

    def _botao(self, img, x, y, w, h, rotulo, acao, arg=None, destaque=False, ligado=None, s=1.0):
        b = Botao(x, y, w, h, acao, arg)
        sobre = b.contem(*self.mouse)
        cor = AZUL if destaque else (70, 60, 55)
        if ligado is not None:
            cor = (90, 170, 70) if ligado else (60, 60, 75)
        if sobre:
            cor = tuple(min(255, int(c * 1.25 + 20)) for c in cor)
        retangulo_arredondado(img, x, y, w, h, int(10 * s), cor)
        escrever(img, rotulo, (x + w // 2, y + (h - int(19 * s)) // 2 - 2), int(19 * s),
                 (255, 255, 255), ancora="centro")
        self.botoes.append(b)

    def desenhar(self, img: np.ndarray, poderes, habilitados: set[str], opcoes: dict, t: float):
        """``opcoes``: qualidade, som, fundo_pronto, aviso (texto opcional)."""
        self.botoes = []
        h, w = img.shape[:2]
        s = w / 1280.0
        # fundo: camera escurecida e borrada
        peq = cv2.resize(img, (w // 8, h // 8))
        peq = cv2.GaussianBlur(peq, (0, 0), 2)
        img[:] = (cv2.resize(peq, (w, h)) * 0.35).astype(np.uint8)

        escrever(img, "PODERES POR GESTOS", (w // 2, int(18 * s)), int(40 * s), (255, 235, 200),
                 ancora="centro")
        escrever(img, "Clique num poder para ver o passo a passo do gesto. Depois, Iniciar.",
                 (w // 2, int(68 * s)), int(18 * s), (200, 200, 200), ancora="centro")

        # ---------------- cartoes
        n = max(1, len(poderes))
        colunas = min(5, n)
        margem, gap = int(30 * s), int(14 * s)
        cw = (w - 2 * margem - gap * (colunas - 1)) // colunas
        cw = min(cw, int(300 * s))
        ch = int(200 * s)
        linhas = (n + colunas - 1) // colunas
        x_ini = (w - (cw * colunas + gap * (colunas - 1))) // 2
        y_ini = int(100 * s)
        sobre_id = None
        for i, p in enumerate(poderes):
            li, co = divmod(i, colunas)
            x, y = x_ini + co * (cw + gap), y_ini + li * (ch + gap)
            ligado = p.id in habilitados
            area = Botao(x, y, cw, ch, "como_fazer", p.id)
            if area.contem(*self.mouse):
                sobre_id = p.id
            self.botoes.append(area)
            retangulo_arredondado(img, x, y, cw, ch, int(14 * s), FUNDO_CARTAO)
            borda = p.cor if (ligado and (sobre_id == p.id or self.selecionado == p.id)) else \
                (p.cor if ligado else (80, 80, 80))
            retangulo_arredondado(img, x, y, cw, ch, int(14 * s), borda,
                                  3 if self.selecionado == p.id or sobre_id == p.id else 1)
            # ilustracao
            ih = int(100 * s)
            sub = img[y + 8:y + 8 + ih, x + 8:x + cw - 8]
            ico = np.zeros_like(sub)
            p.desenhar_icone(ico, 0, 0, ico.shape[1], ico.shape[0], t)
            if not ligado:
                ico = (ico * 0.35).astype(np.uint8)
            cv2.add(sub, ico, dst=sub)
            escrever(img, f"{i + 1 if i < 9 else 0}. {p.nome}", (x + cw // 2, y + ih + int(14 * s)),
                     int(18 * s), (255, 255, 255) if ligado else (150, 150, 150), ancora="centro")
            escrever(img, "clique para ver como fazer", (x + cw // 2, y + ih + int(38 * s)),
                     int(13 * s), (150, 200, 255) if sobre_id == p.id else (140, 140, 140),
                     ancora="centro", sombra=False)
            bw, bh = (cw - int(30 * s)) // 2, int(34 * s)
            by = y + ch - bh - int(10 * s)
            self._botao(img, x + int(10 * s), by, bw, bh, "Ligado" if ligado else "Desligado",
                        "alternar", p.id, ligado=ligado, s=s)
            self._botao(img, x + cw - bw - int(10 * s), by, bw, bh, "Testar", "testar", p.id, s=s)

        # ---------------- painel do gesto
        alvo = sobre_id or self.selecionado or (poderes[0].id if poderes else None)
        py = y_ini + linhas * (ch + gap) + int(4 * s)
        ph = int(92 * s)
        painel(img, margem, py, w - 2 * margem, ph, 0.8)
        if alvo:
            p = next(pp for pp in poderes if pp.id == alvo)
            escrever(img, f"Gesto: {p.nome}", (margem + int(16 * s), py + int(10 * s)),
                     int(20 * s), p.cor)
            for k, linha in enumerate(quebrar_linhas(p.gesto, int(17 * s),
                                                     w - 2 * margem - int(32 * s))[:3]):
                escrever(img, linha, (margem + int(16 * s), py + int(38 * s) + k * int(20 * s)),
                         int(17 * s), (230, 230, 230), sombra=False)

        # ---------------- barra de opcoes
        by = h - int(94 * s)
        itens = [("Iniciar", "iniciar", True, None, 150),
                 (f"Qualidade: {opcoes.get('qualidade', 'alta').capitalize()}", "qualidade",
                  False, None, 180),
                 (f"Som: {'Ligado' if opcoes.get('som') else 'Desligado'}", "som", False,
                  opcoes.get("som"), 160)]
        if "camera_virtual" in opcoes:
            itens.append((f"Câmera virtual: {'Ligada' if opcoes['camera_virtual'] else 'Desligada'}",
                          "camera_virtual", False, opcoes["camera_virtual"], 260))
        itens += [("Recapturar fundo", "fundo", False, None, 190), ("Sair", "sair", False, None, 100)]
        total = sum(int(i[4] * s) for i in itens) + gap * (len(itens) - 1)
        bx = (w - total) // 2
        for rot, acao, dest, lig, bw in itens:
            bw = int(bw * s)
            self._botao(img, bx, by, bw, int(44 * s), rot, acao, destaque=dest, ligado=lig, s=s)
            bx += bw + gap
        rodape = "Teclas: Enter inicia · 1-9/0 liga/desliga · M menu · G guia · V câmera virtual · D debug · R fundo · Q sai"
        if opcoes.get("aviso"):
            rodape = opcoes["aviso"]
        escrever(img, rodape, (w // 2, h - int(26 * s)), int(15 * s), (180, 180, 180),
                 ancora="centro", sombra=False)


    # ------------------------------------------------------------ tela "Como fazer"
    def desenhar_tutorial(self, img: np.ndarray, poder, t: float):
        self.botoes = []
        h, w = img.shape[:2]
        s = w / 1280.0
        peq = cv2.GaussianBlur(cv2.resize(img, (w // 8, h // 8)), (0, 0), 2)
        img[:] = (cv2.resize(peq, (w, h)) * 0.3).astype(np.uint8)
        escrever(img, f"Como fazer: {poder.nome}", (w // 2, int(16 * s)), int(36 * s), poder.cor,
                 ancora="centro")
        escrever(img, "Na câmera, a imagem é um espelho: faça o gesto como se estivesse "
                 "olhando no espelho.", (w // 2, int(64 * s)), int(16 * s), (200, 200, 200),
                 ancora="centro")
        passos = poder.passos()
        n = len(passos)
        m, gap = int(30 * s), int(18 * s)
        pw = min(int(400 * s), (w - 2 * m - gap * (n - 1)) // n)
        ph = int(470 * s)
        x0 = (w - (pw * n + gap * (n - 1))) // 2
        y0 = int(100 * s)
        for i, passo in enumerate(passos):
            x = x0 + i * (pw + gap)
            retangulo_arredondado(img, x, y0, pw, ph, int(16 * s), FUNDO_CARTAO)
            retangulo_arredondado(img, x, y0, pw, ph, int(16 * s), poder.cor, 1)
            ih = int(290 * s)
            sub = img[y0 + int(10 * s):y0 + int(10 * s) + ih, x + 10:x + pw - 10]
            ilustr = np.full_like(sub, 34)
            passo.desenhar(ilustr, 0, 0, ilustr.shape[1], ilustr.shape[0], t)
            sub[:] = ilustr
            cv2.circle(img, (x + int(30 * s), y0 + int(34 * s)), int(20 * s), poder.cor, -1,
                       cv2.LINE_AA)
            escrever(img, str(i + 1), (x + int(30 * s), y0 + int(19 * s)), int(24 * s),
                     (20, 20, 20), ancora="centro", sombra=False)
            ty = y0 + ih + int(24 * s)
            for k, linha in enumerate(quebrar_linhas(passo.texto, int(19 * s), pw - int(30 * s))):
                escrever(img, linha, (x + int(15 * s), ty + k * int(25 * s)), int(19 * s),
                         (240, 240, 240), sombra=False)
        dica = ("Dica: no jogo aparece um guia ao vivo dizendo o que a câmera está vendo "
                "(tecla G mostra/esconde).")
        escrever(img, dica, (w // 2, y0 + ph + int(12 * s)), int(16 * s), (170, 220, 255),
                 ancora="centro", sombra=False)
        by = h - int(70 * s)
        itens = [("Voltar", "voltar", False, 160), ("Testar agora", "testar", True, 220),
                 ("Iniciar", "iniciar", False, 160)]
        total = sum(int(i[3] * s) for i in itens) + gap * (len(itens) - 1)
        bx = (w - total) // 2
        for rot, acao, dest, bw in itens:
            bw = int(bw * s)
            self._botao(img, bx, by, bw, int(46 * s), rot, acao, poder.id, destaque=dest, s=s)
            bx += bw + gap
