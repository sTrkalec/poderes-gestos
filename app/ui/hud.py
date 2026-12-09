"""HUD da tela de jogo e camada de debug (tecla D)."""
from __future__ import annotations

import cv2
import numpy as np

from ..gestos import poses as mod_poses
from ..gestos.gatilhos import Sequencia
from ..maos import CONEXOES, DOBRADO, ESTICADO
from .menu import painel
from .texto import escrever, medir


def desenhar_hud(img, ctx, gerenciador, fps: float, aviso: str | None, s: float,
                 limpo: bool = False):
    """``limpo``: so os avisos curtos (ex.: fundo capturado); nada de nome de poder, FPS
    ou barras, para a imagem parecer de verdade."""
    h, w = img.shape[:2]
    if limpo:
        if aviso:
            _aviso(img, aviso, w, s)
        return
    escrever(img, f"{fps:4.0f} FPS", (w - int(12 * s), int(10 * s)), int(16 * s),
             (200, 255, 200), ancora="dir")
    escrever(img, "M menu · G guia · V câm. virtual · D debug · R fundo · Q sair", (int(12 * s), h - int(28 * s)),
             int(15 * s), (220, 220, 220))
    # progresso de combos e de poses seguradas
    y = int(12 * s)
    for p in gerenciador.poderes:
        if p.id not in gerenciador.habilitados:
            continue
        prog = p.gatilho.progresso
        if prog <= 0.02:
            continue
        rot = p.nome
        if isinstance(p.gatilho, Sequencia):
            rot += f"  (selo {p.gatilho.indice + 1}/{len(p.gatilho.passos)})"
        barra(img, int(12 * s), y, int(260 * s), int(22 * s), prog, p.cor, rot, s)
        y += int(28 * s)
    if gerenciador.ultimo_disparo and ctx.t - gerenciador.ultimo_disparo[1] < 1.5:
        nome = gerenciador.ultimo_disparo[0]
        a = 1 - (ctx.t - gerenciador.ultimo_disparo[1]) / 1.5
        cor = tuple(int(c * a + 40) for c in (200, 240, 255))
        escrever(img, nome.upper(), (w // 2, int(30 * s)), int(42 * s), cor, ancora="centro")
    if aviso:
        _aviso(img, aviso, w, s)


def _aviso(img, aviso, w, s):
    """Aviso centralizado; texto comprido quebra em linhas para caber no painel."""
    if not aviso:
        return
    tw = int(min(w - 40, 900 * s))
    tam = int(18 * s)
    linhas, atual = [], ""
    for palavra in aviso.split():
        teste = f"{atual} {palavra}".strip()
        if atual and medir(teste, tam)[0] > tw - int(30 * s):
            linhas.append(atual)
            atual = palavra
        else:
            atual = teste
    if atual:
        linhas.append(atual)
    alt = int(26 * s)
    painel(img, (w - tw) // 2, int(84 * s), tw, int(14 * s) + alt * len(linhas), 0.7)
    for i, linha in enumerate(linhas):
        escrever(img, linha, (w // 2, int(92 * s) + i * alt), tam, (180, 230, 255),
                 ancora="centro", sombra=False)


def barra(img, x, y, w, h, prog, cor, rotulo, s):
    painel(img, x, y, w, h, 0.6, r=6)
    cv2.rectangle(img, (x + 2, y + 2), (x + 2 + int((w - 4) * prog), y + h - 2), cor, -1)
    escrever(img, rotulo, (x + 6, y + 2), int(15 * s), (255, 255, 255))


def desenhar_debug(img, ctx, gerenciador, s: float):
    est = ctx.est
    h, w = img.shape[:2]
    for m in est.maos if est else []:
        p = m.pts.astype(int)
        for a, b in CONEXOES:
            cv2.line(img, tuple(p[a]), tuple(p[b]), (0, 255, 160), 2, cv2.LINE_AA)
        for i, q in enumerate(p):
            cv2.circle(img, tuple(q), 4, (0, 120, 255) if i % 4 == 0 else (255, 255, 255), -1)
        # estado dos dedos e normal da palma
        cor = {ESTICADO: (80, 255, 80), DOBRADO: (80, 80, 255)}
        for d, est_d in enumerate(m.dedos):
            q = p[[4, 8, 12, 16, 20][d]]
            cv2.circle(img, tuple(q), 9, cor.get(est_d, (0, 220, 255)), 2, cv2.LINE_AA)
        n = m.normal_palma
        c = m.centro.astype(int)
        cv2.arrowedLine(img, tuple(c), (int(c[0] + n[0] * 80), int(c[1] + n[1] * 80)),
                        (255, 0, 255), 3, tipLength=0.3)
        palma = "camera" if m.palma_para_camera else "cima" if m.palma_para_cima else \
            "baixo" if m.palma_para_baixo else "lado"
        lado = "dir" if m.lado == "Right" else "esq"
        escrever(img, f"{lado} {m.resumo()} palma:{palma} z={n[2]:+.2f}",
                 (int(c[0]) - 80, int(c[1]) + 40), int(15 * s), (255, 255, 0))
    # painel lateral
    linhas = ["DEBUG  (E=esticado d=dobrado ?=indefinido; polegar..minimo)"]
    linhas.append("poses: " + (", ".join(mod_poses.ativas(est)) or "-") if est else "poses: -")
    for p in gerenciador.poderes:
        if p.id not in gerenciador.habilitados:
            continue
        cd = " (cooldown)" if gerenciador.em_cooldown(p, ctx.t) else ""
        at = " ATIVO" if p.ativo else ""
        linhas.append(f"{p.nome}: {p.gatilho.descrever()}{cd}{at}")
    linhas.append(f"particulas: {ctx.particulas.total}   fumaca: "
                  f"{'ativa' if ctx.fumaca and ctx.fumaca.ativa else '-'}   fundo: "
                  f"{'ok' if ctx.fundo.pronto else 'nao capturado'}")
    ph = int((len(linhas) * 20 + 14) * s)
    painel(img, int(8 * s), h - ph - int(50 * s), int(720 * s), ph, 0.7)
    for i, l in enumerate(linhas):
        escrever(img, l, (int(18 * s), h - ph - int(44 * s) + int(i * 20 * s)), int(15 * s),
                 (255, 255, 255), sombra=False)
    # miniatura da mascara (so se ja foi calculada neste quadro)
    if ctx._mascara_peq is not None:
        mm = (ctx._mascara_peq * 255).astype(np.uint8)
        mw = int(200 * s)
        mh = int(mw * mm.shape[0] / mm.shape[1])
        mini = cv2.cvtColor(cv2.resize(mm, (mw, mh)), cv2.COLOR_GRAY2BGR)
        y0 = h - mh - int(50 * s)
        img[y0:y0 + mh, w - mw - int(10 * s):w - int(10 * s)] = mini


def desenhar_guia(img, ctx, poder, s: float):
    """Painel com a ilustracao do gesto e o checklist do que a camera esta vendo."""
    itens = poder.checklist(ctx.est) if ctx.est is not None else []
    h, w = img.shape[:2]
    pw = int(350 * s)
    ih = int(150 * s)
    ph = ih + int(44 * s) + len(itens) * int(24 * s) + int(58 * s)
    x, y = w - pw - int(10 * s), int(40 * s)
    painel(img, x, y, pw, ph, 0.78)
    escrever(img, f"Gesto: {poder.nome}", (x + int(12 * s), y + int(8 * s)), int(17 * s), poder.cor)
    sub = img[y + int(34 * s):y + int(34 * s) + ih, x + int(10 * s):x + pw - int(10 * s)]
    ilustr = np.full_like(sub, 30)
    poder.desenhar_icone(ilustr, 0, 0, ilustr.shape[1], ilustr.shape[0], ctx.t)
    cv2.addWeighted(ilustr, 0.9, sub, 0.1, 0, dst=sub)
    ty = y + int(44 * s) + ih
    for texto, ok in itens:
        c = (x + int(22 * s), ty + int(10 * s))
        if ok:
            cv2.circle(img, c, int(8 * s), (90, 200, 90), -1, cv2.LINE_AA)
            cv2.polylines(img, [np.array([[c[0] - 4, c[1]], [c[0] - 1, c[1] + 4],
                                          [c[0] + 5, c[1] - 4]], np.int32)], False,
                          (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.circle(img, c, int(8 * s), (70, 70, 200), 2, cv2.LINE_AA)
        escrever(img, texto, (x + int(38 * s), ty), int(15 * s),
                 (220, 255, 220) if ok else (200, 200, 200), sombra=False)
        ty += int(24 * s)
    prog = poder.gatilho.progresso
    barra(img, x + int(10 * s), ty + int(6 * s), pw - int(20 * s), int(20 * s), prog, poder.cor,
          "segure..." if prog > 0 else "faça o gesto", s)
    escrever(img, "G esconde este guia", (x + pw - int(10 * s), y + ph - int(18 * s)),
             int(12 * s), (150, 150, 150), ancora="dir", sombra=False)

