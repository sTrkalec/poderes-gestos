"""Interface comum de todo poder (plugin).

Para criar um poder novo, crie um arquivo em ``app/poderes/`` com uma classe
que herda de ``Poder`` e preencha:

- ``id``, ``nome``, ``gesto`` (texto do menu), ``cor`` (BGR do cartao)
- ``criar_gatilho()``: o gesto que ativa (Segurar / Sequencia / Movimento)
- ``ao_ativar(ctx)``: o que acontece no disparo
- ``atualizar(ctx)``: animacao por quadro; devolva False quando acabar
- ``desenhar_corpo(img, ctx)``: mexe na pessoa (apagar, aura) ANTES das particulas
- ``desenhar(img, ctx)``: desenhos por cima (raios, feixes) DEPOIS das particulas
- ``desenhar_icone(img, x, y, w, h, t)``: ilustracao do gesto no menu

O carregador acha a classe sozinho; nao precisa registrar em lugar nenhum.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from ..contexto import Contexto
from ..gestos.gatilhos import Gatilho


@dataclass
class Passo:
    """Um passo do tutorial: texto + funcao que desenha a ilustracao.

    ``desenhar(img, x, y, w, h, t)`` pinta dentro do retangulo; ``t`` em segundos
    permite animar (setas, anel de progresso).
    """
    texto: str
    desenhar: Callable[[np.ndarray, int, int, int, int, float], None]


class Poder:
    id: str = "poder"
    nome: str = "Poder"
    gesto: str = ""                  # explicacao do gesto para o menu
    cor: tuple[int, int, int] = (200, 200, 200)
    ordem: int = 100                 # posicao no menu
    duracao: float = 3.0             # duracao padrao do efeito (s)
    cooldown: float = 1.5            # tempo minimo entre disparos (s)
    prioridade: int = 0              # se dois disparam no mesmo quadro, o maior vence
    grupo: Optional[str] = None      # poderes do mesmo grupo nao ficam ativos juntos
    usa_mascara: bool = False        # precisa de segmentacao enquanto ativo
    usa_rosto: bool = False          # precisa do rosto enquanto ativo
    usa_malha: bool = False          # o GATILHO precisa da malha do rosto (boca) enquanto ligado
    # Se True, repetir o gesto com o efeito ativo chama ao_repetir()
    repetivel: bool = False

    def __init__(self):
        self.ativo = False
        self.inicio = 0.0
        self.gatilho: Gatilho = self.criar_gatilho()

    # ------------------------------------------------------------ obrigatorios
    def criar_gatilho(self) -> Gatilho:
        raise NotImplementedError

    # ------------------------------------------------------------ ciclo de vida
    def ativar(self, ctx: Contexto):
        self.ativo = True
        self.inicio = ctx.t
        self.ao_ativar(ctx)

    def desativar(self, ctx: Contexto | None = None):
        self.ativo = False
        self.ao_desativar(ctx)

    def tempo(self, ctx: Contexto) -> float:
        return ctx.t - self.inicio

    def ao_ativar(self, ctx: Contexto):
        pass

    def preparar(self):
        """Roda uma vez em segundo plano quando o app abre: gere aqui o que e caro de
        desenhar (sprites), para o efeito nao engasgar no primeiro disparo."""

    def ao_comecar_gesto(self, ctx: Contexto):
        """Chamado no quadro em que o gesto deste poder comeca a ser reconhecido."""

    def ao_repetir(self, ctx: Contexto):
        self.ativar(ctx)

    def ao_desativar(self, ctx: Contexto | None):
        pass

    def atualizar(self, ctx: Contexto) -> bool:
        """Chamado todo quadro enquanto ativo. False = terminou."""
        return self.tempo(ctx) < self.duracao

    def desenhar_corpo(self, img: np.ndarray, ctx: Contexto):
        pass

    def desenhar(self, img: np.ndarray, ctx: Contexto):
        pass

    # ------------------------------------------------------------ guia do gesto
    def passos(self) -> list[Passo]:
        """Passo a passo ilustrado do gesto (tela "Como fazer")."""
        return [Passo(self.gesto, self.desenhar_icone)]

    def checklist(self, est) -> list[tuple[str, bool]]:
        """O que a camera esta vendo agora, item por item (guia ao vivo)."""
        return []

    # ------------------------------------------------------------ menu
    def desenhar_icone(self, img: np.ndarray, x: int, y: int, w: int, h: int, t: float):
        cv2.circle(img, (x + w // 2, y + h // 2), min(w, h) // 3, self.cor, -1, cv2.LINE_AA)
