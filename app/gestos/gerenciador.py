"""Decide quais poderes disparam em cada quadro.

Regras para dois poderes nao se confundirem:
1. Cooldown por poder: depois de disparar, o poder ignora o gesto por um tempo.
2. Trava global curta (``TRAVA_GLOBAL``) depois de qualquer disparo.
3. Se varios disparam no mesmo quadro, vence o de maior ``prioridade``
   (gestos mais especificos, como combos de duas maos, tem prioridade maior).
4. Quando um poder dispara, o progresso dos OUTROS gatilhos e zerado, para
   uma pose "meio parecida" nao disparar outro poder logo em seguida.
5. Poderes do mesmo ``grupo`` (ex.: os que fazem a pessoa sumir) nao ficam
   ativos ao mesmo tempo: o novo encerra o antigo.
"""
from __future__ import annotations

from ..contexto import Contexto
from ..poderes.base import Poder

TRAVA_GLOBAL = 0.6


class Gerenciador:
    def __init__(self, poderes: list[Poder]):
        self.poderes = poderes
        self.habilitados: set[str] = {p.id for p in poderes}
        self._ultimo: dict[str, float] = {}
        self._trava_ate = 0.0
        self.ultimo_disparo: tuple[str, float] | None = None
        self._fazendo: set[str] = set()      # poderes cujo gesto esta em andamento

    def por_id(self, pid: str) -> Poder | None:
        return next((p for p in self.poderes if p.id == pid), None)

    @property
    def ativos(self) -> list[Poder]:
        return [p for p in self.poderes if p.ativo]

    def reiniciar_gatilhos(self, exceto: Poder | None = None):
        for p in self.poderes:
            if p is not exceto:
                p.gatilho.reiniciar()

    def em_cooldown(self, p: Poder, t: float) -> bool:
        return t - self._ultimo.get(p.id, -1e9) < p.cooldown

    def atualizar(self, ctx: Contexto) -> list[Poder]:
        """Roda os gatilhos, dispara o vencedor e anima os ativos."""
        est = ctx.est
        candidatos = []
        for p in self.poderes:
            if p.id not in self.habilitados:
                continue
            dispara = p.gatilho.atualizar(est)
            # gesto comecou agora (progresso saiu do zero): avisa o poder (ex.: som do selo)
            if p.gatilho.progresso > 0 or dispara:
                if p.id not in self._fazendo and not self.em_cooldown(p, ctx.t):
                    p.ao_comecar_gesto(ctx)
                self._fazendo.add(p.id)
            else:
                self._fazendo.discard(p.id)
            if dispara and not self.em_cooldown(p, ctx.t) \
                    and ctx.t >= self._trava_ate:
                if p.ativo and not p.repetivel:
                    continue
                candidatos.append(p)
        disparados = []
        if candidatos:
            vencedor = max(candidatos, key=lambda p: p.prioridade)
            self.disparar(vencedor, ctx)
            disparados.append(vencedor)
        for p in self.ativos:
            if not p.atualizar(ctx):
                p.desativar(ctx)
        return disparados

    def disparar(self, p: Poder, ctx: Contexto, forcar: bool = False):
        """Ativa um poder (``forcar`` ignora cooldown; usado pelo botao Testar)."""
        if p.grupo:
            for outro in self.ativos:
                if outro is not p and outro.grupo == p.grupo:
                    outro.desativar(ctx)
        if p.ativo and p.repetivel and not forcar:
            p.ao_repetir(ctx)
        else:
            p.ativar(ctx)
        self._ultimo[p.id] = ctx.t
        self._trava_ate = ctx.t + TRAVA_GLOBAL
        self.ultimo_disparo = (p.nome, ctx.t)
        self.reiniciar_gatilhos(exceto=p)

    def desligar_todos(self, ctx: Contexto | None = None):
        for p in self.ativos:
            p.desativar(ctx)
        self.reiniciar_gatilhos()
