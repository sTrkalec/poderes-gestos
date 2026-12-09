"""Testes do reconhecimento de gestos com maos sinteticas.

Rodar: ``.venv/bin/python -m unittest discover -s tests -v``
"""
import math
import unittest

import numpy as np

from app.gestos import Movimento, Segurar, Sequencia, circulo, golpe_rapido, poses, varredura
from app.maos import DOBRADO, ESTICADO, INDICADOR, MEDIO, POLEGAR
from tests.sintetico import estado, mao, selo_cruz


class TestMao(unittest.TestCase):
    def test_dedos_esticados_e_dobrados(self):
        m = mao(esticados=("indicador", "medio"), polegar=False)
        self.assertEqual(m.dedos[INDICADOR], ESTICADO)
        self.assertEqual(m.dedos[MEDIO], ESTICADO)
        self.assertEqual(m.dedos[3], DOBRADO)
        self.assertEqual(m.dedos[POLEGAR], DOBRADO)

    def test_aberta_e_punho(self):
        self.assertTrue(mao().aberta)
        self.assertTrue(mao(esticados=(), polegar=False).punho)

    def test_independe_de_rotacao(self):
        for ang in (0, 45, 90, 135, 180, 270):
            self.assertEqual(mao(angulo=ang, esticados=("indicador",)).resumo()[1:], "Eddd")

    def test_palma_para_camera(self):
        self.assertTrue(mao().palma_para_camera)
        self.assertTrue(mao(lado="Left", espelhar=True).palma_para_camera)
        # costas da mao: desenho espelhado mas rotulada como direita
        self.assertFalse(mao(lado="Right", espelhar=True).palma_para_camera)


class TestPoses(unittest.TestCase):
    def test_selo_cruz(self):
        self.assertIn("selo_cruz", poses.ativas(estado(selo_cruz())))

    def test_selo_cruz_paralelo_nao_vale(self):
        a = mao((620, 400), 80, 0, ("indicador", "medio"), polegar=False)
        b = mao((680, 400), 80, 0, ("indicador", "medio"), polegar=False, lado="Left",
                espelhar=True)
        self.assertNotIn("selo_cruz", poses.ativas(estado([a, b])))

    def test_selo_cruz_longe_nao_vale(self):
        a, b = selo_cruz()
        b = mao((200, 400), 80, 90, ("indicador", "medio"), polegar=False, lado="Left",
                espelhar=True)
        self.assertNotIn("selo_cruz", poses.ativas(estado([a, b])))

    def test_selo_cruz_mao_aberta_nao_vale(self):
        a = mao((640, 460), 80, 0, polegar=False)
        _, b = selo_cruz()
        self.assertNotIn("selo_cruz", poses.ativas(estado([a, b])))

    def test_boca_aberta(self):
        from tests.sintetico import rosto_malha
        est = estado([])
        est.rosto = rosto_malha(abertura=0.6)
        self.assertIn("boca_aberta", poses.ativas(est))

    def test_boca_falando_nao_conta(self):
        from tests.sintetico import rosto_malha
        for ab in (0.0, 0.15, 0.3):
            est = estado([])
            est.rosto = rosto_malha(abertura=ab)
            self.assertNotIn("boca_aberta", poses.ativas(est), ab)

    def test_boca_sem_rosto(self):
        self.assertNotIn("boca_aberta", poses.ativas(estado([])))

    def test_revoada_dispara_com_boca_aberta(self):
        from app.gestos import Segurar
        from tests.sintetico import rosto_malha
        g = Segurar("boca_aberta", segundos=0.35)
        disparou = False
        for i in range(20):
            est = estado([], t=i * 0.04)
            est.rosto = rosto_malha(abertura=0.7)
            disparou = g.atualizar(est) or disparou
        self.assertTrue(disparou)

    def test_maos_entrelacadas(self):
        from tests.sintetico import maos_entrelacadas
        self.assertIn("maos_entrelacadas", poses.ativas(estado(maos_entrelacadas())))

    def test_entrelacadas_maos_separadas_nao_vale(self):
        from tests.sintetico import maos_entrelacadas
        self.assertNotIn("maos_entrelacadas",
                         poses.ativas(estado(maos_entrelacadas(afastamento=200))))

    def test_entrelacadas_uma_mao_nao_vale(self):
        from tests.sintetico import maos_entrelacadas
        self.assertNotIn("maos_entrelacadas", poses.ativas(estado(maos_entrelacadas()[:1])))

    def test_entrelacadas_indicadores_deitados_nao_vale(self):
        from tests.sintetico import maos_entrelacadas
        self.assertNotIn("maos_entrelacadas",
                         poses.ativas(estado(maos_entrelacadas(angulo=90))))

    def test_entrelacadas_maos_abertas_nao_vale(self):
        from tests.sintetico import maos_entrelacadas
        tudo = ("indicador", "medio", "anelar", "minimo")
        self.assertNotIn("maos_entrelacadas",
                         poses.ativas(estado(maos_entrelacadas(dedos=tudo))))

    def test_entrelacadas_nao_confunde_com_bomba(self):
        from tests.sintetico import maos_entrelacadas
        self.assertNotIn("dois_dedos_cima", poses.ativas(estado(maos_entrelacadas())))

    def test_bomba_nao_confunde_com_entrelacadas(self):
        m = mao((640, 400), 90, 0, ("indicador", "medio"), polegar=False)
        self.assertNotIn("maos_entrelacadas", poses.ativas(estado([m])))

    def test_dois_dedos_cima(self):
        m = mao((640, 400), 90, 0, ("indicador", "medio"), polegar=False)
        self.assertIn("dois_dedos_cima", poses.ativas(estado([m])))

    def test_dois_dedos_cima_com_polegar_tanto_faz(self):
        m = mao((640, 400), 90, 0, ("indicador", "medio"), polegar=True)
        self.assertIn("dois_dedos_cima", poses.ativas(estado([m])))

    def test_dois_dedos_deitados_nao_vale(self):
        m = mao((640, 400), 90, 90, ("indicador", "medio"), polegar=False)
        self.assertNotIn("dois_dedos_cima", poses.ativas(estado([m])))

    def test_tres_dedos_nao_vale(self):
        m = mao((640, 400), 90, 0, ("indicador", "medio", "anelar"), polegar=False)
        self.assertNotIn("dois_dedos_cima", poses.ativas(estado([m])))

    def test_so_indicador_nao_vale(self):
        m = mao((640, 400), 90, 0, ("indicador",), polegar=False)
        self.assertNotIn("dois_dedos_cima", poses.ativas(estado([m])))

    def test_uma_mao_so_nao_vale(self):
        self.assertNotIn("selo_cruz", poses.ativas(estado(selo_cruz()[:1])))


def _rodar(gatilho, quadros):
    """quadros: lista de (t, maos). Devolve os tempos em que disparou."""
    return [t for t, maos in quadros if gatilho.atualizar(estado(maos, t))]


class TestSegurar(unittest.TestCase):
    def test_dispara_depois_do_tempo(self):
        g = Segurar("selo_cruz", 0.5)
        q = [(i / 30, selo_cruz()) for i in range(30)]
        disparos = _rodar(g, q)
        self.assertEqual(len(disparos), 1)
        self.assertAlmostEqual(disparos[0], 0.5, delta=0.05)

    def test_nao_dispara_antes(self):
        g = Segurar("selo_cruz", 0.5)
        self.assertEqual(_rodar(g, [(i / 30, selo_cruz()) for i in range(12)]), [])

    def test_tolera_falha_curta(self):
        g = Segurar("selo_cruz", 0.5, tolerancia=0.15)
        q = [(i / 30, [] if i in (6, 7) else selo_cruz()) for i in range(30)]
        self.assertEqual(len(_rodar(g, q)), 1)

    def test_falha_longa_zera(self):
        g = Segurar("selo_cruz", 0.5, tolerancia=0.15)
        q = [(i / 30, [] if 6 <= i < 14 else selo_cruz()) for i in range(26)]
        self.assertEqual(_rodar(g, q), [])

    def test_so_dispara_de_novo_depois_de_soltar(self):
        g = Segurar("selo_cruz", 0.3)
        q = [(i / 30, selo_cruz()) for i in range(60)]
        self.assertEqual(len(_rodar(g, q)), 1)
        q2 = [(2 + i / 30, [] if i < 10 else selo_cruz()) for i in range(30)]
        self.assertEqual(len(_rodar(g, q2)), 1)


ABERTA = [mao()]
PUNHO = [mao(esticados=(), polegar=False)]
INDIC = [mao(esticados=("indicador",), polegar=False)]


class TestSequencia(unittest.TestCase):
    def _combo(self, janela=3.0):
        return Sequencia([Segurar("mao_aberta", 0.2), Segurar("punho", 0.2),
                          Segurar("indicador", 0.2)], janela=janela)

    def test_combo_em_ordem(self):
        g = self._combo()
        q = [(i / 30, ABERTA) for i in range(10)] + \
            [(0.34 + i / 30, PUNHO) for i in range(10)] + \
            [(0.68 + i / 30, INDIC) for i in range(10)]
        self.assertEqual(len(_rodar(g, q)), 1)

    def test_fora_de_ordem_nao_dispara(self):
        g = self._combo()
        q = [(i / 30, PUNHO) for i in range(10)] + \
            [(0.34 + i / 30, ABERTA) for i in range(10)] + \
            [(0.68 + i / 30, INDIC) for i in range(10)]
        self.assertEqual(_rodar(g, q), [])

    def test_estoura_janela(self):
        g = self._combo(janela=1.0)
        q = [(i / 30, ABERTA) for i in range(10)] + \
            [(1.0 + i / 30, PUNHO) for i in range(10)] + \
            [(2.5 + i / 30, INDIC) for i in range(10)]
        self.assertEqual(_rodar(g, q), [])

    def test_progresso(self):
        g = self._combo()
        _rodar(g, [(i / 30, ABERTA) for i in range(10)])
        self.assertGreaterEqual(g.progresso, 1 / 3 - 1e-6)
        self.assertEqual(g.indice, 1)


def _ponta_indicador(est):
    m = est.uma
    return m.ponta(INDICADOR) if m is not None else None


class TestMovimento(unittest.TestCase):
    def test_circulo(self):
        g = Movimento(_ponta_indicador, circulo(), janela=1.5)
        q = []
        for i in range(40):
            a = 2 * math.pi * i / 36
            c = (640 + 150 * math.cos(a), 360 + 150 * math.sin(a))
            q.append((i / 30, [mao(c, 60, 0, ("indicador",), polegar=False)]))
        self.assertEqual(len(_rodar(g, q)), 1)

    def test_reta_nao_e_circulo(self):
        g = Movimento(_ponta_indicador, circulo(), janela=1.5)
        q = [(i / 30, [mao((300 + i * 15, 360), 60, 0, ("indicador",), polegar=False)])
             for i in range(40)]
        self.assertEqual(_rodar(g, q), [])

    def test_golpe_rapido(self):
        g = Movimento(_ponta_indicador, golpe_rapido(), janela=0.5)
        lento = [(i / 30, [mao((400 + i * 2, 360), 60, 0, ("indicador",))]) for i in range(20)]
        self.assertEqual(_rodar(g, lento), [])
        rapido = [(1 + i / 30, [mao((400 + i * 60, 360), 60, 0, ("indicador",))])
                  for i in range(8)]
        self.assertEqual(len(_rodar(g, rapido)), 1)

    def test_varredura_para_baixo(self):
        g = Movimento(lambda e: e.uma.centro if e.uma else None, varredura((0, 1)), janela=1.0)
        q = [(i / 30, [mao((640, 150 + i * 20), 60, 0)]) for i in range(20)]
        self.assertEqual(len(_rodar(g, q)), 1)
        g.reiniciar()
        q = [(i / 30, [mao((640, 600 - i * 20), 60, 0)]) for i in range(20)]
        self.assertEqual(_rodar(g, q), [])


class TestPlugins(unittest.TestCase):
    def test_descobre_bomba(self):
        from app.poderes import descobrir
        ids = [c.id for c in descobrir()]
        self.assertIn("bomba_fumaca", ids)


class _CtxFalso:
    """Contexto minimo para testar o gerenciador sem MediaPipe."""

    def __init__(self):
        from app.particulas import Particulas
        self.particulas = Particulas("baixa")
        self.t = 0.0


class TestGerenciador(unittest.TestCase):
    def _poder(self, pid, pose, prio=0, cooldown=1.0):
        from app.poderes.base import Poder

        class P(Poder):
            id = pid
            nome = pid
            prioridade = prio
            duracao = 0.2

            def criar_gatilho(self):
                return Segurar(pose, 0.1)
        P.cooldown = cooldown
        return P()

    def test_prioridade_e_reinicio(self):
        from app.gestos.gerenciador import Gerenciador
        geral = self._poder("geral", "maos_juntas", prio=0)
        especifico = self._poder("especifico", "selo_cruz", prio=5)
        g = Gerenciador([geral, especifico])
        ctx = _CtxFalso()
        disparos = []
        for i in range(10):
            ctx.t = i / 30
            ctx.est = estado(selo_cruz(), ctx.t)
            disparos += [p.id for p in g.atualizar(ctx)]
        self.assertEqual(disparos, ["especifico"])

    def test_cooldown(self):
        from app.gestos.gerenciador import Gerenciador
        p = self._poder("a", "mao_aberta", cooldown=5.0)
        g = Gerenciador([p])
        ctx = _CtxFalso()
        disparos = 0
        for i in range(120):                      # abre e fecha a mao varias vezes em 4 s
            ctx.t = i / 30
            ctx.est = estado(ABERTA if (i // 10) % 2 == 0 else [], ctx.t)
            disparos += len(g.atualizar(ctx))
        self.assertEqual(disparos, 1)

    def test_aviso_de_inicio_do_gesto_uma_vez(self):
        """ao_comecar_gesto toca 1x por gesto (som do selo), nao a cada quadro."""
        from app.gestos.gerenciador import Gerenciador
        p = self._poder("a", "mao_aberta", cooldown=0.1)
        avisos = []
        p.ao_comecar_gesto = lambda ctx: avisos.append(ctx.t)
        g = Gerenciador([p])
        ctx = _CtxFalso()
        for i in range(60):                       # segura 1 s, solta 0,5 s, segura de novo
            ctx.t = i / 30
            ctx.est = estado(ABERTA if i < 30 or i >= 45 else [], ctx.t)
            g.atualizar(ctx)
        self.assertEqual(len(avisos), 2)


if __name__ == "__main__":
    unittest.main()
