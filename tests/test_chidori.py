"""Chidori: gesto de segurar o pulso e ciclo do poder (sem camera)."""
import types
import unittest

import numpy as np

from app.gestos import Segurar, poses
from app.poderes.chidori import Chidori, relampago
from tests.sintetico import estado, maos_entrelacadas, mao, segurar_pulso, selo_cruz


class _SomFalso:
    def __init__(self):
        self.eventos = []

    def tocar(self, nome, *a, **k):
        self.eventos.append(("tocar", nome))

    def tocar_loop(self, nome, *a, **k):
        self.eventos.append(("loop", nome))

    def parar(self, nome, *a, **k):
        self.eventos.append(("parar", nome))


class TestPoseSegurarPulso(unittest.TestCase):
    def test_segurando_o_pulso(self):
        self.assertIn("segurar_pulso", poses.ativas(estado(segurar_pulso())))

    def test_mao_de_lado_ou_para_cima_tambem(self):
        for ang in (90, 0):
            self.assertIn("segurar_pulso", poses.ativas(estado(segurar_pulso(angulo=ang))))

    def test_mao_fechada_nao_vale(self):
        self.assertNotIn("segurar_pulso", poses.ativas(estado(segurar_pulso(aberta=False))))

    def test_uma_mao_so_nao_vale(self):
        self.assertNotIn("segurar_pulso", poses.ativas(estado(segurar_pulso()[:1])))

    def test_maos_longe_nao_vale(self):
        a, b = segurar_pulso()
        b = mao((200, 200), 85, 90, (), False, "Left", espelhar=True)
        self.assertNotIn("segurar_pulso", poses.ativas(estado([a, b])))

    def test_nao_confunde_com_outros_selos(self):
        for maos in (maos_entrelacadas(), selo_cruz()):
            self.assertNotIn("segurar_pulso", poses.ativas(estado(maos)))

    def test_rasengan_nao_dispara_segurando_pulso(self):
        for ang in (180, 0):
            self.assertNotIn("palma_frente", poses.ativas(estado(segurar_pulso(angulo=ang))))

    def test_segurar_dispara(self):
        g = Segurar("segurar_pulso", segundos=0.5)
        self.assertTrue(any(g.atualizar(estado(segurar_pulso(), t=i * 0.05)) for i in range(15)))


class TestRelampago(unittest.TestCase):
    def test_comeca_e_termina_nos_pontos(self):
        pts = relampago((0, 0), (100, 0), np.random.default_rng(1), niveis=5)
        self.assertEqual(len(pts), 2 ** 5 + 1)
        np.testing.assert_allclose(pts[0], (0, 0))
        np.testing.assert_allclose(pts[-1], (100, 0))
        self.assertGreater(float(np.abs(pts[:, 1]).max()), 1.0)    # zigue-zague


class TestCicloChidori(unittest.TestCase):
    def setUp(self):
        self.som = _SomFalso()
        self.p = Chidori()

    def _ctx(self, maos, t):
        return types.SimpleNamespace(t=t, dt=1 / 30, est=estado(maos, t), som=self.som,
                                     qualidade="alta", largura=1280, altura=720)

    def test_continua_ao_soltar_o_pulso_e_apaga_no_soco(self):
        self.p.ativar(self._ctx(segurar_pulso(), 0.0))
        self.assertIn(("loop", "chidori"), self.som.eventos)
        t = 0.0
        for _ in range(10):
            t += 1 / 30
            self.assertTrue(self.p.atualizar(self._ctx(segurar_pulso(), t)))
        so_a_mao = segurar_pulso()[:1]                    # soltou o pulso
        for _ in range(10):
            t += 1 / 30
            self.assertTrue(self.p.atualizar(self._ctx(so_a_mao, t)))
        self.assertIsNone(self.p.fim)
        self.assertTrue(self.p.raios)
        fechada = segurar_pulso(aberta=False)[:1]
        while self.p.fim is None and t < 3:
            t += 1 / 30
            self.p.atualizar(self._ctx(fechada, t))
        self.assertIsNotNone(self.p.fim)
        self.assertIn(("tocar", "chidori_fim"), self.som.eventos)

    def test_desenha_e_clareia_perto_da_mao(self):
        maos = segurar_pulso(escala=110)
        self.p.ativar(self._ctx(maos, 0.0))
        for i in range(20):
            self.p.atualizar(self._ctx(maos, i / 30))
        img = np.full((720, 1280, 3), 60, np.uint8)
        self.p.desenhar(img, self._ctx(maos, 20 / 30))
        self.assertGreater(int(img.max()), 200)                       # tem raio claro
        self.assertEqual(int(img[5, 5].mean()), 60)                   # longe, nada muda


if __name__ == "__main__":
    unittest.main()
