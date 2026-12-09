"""Rasengan: pose da palma para cima e ciclo de vida do poder (sem camera)."""
import types
import unittest

import numpy as np

from app.gestos import Segurar, poses
from app.poderes.rasengan import Rasengan, emissao_rasengan, _Vortice
from tests.sintetico import estado, mao, mao_palma_cima


class _SomFalso:
    def __init__(self):
        self.eventos = []

    def tocar(self, nome, *a, **k):
        self.eventos.append(("tocar", nome))

    def tocar_loop(self, nome, *a, **k):
        self.eventos.append(("loop", nome))

    def parar(self, nome, *a, **k):
        self.eventos.append(("parar", nome))


class TestPosePalmaFrente(unittest.TestCase):
    def test_mao_aberta_de_frente(self):
        self.assertIn("palma_frente", poses.ativas(estado([mao()])))

    def test_mao_esquerda(self):
        self.assertIn("palma_frente", poses.ativas(estado([mao(lado="Left", espelhar=True)])))

    def test_costas_da_mao_nao_vale(self):
        self.assertNotIn("palma_frente", poses.ativas(estado([mao(lado="Right", espelhar=True)])))

    def test_palma_para_cima_nao_vale(self):
        self.assertNotIn("palma_frente", poses.ativas(estado([mao_palma_cima(inclinacao=90)])))

    def test_dedo_dobrado_nao_vale(self):
        m = mao(esticados=("indicador", "medio", "anelar"))
        self.assertNotIn("palma_frente", poses.ativas(estado([m])))

    def test_nao_confunde_com_bomba(self):
        self.assertNotIn("palma_frente", poses.ativas(estado([mao(esticados=("indicador", "medio"))])))

    def test_segurar_dispara_so_depois_de_08s(self):
        g = Segurar("palma_frente", segundos=0.8)
        tempos = [i * 0.05 for i in range(25)]
        disparos = [t for t in tempos if g.atualizar(estado([mao()], t=t))]
        self.assertTrue(disparos)
        self.assertGreaterEqual(disparos[0], 0.8)


class TestCicloRasengan(unittest.TestCase):
    def _ctx(self, maos, t):
        return types.SimpleNamespace(t=t, dt=1 / 30, est=estado(maos, t), som=self.som,
                                     qualidade="alta", largura=1280, altura=720)

    def setUp(self):
        self.som = _SomFalso()
        self.p = Rasengan()

    def test_segue_a_mao_e_estoura_ao_fechar(self):
        ctx = self._ctx([mao_palma_cima(centro=(400, 500))], 0.0)
        self.p.ativar(ctx)
        self.assertIn(("loop", "rasengan"), self.som.eventos)
        for i in range(10):                                     # mao parada, palma para cima
            self.assertTrue(self.p.atualizar(self._ctx([mao_palma_cima(centro=(400, 500))],
                                                       i / 30)))
        self.assertLess(self.p.pos[1], 500)                     # esfera acima da palma
        self.assertAlmostEqual(float(self.p.pos[0]), 400, delta=40)
        t = 10 / 30
        while self.p.fim is None and t < 2:                     # fecha a mao
            self.p.atualizar(self._ctx([mao_palma_cima(centro=(400, 500), esticados=())], t))
            t += 1 / 30
        self.assertIsNotNone(self.p.fim)
        self.assertIn(("tocar", "rasengan_fim"), self.som.eventos)
        vivo = True
        while vivo and t < 3:
            vivo = self.p.atualizar(self._ctx([], t))
            t += 1 / 30
        self.assertFalse(vivo)

    def test_some_se_a_mao_sair_da_tela(self):
        self.p.ativar(self._ctx([mao_palma_cima()], 0.0))
        self.p.atualizar(self._ctx([mao_palma_cima()], 0.0))
        t, vivo = 0.0, True
        while vivo and t < 3:
            t += 1 / 30
            vivo = self.p.atualizar(self._ctx([], t))
        self.assertFalse(vivo)
        self.assertLess(t, 0.6 + 0.35 + 0.1)

    def test_desenha_sem_erro_e_clareia(self):
        ctx = self._ctx([mao_palma_cima()], 0.0)
        self.p.ativar(ctx)
        ctx.t = 1.2
        self.p.atualizar(ctx)
        img = np.full((720, 1280, 3), 60, np.uint8)
        self.p.desenhar(img, ctx)
        y, x = int(self.p.pos[1]), int(self.p.pos[0])
        self.assertGreater(int(img[y, x].mean()), 200)          # centro da esfera bem claro
        self.assertEqual(int(img[5, 5].mean()), 60)             # longe dela, nada muda

    def test_emissao_borda_apagada(self):
        em = emissao_rasengan(60, 0.3, _Vortice(n_riscos=20))
        self.assertLess(float(em[0].max()), 0.01)               # sem quadrado visivel na borda

    def test_espirais_giram(self):
        v = _Vortice(n_riscos=30)
        a, b = emissao_rasengan(60, 0.0, v), emissao_rasengan(60, 0.05, v)
        self.assertGreater(float(np.abs(a - b).mean()), 0.005)  # muda de um quadro para o outro

    def test_riscos_nitidos(self):
        # contraste local alto dentro da esfera (nao e uma mancha lisa)
        em = emissao_rasengan(90, 0.2, _Vortice())
        c = em.shape[0] // 2
        faixa = em[c - 40:c - 20, c - 60:c + 60, 1]
        self.assertGreater(float(np.abs(np.diff(faixa, axis=1)).max()), 0.08)


if __name__ == "__main__":
    unittest.main()


class TestRasenganGruda(unittest.TestCase):
    def _ctx(self, maos, t):
        return types.SimpleNamespace(t=t, dt=1 / 30, est=estado(maos, t), som=_SomFalso(),
                                     qualidade="alta", largura=1280, altura=720)

    def test_continua_ao_girar_a_mao(self):
        p = Rasengan()
        p.ativar(self._ctx([mao_palma_cima()], 0.0))
        t = 0.0
        for incl in list(range(90, -10, -10)) + list(range(0, 180, 15)):   # gira para frente e para baixo
            t += 1 / 30
            self.assertTrue(p.atualizar(self._ctx([mao_palma_cima(inclinacao=incl)], t)))
        self.assertIsNone(p.fim)

    def test_acompanha_movimento_rapido(self):
        p = Rasengan()
        p.ativar(self._ctx([mao_palma_cima(centro=(300, 500))], 0.0))
        t = 0.0
        for x in range(300, 1000, 35):                    # ~1000 px/s
            t += 1 / 30
            p.atualizar(self._ctx([mao_palma_cima(centro=(x, 500))], t))
        self.assertLess(abs(float(p.pos[0]) - x), 40)     # nao ficou para tras

    def test_tamanho_nao_encolhe_ao_deitar(self):
        from app.poderes.rasengan import _tamanho_mao
        em_pe = mao(escala=90)
        deitada = mao(escala=90)
        deitada.pts = deitada.pts.copy()
        deitada.pts[:, 1] = deitada.pts[:, 1] * 0.3 + deitada.pts[:, 1].mean() * 0.7   # achata
        deitada.__dict__.pop("escala", None)
        self.assertGreater(_tamanho_mao(deitada), 0.7 * _tamanho_mao(em_pe))
