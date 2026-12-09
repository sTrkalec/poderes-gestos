"""Testes de interacao com a fumaca: empurrao com a mao."""
import unittest

import numpy as np

from app.fumaca import Fumaca


class TestEmpurrao(unittest.TestCase):
    def test_mao_empurra_a_fumaca(self):
        f = Fumaca(640, 360, "baixa")
        f.injetar(320, 180, 60, densidade=1.0, calor=0.0)
        f.empuxo = 0.0
        cx0 = _centro_x(f)
        for _ in range(15):
            f.empurrar(260, 180, 80, 900, 0)       # mao passando para a direita
            f.passo(1 / 30)
        self.assertGreater(_centro_x(f) - cx0, 8)


def _centro_x(f):
    d = f.dens
    xs = np.arange(d.shape[1])[None, :]
    return float((d * xs).sum() / d.sum()) * (f.W / f.dw)


if __name__ == "__main__":
    unittest.main()
