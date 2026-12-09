"""Medidas com pontos 3D de uma mao REAL (MediaPipe), para nao depender so das sinteticas.

Os numeros vieram de uma foto do Gabriel com a mao aberta e a palma de frente
para a camera (09/12/2026), ja espelhada como o app faz. Sao so as coordenadas
3D da mao (metros), sem imagem. As maos sinteticas tinham a regra do lado da
palma invertida e os testes passavam mesmo assim; este teste pega esse erro.
"""
import unittest

import numpy as np

from app.gestos import poses
from app.maos import EstadoMaos, Mao

# mao rotulada "Left", palma de frente para a camera, dedos abertos para cima
MUNDO_PALMA_FRENTE = np.array([
    [0.0193, 0.0816, 0.0599], [-0.0125, 0.0681, 0.0292], [-0.0347, 0.0637, 0.0108],
    [-0.0592, 0.0573, -0.0188], [-0.0829, 0.0467, -0.0398], [-0.0301, 0.0051, -0.0013],
    [-0.0360, -0.0222, -0.0161], [-0.0410, -0.0379, -0.0308], [-0.0446, -0.0437, -0.0656],
    [-0.0058, -0.0043, 0.0032], [-0.0088, -0.0400, -0.0132], [-0.0161, -0.0536, -0.0412],
    [-0.0204, -0.0698, -0.0649], [0.0198, -0.0060, 0.0017], [0.0194, -0.0297, -0.0161],
    [0.0158, -0.0444, -0.0409], [0.0099, -0.0538, -0.0649], [0.0372, 0.0102, 0.0031],
    [0.0509, -0.0082, -0.0030], [0.0554, -0.0228, -0.0197], [0.0582, -0.0304, -0.0405],
], np.float32)


def _mao_real(lado="Left", espelhar_x=False):
    mundo = MUNDO_PALMA_FRENTE.copy()
    if espelhar_x:
        mundo[:, 0] *= -1
    # 2D aproximado: projecao do 3D (so para direcao/escala; a palma usa o 3D)
    pts = mundo[:, :2] * 4000 + np.array([640, 400], np.float32)
    return Mao(pts=pts, mundo=mundo, lado=lado)


class TestMaoReal(unittest.TestCase):
    def test_palma_de_frente_e_reconhecida(self):
        m = _mao_real()
        self.assertTrue(m.palma_para_camera, m.normal_palma)

    def test_costas_da_mao_nao(self):
        # mesma geometria com o rotulo trocado = costas da mao para a camera
        self.assertFalse(_mao_real(lado="Right").palma_para_camera)

    def test_mao_direita_espelhada_tambem(self):
        self.assertTrue(_mao_real(lado="Right", espelhar_x=True).palma_para_camera)

    def test_rasengan_dispara_com_mao_real(self):
        est = EstadoMaos([_mao_real()], 0.0, 1280, 720)
        self.assertIn("palma_frente", poses.ativas(est))
        est_costas = EstadoMaos([_mao_real(lado="Right")], 0.0, 1280, 720)
        self.assertNotIn("palma_frente", poses.ativas(est_costas))


if __name__ == "__main__":
    unittest.main()
