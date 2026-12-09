import sys
import types
import unittest
from unittest import mock

import numpy as np

from app.camera_virtual import CameraVirtual


class _CamFalsa:
    def __init__(self, w, h, fps, fmt=None, **kw):
        self.w, self.h, self.enviados, self.device = w, h, [], "Camera de teste"

    def send(self, q):
        assert q.shape == (self.h, self.w, 3)
        self.enviados.append(q.copy())

    def close(self):
        pass


def _modulo_falso(cls=_CamFalsa):
    m = types.ModuleType("pyvirtualcam")
    m.Camera = cls
    m.PixelFormat = types.SimpleNamespace(BGR="bgr")
    return m


class TestCameraVirtual(unittest.TestCase):
    def test_desespelha_e_ajusta_tamanho(self):
        with mock.patch.dict(sys.modules, {"pyvirtualcam": _modulo_falso()}):
            cv = CameraVirtual()
            self.assertTrue(cv.ligar(4, 2, 30))
            q = np.zeros((2, 4, 3), np.uint8)
            q[:, 0] = 255                                 # coluna da esquerda acesa
            cv.enviar(q)
            saiu = cv._cam.enviados[-1]
            self.assertEqual(saiu[0, -1, 0], 255)         # foi para a direita
            cv.enviar(np.zeros((4, 8, 3), np.uint8))      # tamanho diferente: redimensiona
            self.assertEqual(len(cv._cam.enviados), 2)

    def test_sem_obs_explica_o_que_fazer(self):
        def falha(*a, **k):
            raise RuntimeError("no camera found")
        with mock.patch.dict(sys.modules, {"pyvirtualcam": _modulo_falso(falha)}):
            cv = CameraVirtual()
            self.assertFalse(cv.ligar(640, 360))
            self.assertFalse(cv.ativa)
            self.assertIn("OBS", cv.erro)
            cv.enviar(np.zeros((360, 640, 3), np.uint8))  # nao quebra desligada


if __name__ == "__main__":
    unittest.main()
