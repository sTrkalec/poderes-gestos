import unittest

import cv2
import numpy as np

from app.corvo import _preparar_imagem_corvo
from app.poderes.revoada_sombria import _trancos


def _corvo_falso():
    """Silhueta escura virada para a ESQUERDA num fundo quadriculado claro."""
    img = np.full((300, 340, 3), 255, np.uint8)
    for y in range(0, 300, 10):
        for x in range(0, 340, 10):
            if (x // 10 + y // 10) % 2:
                img[y:y + 10, x:x + 10] = 232
    cv2.ellipse(img, (200, 170), (80, 60), -30, 0, 360, (25, 20, 25), -1)
    cv2.circle(img, (250, 60), 35, (25, 20, 25), -1)
    cv2.fillPoly(img, [np.array([[225, 50], [175, 62], [225, 72]])], (60, 58, 60))
    cv2.line(img, (200, 220), (195, 280), (25, 20, 25), 4)
    return img


class TestCorvoDaImagem(unittest.TestCase):
    def test_recorta_fundo_quadriculado(self):
        cor, alfa, info = _preparar_imagem_corvo(_corvo_falso())
        self.assertLess(alfa[0, 0], 0.05)                   # canto e fundo
        cx, cy = info["centro"]
        self.assertGreater(alfa[int(cy), int(cx)], 0.95)    # corpo e corvo

    def test_vira_para_a_direita(self):
        cor, alfa, info = _preparar_imagem_corvo(_corvo_falso())
        # o bico fica a direita do miolo da cabeca depois de padronizar
        ys, xs = np.nonzero(alfa[: alfa.shape[0] // 4] > 0.5)
        self.assertGreater(info["ponta"][0], np.median(xs))


class TestTrancos(unittest.TestCase):
    def test_vai_de_0_a_1_sem_voltar(self):
        ps = [_trancos(u, 5)[0] for u in np.linspace(0, 1, 200)]
        self.assertAlmostEqual(ps[0], 0.0)
        self.assertAlmostEqual(ps[-1], 1.0)
        self.assertTrue(all(b >= a - 1e-9 for a, b in zip(ps, ps[1:])))

    def test_tem_pausas(self):
        ps = [_trancos(u, 5)[0] for u in np.linspace(0, 1, 500)]
        parados = sum(1 for a, b in zip(ps, ps[1:]) if abs(b - a) < 1e-9)
        self.assertGreater(parados, 100)


if __name__ == "__main__":
    unittest.main()
