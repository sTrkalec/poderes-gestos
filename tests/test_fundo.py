"""Testes do fundo limpo: apagar a pessoa sem mancha quando a camera muda a exposicao."""
import unittest

import cv2
import numpy as np

from app.fundo import Fundo, preparar_mascara


def _cena():
    rng = np.random.default_rng(1)
    h, w = 360, 640
    y, x = np.mgrid[0:h, 0:w]
    fundo = np.stack([60 + 100 * x / w, 80 + 50 * y / h, 120 - 40 * x / w], -1)
    fundo += rng.normal(0, 1.5, fundo.shape)
    fundo = np.clip(fundo, 0, 255).astype(np.uint8)
    # "pessoa": elipse no meio
    m_peq = np.zeros((180, 320), np.float32)
    cv2.ellipse(m_peq, (160, 110), (45, 80), 0, 0, 360, 1.0, -1)
    return fundo, m_peq


class TestFundo(unittest.TestCase):
    def test_compensa_exposicao(self):
        fundo, m_peq = _cena()
        f = Fundo()
        for _ in range(5):
            f.acumular(fundo)
        f.concluir_captura()
        # a camera ficou 15% mais clara e um pouco mais quente depois que a pessoa voltou
        atual_fundo = np.clip(fundo.astype(np.float32) * [1.05, 1.15, 1.25], 0, 255).astype(np.uint8)
        h, w = fundo.shape[:2]
        mascara = preparar_mascara(m_peq, w, h)
        quadro = atual_fundo.copy()
        quadro[mascara > 0.5] = (30, 40, 200)                  # a pessoa
        dentro = mascara > 0.99

        sem = quadro.copy()
        f.apagar(sem, mascara, 1.0)
        com = quadro.copy()
        f.apagar(com, mascara, 1.0, ganho=f.correcao_luz(quadro, m_peq))

        erro_sem = np.abs(sem[dentro].astype(float) - atual_fundo[dentro]).mean()
        erro_com = np.abs(com[dentro].astype(float) - atual_fundo[dentro]).mean()
        self.assertGreater(erro_sem, 10)        # sem correcao: mancha visivel
        self.assertLess(erro_com, 4)            # com correcao: some na imagem

    def test_atualizacao_nao_absorve_a_pessoa(self):
        fundo, m_peq = _cena()
        f = Fundo()
        f.acumular(fundo)
        f.concluir_captura()
        h, w = fundo.shape[:2]
        mascara = preparar_mascara(m_peq, w, h, dilatar=17, limiar=0.12)
        quadro = fundo.copy()
        quadro[mascara > 0.05] = (0, 0, 255)
        for _ in range(60):
            f.atualizar(quadro, mascara, taxa=0.2)
        borda = (mascara > 0.01) & (mascara < 0.5)
        diff = np.abs(f.placa[borda] - fundo[borda].astype(np.float32)).mean()
        self.assertLess(diff, 2)

    def test_caixa_cobre_toda_a_mascara(self):
        """Regressao: a caixa de processamento nao pode cortar a mascara (borda reta)."""
        from app.contexto import _caixa_da_mascara
        _, m_peq = _cena()
        m = preparar_mascara(m_peq, 640, 360, dilatar=17, suavizar=5.0, limiar=0.12)
        x, y, w, h = _caixa_da_mascara(m, margem=24)
        fora = m.copy()
        fora[max(0, y):y + h, max(0, x):x + w] = 0
        self.assertEqual(float(fora.max()), 0.0)


if __name__ == "__main__":
    unittest.main()
