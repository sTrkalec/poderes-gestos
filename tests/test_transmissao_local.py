import http.client
import json
import unittest

import cv2
import numpy as np

from app.transmissao_local import TransmissaoLocal


class TestTransmissaoLocal(unittest.TestCase):
    def setUp(self):
        self.tx = TransmissaoLocal(porta=0)            # porta 0: o sistema sorteia uma livre
        self.assertTrue(self.tx.ligar(), self.tx.erro)
        self.addCleanup(self.tx.desligar)

    def _conexao(self):
        c = http.client.HTTPConnection("127.0.0.1", self.tx.porta, timeout=5)
        self.addCleanup(c.close)
        return c

    def _quadro(self):
        q = np.zeros((48, 64, 3), np.uint8)
        q[:, :8] = (0, 0, 255)                         # faixa vermelha na esquerda
        return q

    def test_quadro_jpg_desespelhado(self):
        self.tx.enviar(self._quadro())
        c = self._conexao()
        c.request("GET", "/quadro.jpg")
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        self.assertEqual(r.getheader("Content-Type"), "image/jpeg")
        img = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(img.shape, (48, 64, 3))
        self.assertGreater(img[24, -3, 2], 200)        # a faixa foi para a direita
        self.assertLess(img[24, 3, 2], 50)

    def test_sem_quadro_ainda(self):
        c = self._conexao()
        c.request("GET", "/quadro.jpg")
        self.assertEqual(c.getresponse().status, 503)

    def test_status(self):
        self.tx.enviar(self._quadro())
        c = self._conexao()
        c.request("GET", "/status")
        dados = json.loads(c.getresponse().read())
        self.assertEqual((dados["largura"], dados["altura"], dados["quadro"]), (64, 48, 1))

    def test_stream_mjpeg(self):
        self.tx.enviar(self._quadro())
        c = self._conexao()
        c.request("GET", "/stream")
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        self.assertIn("multipart/x-mixed-replace", r.getheader("Content-Type"))
        cabecalho = b""
        while not cabecalho.endswith(b"\r\n\r\n"):
            cabecalho += r.read(1)
        self.assertIn(b"--quadro", cabecalho)
        tamanho = int(cabecalho.split(b"Content-Length: ")[1].split(b"\r\n")[0])
        jpeg = r.read(tamanho)
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))   # assinatura de JPEG
        c.close()

    def test_cors_so_para_sites_permitidos(self):
        self.tx.enviar(self._quadro())
        for origem, esperado in (("https://meet.google.com", "https://meet.google.com"),
                                 ("https://site-qualquer.com", None)):
            c = self._conexao()
            c.request("GET", "/quadro.jpg", headers={"Origin": origem})
            r = c.getresponse()
            r.read()
            self.assertEqual(r.getheader("Access-Control-Allow-Origin"), esperado)

    def test_porta_ocupada_explica_o_erro(self):
        outra = TransmissaoLocal(porta=self.tx.porta)
        self.assertFalse(outra.ligar())
        self.assertIn("em uso", outra.erro)

    def test_desligar_libera_a_porta(self):
        porta = self.tx.porta
        self.tx.desligar()
        self.assertFalse(self.tx.ativa)
        nova = TransmissaoLocal(porta=porta)
        self.assertTrue(nova.ligar(), nova.erro)
        nova.desligar()


if __name__ == "__main__":
    unittest.main()
