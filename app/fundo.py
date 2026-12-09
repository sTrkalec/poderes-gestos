"""Fundo limpo ("clean plate") e apagamento da pessoa.

1. Captura: a pessoa sai do quadro por alguns segundos e tiramos a media dos
   quadros (a media remove ruido da camera).
2. Atualizacao continua: onde a segmentacao diz que NAO tem pessoa, o fundo e
   misturado devagar com a imagem atual. Assim mudancas de luz nao deixam um
   "fantasma" retangular quando a pessoa some.
3. Apagar: ``img = img*(1-m) + fundo*m``, com ``m`` = mascara da pessoa
   suavizada e multiplicada pela quantidade de invisibilidade.
"""
from __future__ import annotations

import cv2
import numpy as np


class Fundo:
    def __init__(self):
        self.placa: np.ndarray | None = None   # float32 BGR
        self._placa_u8: np.ndarray | None = None
        self.foto: np.ndarray | None = None    # a foto capturada, intacta (uint8)
        self._acum: np.ndarray | None = None
        self._n = 0

    @property
    def pronto(self) -> bool:
        return self.placa is not None

    # ------------------------------------------------------------ captura
    def iniciar_captura(self):
        self._acum = None
        self._n = 0

    def acumular(self, frame: np.ndarray):
        f = frame.astype(np.float32)
        self._acum = f if self._acum is None or self._acum.shape != f.shape else self._acum + f
        self._n += 1

    def concluir_captura(self) -> bool:
        if self._acum is None or self._n == 0:
            return False
        self.placa = self._acum / self._n
        self.foto = np.clip(self.placa, 0, 255).astype(np.uint8)
        self._placa_u8 = None
        self._acum = None
        return True

    # ------------------------------------------------------------ atualizacao
    def atualizar(self, frame: np.ndarray, mascara: np.ndarray, taxa: float = 0.08):
        """Mistura o quadro no fundo onde nao ha pessoa (mascara no tamanho do quadro)."""
        if self.placa is None or self.placa.shape != frame.shape:
            return
        livre = (mascara < 0.05).astype(np.uint8)
        livre = cv2.erode(livre, np.ones((21, 21), np.uint8))
        # placa = placa*(1-taxa) + frame*taxa, so onde livre=1 (nativo do OpenCV, rapido)
        cv2.accumulateWeighted(frame, self.placa, taxa, mask=livre)
        self._placa_u8 = None

    # ------------------------------------------------------------ apagar
    def correcao_luz(self, frame: np.ndarray, mascara_peq: np.ndarray) -> np.ndarray | None:
        """Mapa de ganho (por canal) que leva o fundo guardado a luz ATUAL da camera.

        A webcam muda exposicao e balanco de branco sozinha (principalmente
        quando voce sai e volta). Medimos a razao quadro/fundo nas areas sem
        pessoa e espalhamos para dentro da silhueta com uma "convolucao
        normalizada" (media ponderada so pelos pixels validos).
        """
        if self.placa is None or self.placa.shape != frame.shape:
            return None
        pw, ph = 160, max(9, int(160 * frame.shape[0] / frame.shape[1]))
        f = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
        b = cv2.resize(self.placa, (pw, ph), interpolation=cv2.INTER_AREA)
        # exclui uma margem folgada em volta do corpo (cabelo, contorno, sombra proxima)
        perto = cv2.dilate(mascara_peq, np.ones((25, 25), np.uint8))
        valido = (cv2.resize(perto, (pw, ph), interpolation=cv2.INTER_AREA) < 0.05)
        valido = valido.astype(np.float32)
        razao = np.clip((f + 1) / (b + 1), 0.4, 2.5)
        num = cv2.GaussianBlur(razao * valido[..., None], (0, 0), 14)
        den = cv2.GaussianBlur(valido, (0, 0), 14)[..., None]
        if float(valido.mean()) < 0.02:
            return None
        global_ = (razao * valido[..., None]).sum((0, 1)) / max(valido.sum(), 1)
        peso = np.clip(den * 4, 0, 1)
        ganho = num / np.maximum(den, 1e-4) * peso + global_ * (1 - peso)
        return ganho.astype(np.float32)

    def apagar(self, img: np.ndarray, mascara: np.ndarray, quantidade,
               caixa: tuple[int, int, int, int] | None = None,
               ganho: np.ndarray | None = None) -> None:
        """Substitui a pessoa pelo fundo.

        ``quantidade``: float 0..1 ou array com uma linha por linha da imagem
        (altura,) para efeitos parciais (ex.: manto descendo de cima para baixo).
        ``caixa``: (x, y, w, h) opcional para processar so essa regiao.
        ``ganho``: mapa de ``correcao_luz`` (deixa o fundo com a luz atual).
        """
        if np.isscalar(quantidade) and quantidade <= 0:
            return
        H, W = img.shape[:2]
        x, y, w, h = caixa if caixa else (0, 0, W, H)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            return
        sub = img[y0:y1, x0:x1]
        if self.placa is None or self.placa.shape != img.shape:
            # sem fundo capturado: borra forte a pessoa para nao quebrar o efeito
            fundo = cv2.GaussianBlur(sub, (0, 0), 25)
        else:
            if ganho is not None:
                g = cv2.resize(ganho, (W, H), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
                fundo = self.placa[y0:y1, x0:x1] * g
            else:
                fundo = self.placa[y0:y1, x0:x1].copy()
            # grao da camera: o fundo guardado e uma media, liso demais perto da imagem ao vivo
            fundo += self._grao(x1 - x0, y1 - y0)
            fundo = np.clip(fundo, 0, 255).astype(np.uint8)
        m = mascara[y0:y1, x0:x1]
        if np.isscalar(quantidade):
            m = m * float(quantidade)
        else:
            q = np.asarray(quantidade, np.float32).reshape(-1)[y0:y1]
            m = m * q[:, None]
        m = np.ascontiguousarray(m, dtype=np.float32)
        sub[:] = cv2.blendLinear(sub, np.ascontiguousarray(fundo), 1.0 - m, m)

    def mostrar_foto(self, img: np.ndarray, quantidade: float) -> bool:
        """Troca a imagem inteira pela foto do fundo (transicao suave por ``quantidade``).

        E o jeito mais limpo de sumir por completo: nao depende da mascara, entao
        nao sobra contorno nem mancha. Devolve False se nao ha foto compativel.
        """
        if self.foto is None or self.foto.shape != img.shape:
            return False
        q = float(np.clip(quantidade, 0, 1))
        if q > 0:
            cv2.addWeighted(img, 1 - q, self.foto, q, 0, dst=img)
        return True

    def _grao(self, w: int, h: int) -> np.ndarray:
        if getattr(self, "_ruido", None) is None or self._ruido.shape[0] < h + 64 \
                or self._ruido.shape[1] < w + 64:
            rng = np.random.default_rng(7)
            self._ruido = rng.normal(0, 2.2, (max(h, 720) + 64, max(w, 1280) + 64, 3)) \
                .astype(np.float32)
        ox, oy = np.random.randint(0, 64, 2)
        return self._ruido[oy:oy + h, ox:ox + w]


def preparar_mascara(m_peq: np.ndarray, largura: int, altura: int, dilatar: int = 9,
                     suavizar: float = 4.0, limiar: float = 0.25) -> np.ndarray:
    """Amplia a mascara da segmentacao para o quadro, com borda dilatada e macia."""
    m = m_peq
    if dilatar:
        m = cv2.dilate(m, np.ones((dilatar, dilatar), np.uint8))
    if suavizar:
        m = cv2.GaussianBlur(m, (0, 0), suavizar)
    m = cv2.resize(m, (largura, altura), interpolation=cv2.INTER_LINEAR)
    m = np.clip((m - limiar) / 0.5, 0, 1)
    return m.astype(np.float32)
