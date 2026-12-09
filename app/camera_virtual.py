"""Camera virtual: manda a imagem com os efeitos para o Meet, Zoom, Discord, Teams etc.

Usa o ``pyvirtualcam``, que no macOS escreve na camera virtual do OBS Studio (30 ou
mais novo). O OBS precisa estar instalado e a camera virtual dele ter sido iniciada
uma vez ("Iniciar camera virtual"); depois disso o app nem precisa do OBS aberto.
No site de video, escolha a camera "OBS Virtual Camera".

A imagem do app e espelhada (como um espelho, para os gestos ficarem naturais).
Uma webcam normal NAO e espelhada: o site espelha so a sua previa. Por isso, por
padrao, a imagem e desespelhada antes de sair; assim quem esta na chamada ve voce
do jeito certo.
"""
from __future__ import annotations

import cv2
import numpy as np

AJUDA_OBS = ("Câmera virtual não encontrada: instale o OBS Studio 30+, abra-o e clique uma "
             "vez em \"Iniciar câmera virtual\". Passo a passo no README.")


class CameraVirtual:
    def __init__(self, desespelhar: bool = True):
        self.desespelhar = desespelhar
        self._cam = None
        self._tam: tuple[int, int] | None = None
        self.erro: str | None = None
        self.nome: str = ""

    @property
    def ativa(self) -> bool:
        return self._cam is not None

    def ligar(self, largura: int, altura: int, fps: float = 30) -> bool:
        """Abre a camera virtual. Em caso de erro devolve False e explica em ``erro``."""
        self.desligar()
        try:
            import pyvirtualcam
            from pyvirtualcam import PixelFormat
        except ImportError:
            self.erro = "Falta a biblioteca pyvirtualcam: rode pip install -r requirements.txt"
            return False
        try:
            self._cam = pyvirtualcam.Camera(largura, altura, fps, fmt=PixelFormat.BGR)
        except Exception as e:                     # OBS ausente, antigo ou camera nao iniciada
            self._cam = None
            self.erro = AJUDA_OBS
            print(f"[camera virtual] detalhe: {e}")
            return False
        self._tam = (largura, altura)
        self.nome = getattr(self._cam, "device", "") or "OBS Virtual Camera"
        self.erro = None
        return True

    def enviar(self, quadro: np.ndarray):
        if self._cam is None:
            return
        if (quadro.shape[1], quadro.shape[0]) != self._tam:
            quadro = cv2.resize(quadro, self._tam, interpolation=cv2.INTER_AREA)
        if self.desespelhar:
            quadro = cv2.flip(quadro, 1)
        try:
            self._cam.send(np.ascontiguousarray(quadro))
        except Exception as e:                     # camera fechada por fora (ex.: OBS)
            self.erro = f"A câmera virtual parou: {e}"
            self.desligar()

    def desligar(self):
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
        self._cam = None
