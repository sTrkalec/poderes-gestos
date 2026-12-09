"""Leitura da webcam numa thread separada.

A thread fica sempre com o quadro mais recente; o laco principal nunca espera
a camera e nunca processa quadro atrasado (menos latencia).
"""
from __future__ import annotations

import platform
import threading
import time

import cv2
import numpy as np


class Camera:
    def __init__(self, indice: int = 0, largura: int = 1280, altura: int = 720, fps: int = 30):
        backend = cv2.CAP_ANY
        if platform.system() == "Windows":
            backend = cv2.CAP_DSHOW          # abre bem mais rapido que o MSMF no Windows
        elif platform.system() == "Darwin":
            backend = cv2.CAP_AVFOUNDATION
        self.cap = cv2.VideoCapture(indice, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(indice)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, largura)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, altura)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self._quadro: np.ndarray | None = None
        self._num = 0
        self._lock = threading.Lock()
        self._rodando = self.cap.isOpened()
        self._thread = threading.Thread(target=self._laco, daemon=True)
        if self._rodando:
            self._thread.start()

    @property
    def aberta(self) -> bool:
        return self._rodando

    def _laco(self):
        falhas = 0
        while self._rodando:
            ok, q = self.cap.read()
            if not ok:
                falhas += 1
                if falhas > 100:
                    self._rodando = False
                time.sleep(0.01)
                continue
            falhas = 0
            with self._lock:
                self._quadro = q
                self._num += 1

    def ler(self, ultimo_num: int = -1, espera: float = 1.0) -> tuple[np.ndarray | None, int]:
        """Devolve (quadro, numero). Espera um quadro mais novo que ``ultimo_num``."""
        limite = time.time() + espera
        while time.time() < limite:
            with self._lock:
                if self._quadro is not None and self._num != ultimo_num:
                    return self._quadro, self._num
            if not self._rodando:
                break
            time.sleep(0.002)
        with self._lock:
            return self._quadro, self._num

    def fechar(self):
        self._rodando = False
        if self._thread.is_alive():
            self._thread.join(timeout=1)
        self.cap.release()
