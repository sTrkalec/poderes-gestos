"""Localiza (e, se faltar, baixa) os modelos do MediaPipe Tasks.

O MediaPipe 1.x nao traz mais ``mp.solutions``; cada tarefa (maos, rosto,
segmentacao) usa um arquivo de modelo ``.task``/``.tflite`` separado.
No executavel os modelos ja vao empacotados; rodando do codigo eles ficam em
``models/`` e sao baixados na primeira execucao se nao existirem.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

from .caminhos import pasta_dados, recurso

_BASE = "https://storage.googleapis.com/mediapipe-models"
MODELOS = {
    "maos": ("hand_landmarker.task",
             f"{_BASE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"),
    "rosto": ("blaze_face_short_range.tflite",
              f"{_BASE}/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"),
    # malha do rosto (478 pontos): contorno dos labios para saber se a boca esta aberta
    "malha": ("face_landmarker.task",
              f"{_BASE}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"),
    "segmentacao": ("selfie_segmenter.tflite",
                    f"{_BASE}/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"),
}


def caminho_modelo(chave: str) -> Path:
    nome, url = MODELOS[chave]
    for candidato in (recurso("models", nome), pasta_dados() / "models" / nome):
        if candidato.exists() and candidato.stat().st_size > 0:
            return candidato
    destino = recurso("models", nome)
    try:
        destino.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        destino = pasta_dados() / "models" / nome
        destino.parent.mkdir(parents=True, exist_ok=True)
    print(f"[modelos] baixando {nome} ...")
    tmp = destino.with_suffix(".parcial")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(destino)
    return destino
