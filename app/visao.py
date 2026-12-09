"""Deteccao com MediaPipe Tasks: maos, rosto e segmentacao de pessoa.

Usamos o modo VIDEO (chamada sincrona ``detect_for_video``), que aproveita o
rastreamento entre quadros e e mais leve que detectar do zero a cada quadro.
A imagem e reduzida antes de entrar no MediaPipe: o modelo redimensiona
internamente de qualquer jeito, entao mandar 1280x720 so gasta conversao.
"""
from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mpv

from .maos import Mao, Rosto, rosto_da_malha
from .modelos import caminho_modelo

LARGURA_DETECCAO = 640


class Visao:
    def __init__(self, num_maos: int = 2):
        modo = mpv.RunningMode.VIDEO
        self._maos = mpv.HandLandmarker.create_from_options(mpv.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(caminho_modelo("maos"))),
            running_mode=modo, num_hands=num_maos,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5))
        self._rosto = mpv.FaceDetector.create_from_options(mpv.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(caminho_modelo("rosto"))),
            running_mode=modo, min_detection_confidence=0.5))
        self._seg = mpv.ImageSegmenter.create_from_options(mpv.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(caminho_modelo("segmentacao"))),
            running_mode=modo, output_confidence_masks=True, output_category_mask=False))
        self._malha = None              # FaceLandmarker: criado so quando um poder precisar
        self._ts = {"maos": -1, "rosto": -1, "seg": -1, "malha": -1}
        self._img_mp = None
        self._img_id = None
        self._escala = 1.0

    # Cada tarefa exige timestamps estritamente crescentes.
    def _ts_para(self, tarefa: str, t_ms: int) -> int:
        t_ms = max(t_ms, self._ts[tarefa] + 1)
        self._ts[tarefa] = t_ms
        return t_ms

    def _imagem(self, frame_bgr: np.ndarray) -> mp.Image:
        if self._img_id is not id(frame_bgr) or self._img_mp is None:
            h, w = frame_bgr.shape[:2]
            self._escala = LARGURA_DETECCAO / w
            peq = cv2.resize(frame_bgr, (LARGURA_DETECCAO, int(h * self._escala)),
                             interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(peq, cv2.COLOR_BGR2RGB)
            self._img_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            self._img_id = id(frame_bgr)
        return self._img_mp

    def maos(self, frame_bgr: np.ndarray, t_ms: int) -> list[Mao]:
        h, w = frame_bgr.shape[:2]
        res = self._maos.detect_for_video(self._imagem(frame_bgr), self._ts_para("maos", t_ms))
        saida = []
        for i, lm in enumerate(res.hand_landmarks):
            pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
            mundo = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[i]],
                             dtype=np.float32)
            cat = res.handedness[i][0]
            saida.append(Mao(pts=pts, mundo=mundo, lado=cat.category_name, score=cat.score))
        return saida

    def rosto(self, frame_bgr: np.ndarray, t_ms: int) -> Rosto | None:
        h, w = frame_bgr.shape[:2]
        res = self._rosto.detect_for_video(self._imagem(frame_bgr), self._ts_para("rosto", t_ms))
        if not res.detections:
            return None
        d = max(res.detections, key=lambda d: d.bounding_box.width)
        bb = d.bounding_box
        s = 1.0 / self._escala
        kp = [np.array([k.x * w, k.y * h], dtype=np.float32) for k in d.keypoints]
        # ordem do BlazeFace: olho dir, olho esq, nariz, boca, orelha dir, orelha esq
        return Rosto(caixa=(int(bb.origin_x * s), int(bb.origin_y * s),
                            int(bb.width * s), int(bb.height * s)),
                     olho_dir=kp[0], olho_esq=kp[1], nariz=kp[2], boca=kp[3],
                     score=d.categories[0].score if d.categories else 1.0)

    def malha(self, frame_bgr: np.ndarray, t_ms: int) -> Rosto | None:
        """Rosto pela malha de 478 pontos: inclui o contorno da boca e quanto ela abriu."""
        if self._malha is None:
            self._malha = mpv.FaceLandmarker.create_from_options(mpv.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(caminho_modelo("malha"))),
                running_mode=mpv.RunningMode.VIDEO, num_faces=1,
                min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5))
        h, w = frame_bgr.shape[:2]
        res = self._malha.detect_for_video(self._imagem(frame_bgr), self._ts_para("malha", t_ms))
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]
        p = np.array([[q.x * w, q.y * h] for q in lm], dtype=np.float32)
        return rosto_da_malha(p)

    def mascara(self, frame_bgr: np.ndarray, t_ms: int) -> np.ndarray:
        """Mascara float32 0..1 (1 = pessoa) no tamanho de deteccao (nao no do quadro)."""
        res = self._seg.segment_for_video(self._imagem(frame_bgr), self._ts_para("seg", t_ms))
        m = res.confidence_masks[0].numpy_view()
        return np.ascontiguousarray(m.squeeze()).astype(np.float32)

    def fechar(self):
        for tarefa in (self._maos, self._rosto, self._seg, self._malha):
            try:
                tarefa.close()
            except Exception:
                pass
