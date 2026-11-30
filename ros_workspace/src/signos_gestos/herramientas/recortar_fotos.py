#!/usr/bin/env python3
"""Recorta la mano de las fotos sueltas, para entrenar la red (F4.1) · Responsable: Keltse.

Las fotos (datos/fotos/<LETRA>/<persona>_<fecha>.jpg) no tienen los puntos de MediaPipe guardados,
como las grabaciones de grabar_letras.py. Este script los saca con MediaPipe y hace el MISMO
recorte que extraer_recortes.py (letras_comun.recorte_mano, 224 px y margen del 25 %): la red tiene
que ver en la demo exactamente el mismo tipo de imagen con el que se ha entrenado.

Resultado: datos/recortes_fotos/<LETRA>/<persona>_<fecha>.jpg. Va en una carpeta aparte de
datos/recortes/ porque extraer_recortes.py --rehacer borra las carpetas de datos/recortes/.

Uso, desde la carpeta signos_gestos/ (la del package.xml):
    python herramientas/recortar_fotos.py
"""
import glob
import os
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)     # letras_comun.py sigue en la raíz (pasará a signos_gestos/dl/mano.py)
from letras_comun import MODELO_MANO, descargar_modelo_mano, recorte_mano, reducir  # noqa: E402

ORIGEN = os.path.join(RAIZ, 'datos', 'fotos')
DESTINO = os.path.join(RAIZ, 'datos', 'recortes_fotos')


def leer(ruta):
    """cv2.imread no abre rutas con tildes en Windows: se leen los bytes con NumPy."""
    return cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), cv2.IMREAD_COLOR)


def guardar(ruta, img):
    """Lo mismo para escribir (cv2.imwrite tampoco admite tildes en Windows)."""
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(ruta)


def crear_detector_fotos():
    """HandLandmarker en modo IMAGEN: cada foto se analiza sola, sin seguir la anterior."""
    if not os.path.exists(MODELO_MANO):
        descargar_modelo_mano()
    opciones = vision.HandLandmarkerOptions(
        # bytes y no ruta: MediaPipe no abre rutas con tildes en Windows («Robótica», «Visión»)
        base_options=mpt.BaseOptions(model_asset_buffer=open(MODELO_MANO, 'rb').read()),
        running_mode=vision.RunningMode.IMAGE, num_hands=1, min_hand_detection_confidence=0.5)
    return vision.HandLandmarker.create_from_options(opciones)


def puntos_mano(detector, frame_bgr):
    """Los 21 puntos de la mano en píxeles (array 21 x 3), o None si no hay mano."""
    alto, ancho = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    r = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not r.hand_landmarks:
        return None
    return np.array([[q.x * ancho, q.y * alto, q.z * ancho] for q in r.hand_landmarks[0]],
                    dtype=np.float32)


def main():
    fotos = sorted(glob.glob(os.path.join(ORIGEN, '*', '*.jpg')))
    if not fotos:
        raise SystemExit(f'No hay fotos en {ORIGEN}')
    sin_mano = []
    with crear_detector_fotos() as detector:
        for ruta in fotos:
            # igual que los vídeos: como mucho 720 px de alto antes de detectar y recortar
            frame = reducir(leer(ruta))
            puntos = puntos_mano(detector, frame)
            letra = os.path.basename(os.path.dirname(ruta))
            if puntos is None:
                sin_mano.append(os.path.relpath(ruta, RAIZ))
                continue
            guardar(os.path.join(DESTINO, letra, os.path.basename(ruta)),
                    recorte_mano(frame, puntos))
    print(f'{len(fotos) - len(sin_mano)} de {len(fotos)} fotos recortadas en '
          f'{os.path.relpath(DESTINO, RAIZ)}/')
    if sin_mano:
        print('MediaPipe no ha visto la mano en:\n  ' + '\n  '.join(sin_mano))


if __name__ == '__main__':
    main()
