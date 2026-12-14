"""Tests de la corrección de lente de bandeja.py con una cámara de distorsión conocida."""

import cv2
import numpy as np

from signos_fichas.bandeja import (calcular_homografia, cargar_calibracion, corregir_lente,
                                   detectar_aruco, esquinas_mm, px_a_mm)
from signos_fichas.calibracion import CalibracionCamara
from signos_fichas.sinteticas import generar

# Cámara de ejemplo, con la distorsión de barril de una lente gran angular como la ELP
MATRIZ = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 480.0], [0.0, 0.0, 1.0]])
DISTORSION = np.array([-0.3, 0.1, 0.0, 0.0, 0.0])


def distorsionar(imagen):
    """Simula la lente: cada píxel deformado viene del punto sin distorsión que da OpenCV."""
    alto, ancho = imagen.shape[:2]
    filas, columnas = np.indices((alto, ancho), np.float32)
    puntos = np.dstack([columnas, filas]).reshape(-1, 1, 2)
    sin_distorsion = cv2.undistortPoints(puntos, MATRIZ, DISTORSION, P=MATRIZ)
    mapa = sin_distorsion.reshape(alto, ancho, 2)
    return cv2.remap(imagen, mapa[..., 0], mapa[..., 1], cv2.INTER_LINEAR)


def error_aruco_3_mm(imagen):
    """Error (mm) del ArUco 3 con la homografía de los otros tres: crece con la distorsión."""
    esquinas = detectar_aruco(imagen)
    homografia = calcular_homografia({i: esquinas[i] for i in (0, 1, 2)})
    return np.linalg.norm(px_a_mm(homografia, esquinas[3]) - esquinas_mm(3), axis=1).max()


def test_corregir_lente_quita_la_distorsion():
    imagen, _ = generar(1)
    deformada = distorsionar(imagen)
    calibracion = CalibracionCamara((imagen.shape[1], imagen.shape[0]), MATRIZ, DISTORSION, 1.0)
    # Sin corregir, el ArUco 3 sale ~10 mm desviado; corregida, ~1 mm, como sin distorsión
    assert error_aruco_3_mm(deformada) > 5.0
    assert error_aruco_3_mm(corregir_lente(deformada, calibracion)) < 2.0


def test_sin_calibracion_no_cambia_nada(tmp_path):
    imagen, _ = generar(2)
    assert cargar_calibracion(str(tmp_path / 'no_existe.yaml')) is None
    assert corregir_lente(imagen, None) is imagen
