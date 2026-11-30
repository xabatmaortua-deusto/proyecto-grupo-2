"""Tests de la corrección de lente de bandeja.py con una distorsión conocida."""

import cv2
import numpy as np

from signos_fichas.bandeja import (calcular_homografia, cargar_calibracion, corregir_lente,
                                   detectar_aruco, px_a_mm)
from signos_fichas.sinteticas import generar

CALIBRACION = {'k1': 0.15, 'k2': 0.05}  # más que la ELP de clase (0,06 y 0,02) para que se note


def distorsionar(imagen, k1, k2):
    """Simula la lente: cada píxel deformado viene del punto que da LensModel.undistort."""
    alto, ancho = imagen.shape[:2]
    centro = np.float32([ancho / 2, alto / 2])
    semidiagonal = np.hypot(ancho, alto) / 2
    filas, columnas = np.indices((alto, ancho), np.float32)
    v = (np.dstack([columnas, filas]) - centro) / semidiagonal
    r2 = (v ** 2).sum(axis=2, keepdims=True)
    mapa = (centro + semidiagonal * v * (1 + k1 * r2 + k2 * r2 ** 2)).astype(np.float32)
    return cv2.remap(imagen, mapa[..., 0], mapa[..., 1], cv2.INTER_LINEAR)


def error_mm(imagen, verdad):
    """Error máximo (mm) al pasar a mm los centros reales de las fichas."""
    mm = np.array([[f['x'], f['y']] for f in verdad['fichas']])
    px = cv2.perspectiveTransform(mm.reshape(-1, 1, 2), np.array(verdad['h_mm_a_px']))
    homografia = calcular_homografia(detectar_aruco(imagen))
    return np.linalg.norm(px_a_mm(homografia, px.reshape(-1, 2)) - mm, axis=1).max()


def test_corregir_lente_quita_la_distorsion():
    imagen, verdad = generar(1)
    deformada = distorsionar(imagen, **CALIBRACION)
    assert error_mm(deformada, verdad) > 2.0  # sin corregir, la lente se nota en mm
    assert error_mm(corregir_lente(deformada, CALIBRACION), verdad) < 1.0


def test_sin_calibracion_no_cambia_nada(tmp_path):
    imagen, _ = generar(2)
    assert cargar_calibracion(str(tmp_path / 'no_existe.json')) is None
    assert corregir_lente(imagen, None) is imagen
