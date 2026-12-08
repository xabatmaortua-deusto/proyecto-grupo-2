"""Tests del reconocimiento facial mediante MediaPipe (K2).

Las pruebas geométricas no necesitan cámara ni modelo entrenado.

Uso: python3 -m pytest test/test_cara_dl.py -v
"""
import math

import numpy as np
import pytest

from signos_gestos.dl.cara import (
    OJO_DERECHO,
    OJO_IZQUIERDO,
    apertura_ojo,
    angulo_ojos,
    clasificar_cara,
    estado_cara,
)


def test_ojo_abierto():
    puntos = [(0, 0), (40, 0), (20, -6), (20, 6)]

    assert apertura_ojo(puntos, (0, 1, 2, 3)) == pytest.approx(0.30)


def test_ojo_cerrado():
    puntos = [(0, 0), (40, 0), (20, -1), (20, 1)]

    assert apertura_ojo(puntos, (0, 1, 2, 3)) == pytest.approx(0.05)


def test_anchura_cero():
    puntos = [(0, 0)] * 4

    assert apertura_ojo(puntos, (0, 1, 2, 3)) == 0.0


def test_cabeza_recta():
    puntos = [(0, 0)] * 478

    puntos[OJO_DERECHO[0]] = (10, 20)
    puntos[OJO_DERECHO[1]] = (30, 20)
    puntos[OJO_IZQUIERDO[0]] = (60, 20)
    puntos[OJO_IZQUIERDO[1]] = (80, 20)

    assert angulo_ojos(puntos) == pytest.approx(0)


def test_angulo_cabeza_inclinada():
    puntos = [(0, 0)] * 478

    puntos[OJO_DERECHO[0]] = (10, 20)
    puntos[OJO_DERECHO[1]] = (30, 20)
    puntos[OJO_IZQUIERDO[0]] = (60, 45)
    puntos[OJO_IZQUIERDO[1]] = (80, 45)

    esperado = math.degrees(math.atan2(25, 50))

    assert angulo_ojos(puntos) == pytest.approx(esperado)


def test_cara_normal():
    assert clasificar_cara(0.30, 0.30, 0) == 'normal'


def test_guino_derecho():
    assert clasificar_cara(0.05, 0.30, 0) == 'guino'


def test_guino_izquierdo():
    assert clasificar_cara(0.30, 0.05, 0) == 'guino'


def test_ojos_cerrados():
    assert clasificar_cara(0.05, 0.05, 0) == 'ojos_cerrados'


def test_cabeza_inclinada():
    assert clasificar_cara(0.30, 0.30, 25) == 'inclinada'


def test_cabeza_inclinada_otro_lado():
    assert clasificar_cara(0.30, 0.30, -25) == 'inclinada'


def test_prioridad_inclinacion():
    assert clasificar_cara(0.05, 0.05, 25) == 'inclinada'


def test_imagen_none():
    assert estado_cara(None) == 'sin_cara'


def test_imagen_vacia():
    imagen = np.empty((0, 0, 3), dtype=np.uint8)

    assert estado_cara(imagen) == 'sin_cara'

def test_imagen_sin_cara():
    pytest.importorskip('mediapipe')

    imagen = np.zeros((480, 640, 3), dtype=np.uint8)

    assert estado_cara(imagen) == 'sin_cara'