"""Tests de las partes de nodo_fichas.py que no necesitan ROS."""

import math

import pytest

from signos_fichas.bandeja import ANCHO_MM, bandeja_a_world, FONDO_MM
from signos_fichas.nodo_fichas import colocacion_de_config, en_la_bandeja, fichas_a_world


def test_colocacion_medida_en_b3():
    config = {'bandeja': {'centro': [-0.18, 0.25], 'aruco_0': [-0.3, 0.4], 'angulo_0_1': 0.1}}
    assert colocacion_de_config(config) == ((-0.3, 0.4), 0.1, True)


def test_colocacion_provisional_deja_la_bandeja_en_su_centro():
    aruco_0, angulo, medida = colocacion_de_config({'bandeja': {'centro': [-0.18, 0.25]}})
    assert not medida and angulo == 0.0
    # El centro de la bandeja (entre los 4 ArUco) tiene que caer en bandeja.centro
    x, y, _ = bandeja_a_world(ANCHO_MM / 2, FONDO_MM / 2, 0.0, aruco_0, angulo)
    assert (x, y) == pytest.approx((-0.18, 0.25))


def test_fichas_a_world():
    fichas = [{'letra': 'B', 'x': 0.0, 'y': 0.0, 'theta': -math.pi / 2, 'confianza': 0.9,
               'angulo': 0.0, 'giro': 1, 'recorte': None}]
    salida = fichas_a_world(fichas, (-0.3, 0.4), 0.0)
    assert salida == [{'letra': 'B', 'x': pytest.approx(-0.3), 'y': pytest.approx(0.4),
                       'theta': pytest.approx(math.pi / 2), 'confianza': pytest.approx(0.9)}]
    assert set(salida[0]) == {'letra', 'x', 'y', 'theta', 'confianza'}  # los campos de Ficha


def test_solo_las_fichas_dentro_de_la_bandeja():
    bandeja = {'centro': [0.14, -0.41], 'ancho': 0.18, 'fondo': 0.27}
    assert en_la_bandeja({'x': 0.20, 'y': -0.30}, bandeja)
    assert not en_la_bandeja({'x': -0.12, 'y': -0.32}, bandeja)  # en la zona de la palabra
