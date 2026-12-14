"""Tests del paso de la bandeja al marco world del robot (bandeja_a_world)."""

import math

import pytest

from signos_fichas.bandeja import (ANCHO_MM, bandeja_a_world, CENTROS_MM,
                                   colocacion_desde_aruco, FONDO_MM)

ARUCO_0 = (-0.25, 0.30)  # m, de ejemplo


def test_aruco_alineado_con_x():
    # Bandeja con el 0 -> 1 hacia +X de world: el 1 queda a la derecha y el 2 hacia -Y
    # (la Y de la imagen va hacia abajo: es la reflexión)
    x1, y1, _ = bandeja_a_world(*CENTROS_MM[1], 0.0, ARUCO_0, 0.0)
    assert (x1, y1) == pytest.approx((-0.25 + ANCHO_MM / 1000, 0.30))
    x2, y2, _ = bandeja_a_world(*CENTROS_MM[2], 0.0, ARUCO_0, 0.0)
    assert (x2, y2) == pytest.approx((-0.25, 0.30 - FONDO_MM / 1000))


def test_aruco_girado_90():
    # El 0 -> 1 hacia +Y de world: el 1 queda hacia +Y y el 2 hacia +X
    x1, y1, _ = bandeja_a_world(*CENTROS_MM[1], 0.0, ARUCO_0, math.pi / 2)
    assert (x1, y1) == pytest.approx((-0.25, 0.30 + ANCHO_MM / 1000))
    x2, y2, _ = bandeja_a_world(*CENTROS_MM[2], 0.0, ARUCO_0, math.pi / 2)
    assert (x2, y2) == pytest.approx((-0.25 + FONDO_MM / 1000, 0.30))


def test_theta_de_una_ficha_derecha():
    # Ficha derecha en la imagen: la parte de arriba de la letra apunta a -Y de la bandeja
    # (theta = -90°). Con el 0 -> 1 hacia +X de world, en world apunta a +Y (90°).
    _, _, theta = bandeja_a_world(100.0, 100.0, -math.pi / 2, ARUCO_0, 0.0)
    assert theta == pytest.approx(math.pi / 2)


@pytest.mark.parametrize('angulo_0_1', [0.0, 0.7, 2.0, -2.5])
@pytest.mark.parametrize('theta', [0.0, 1.0, -2.0, 3.0])
def test_theta_apunta_donde_se_mueve_la_ficha(angulo_0_1, theta):
    # Moverse 10 mm en la dirección theta en la bandeja tiene que ser moverse en la dirección
    # theta_world en world: así se comprueba la reflexión para cualquier giro
    x0, y0, theta_w = bandeja_a_world(50.0, 60.0, theta, ARUCO_0, angulo_0_1)
    x1, y1, _ = bandeja_a_world(50.0 + 10 * math.cos(theta), 60.0 + 10 * math.sin(theta),
                                theta, ARUCO_0, angulo_0_1)
    assert math.atan2(y1 - y0, x1 - x0) == pytest.approx(theta_w)


def test_colocacion_desde_los_aruco_medidos():
    # Simula B3: la pinza mide los centros de los ArUco 0 y 1 en world
    angulo = 0.4
    centro_1 = bandeja_a_world(*CENTROS_MM[1], 0.0, ARUCO_0, angulo)[:2]
    aruco_0, angulo_0_1 = colocacion_desde_aruco(ARUCO_0, centro_1)
    assert aruco_0 == pytest.approx(ARUCO_0)
    assert angulo_0_1 == pytest.approx(angulo)
