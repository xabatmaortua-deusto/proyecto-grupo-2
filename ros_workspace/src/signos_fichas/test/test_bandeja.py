"""Tests de bandeja.py con imágenes sintéticas."""

import cv2
import numpy as np
import pytest

from signos_fichas.bandeja import (ANCHO_MM, calcular_homografia, CENTROS_MM, detectar_aruco,
                                   enderezar, esquinas_mm, FONDO_MM, MemoriaAruco, px_a_mm)
from signos_fichas.sinteticas import generar


def centros_reales(verdad):
    """Devuelve los centros reales de las fichas en mm y en píxeles de la imagen."""
    mm = np.array([[f['x'], f['y']] for f in verdad['fichas']])
    px = cv2.perspectiveTransform(mm.reshape(-1, 1, 2), np.array(verdad['h_mm_a_px']))
    return mm, px.reshape(-1, 2)


@pytest.mark.parametrize('semilla', range(5))
def test_centros_de_las_fichas_en_mm(semilla):
    imagen, verdad = generar(semilla)
    esquinas = detectar_aruco(imagen)
    assert sorted(esquinas) == [0, 1, 2, 3]
    mm, px = centros_reales(verdad)
    error = np.linalg.norm(px_a_mm(calcular_homografia(esquinas), px) - mm, axis=1)
    assert error.max() < 1.0  # mm


def test_con_un_aruco_tapado_sigue_funcionando():
    imagen, verdad = generar(7)
    esquinas = detectar_aruco(imagen)
    del esquinas[3]
    mm, px = centros_reales(verdad)
    error = np.linalg.norm(px_a_mm(calcular_homografia(esquinas), px) - mm, axis=1)
    assert error.max() < 2.0  # mm
    assert calcular_homografia({0: esquinas[0], 1: esquinas[1]}) is None


def test_con_un_solo_aruco_si_se_pide():
    # Para datasets con fotos donde solo se ve un ArUco: sus 4 esquinas bastan para el plano,
    # pero a 30 cm de él el error ya es de varios mm (vale para etiquetar, no para el robot)
    imagen, verdad = generar(7)
    esquinas = {2: detectar_aruco(imagen)[2]}
    assert calcular_homografia(esquinas) is None
    mm, px = centros_reales(verdad)
    error = np.linalg.norm(px_a_mm(calcular_homografia(esquinas, minimo=1), px) - mm, axis=1)
    assert error.max() < 8.0  # mm


def test_enderezada_tiene_madera_en_las_fichas():
    imagen, verdad = generar(4)
    ender = enderezar(imagen, calcular_homografia(detectar_aruco(imagen)), px_por_mm=2.0)
    assert ender.shape[:2] == (FONDO_MM * 2, ANCHO_MM * 2)
    fondo = np.median(ender)
    for f in verdad['fichas']:
        # Cuadrado de 6 x 6 mm en el centro de la ficha: casi todo es madera
        u, v = round(f['x'] * 2), round(f['y'] * 2)
        assert np.percentile(ender[v - 6:v + 6, u - 6:u + 6], 75) > fondo + 40


MATRIZ = np.array([[1300.0, 0, 960], [0, 1300, 540], [0, 0, 1]])


def aruco_vistos(ids, rng):
    """Esquinas en px de unos ArUco pegados a mano (giro de 2° y 1 mm) y vistos por la cámara."""
    giro = cv2.Rodrigues(np.radians(rng.uniform(-4, 4, 3)))[0]
    posicion = np.array([-ANCHO_MM / 2, -FONDO_MM / 2, 700.0])

    def ver(mm):
        puntos = np.c_[mm, np.zeros(len(mm))] @ giro.T + posicion
        return (puntos @ MATRIZ.T / puntos[:, 2:])[:, :2]
    esquinas = {}
    for i in ids:
        a = np.radians(rng.uniform(-2, 2))
        torcer = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        mm = (esquinas_mm(i) - CENTROS_MM[i]) @ torcer.T + CENTROS_MM[i] + rng.uniform(-1, 1, 2)
        esquinas[i] = (ver(mm) + rng.normal(0, 0.3, (4, 2))).astype(np.float32)
    return esquinas, ver


@pytest.mark.parametrize('ids', [(0, 1), (1, 3), (0, 1, 2)])
def test_con_pocos_aruco_la_matriz_de_la_camara_reduce_el_error(ids):
    # Donde están las fichas: a la derecha, entre los ArUco 1 y 3
    fichas = np.array([[x, y] for x in (300, 390, 480) for y in (60, 195, 330)], float)
    con, sin = [], []
    for semilla in range(40):
        esquinas, ver = aruco_vistos(ids, np.random.default_rng(semilla))
        for errores, matriz in ((sin, None), (con, MATRIZ)):
            homografia = calcular_homografia(esquinas, 2, matriz)
            error = np.linalg.norm(px_a_mm(homografia, ver(fichas)) - fichas, axis=1)
            errores.append(error.max())
    assert np.mean(con) < 0.6 * np.mean(sin)
    assert np.mean(con) < 5.0  # mm


def test_con_los_cuatro_aruco_la_matriz_no_cambia_nada():
    esquinas, _ = aruco_vistos((0, 1, 2, 3), np.random.default_rng(0))
    np.testing.assert_allclose(calcular_homografia(esquinas, 2, MATRIZ),
                               calcular_homografia(esquinas, 2))


def test_memoria_recuerda_los_aruco_que_tapa_un_reflejo():
    todos, _ = aruco_vistos((0, 1, 2, 3), np.random.default_rng(0))
    memoria = MemoriaAruco()
    assert sorted(memoria.completar({0: todos[0], 1: todos[1]})) == [0, 1]
    memoria.completar(todos)
    completas = memoria.completar({0: todos[0] + 0.4, 1: todos[1]})  # el 2 y el 3, tapados
    assert sorted(completas) == [0, 1, 2, 3]
    np.testing.assert_array_equal(completas[3], todos[3])
    np.testing.assert_array_equal(completas[0], todos[0] + 0.4)  # de los que se ven, lo último


def test_memoria_se_borra_si_se_mueve_la_camara_o_la_bandeja():
    todos, _ = aruco_vistos((0, 1, 2, 3), np.random.default_rng(0))
    memoria = MemoriaAruco()
    memoria.completar(todos)
    assert sorted(memoria.completar({0: todos[0] + 10, 1: todos[1] + 10})) == [0, 1]
    # Si ninguno de los que se ven estaba antes, no se puede saber si se ha movido
    memoria = MemoriaAruco()
    memoria.completar({2: todos[2], 3: todos[3]})
    assert sorted(memoria.completar({0: todos[0], 1: todos[1]})) == [0, 1]
