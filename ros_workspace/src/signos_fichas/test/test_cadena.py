"""Tests de la cadena completa (cadena.py) con imágenes sintéticas y fichas reales."""

import glob
import math
import os

import cv2
import numpy as np
import pytest

from signos_fichas import cadena, letras
from signos_fichas.bandeja import CENTROS_MM, MemoriaAruco
from signos_fichas.deteccion import theta_en_bandeja
from signos_fichas.sinteticas import generar


def test_sin_aruco_no_hay_fichas():
    assert cadena.procesar(np.zeros((480, 640, 3), np.uint8)) == (None, None)


def test_metodo_desconocido():
    with pytest.raises(ValueError):
        cadena.procesar(np.zeros((480, 640, 3), np.uint8), 'otro')


def test_reconocedor_de_cada_metodo():
    assert cadena.reconocedor('dl') is letras.reconocer_dl
    assert cadena.reconocedor('clasico') is letras.reconocer_clasico


def test_une_deteccion_y_letras(monkeypatch):
    # Las letras de las sintéticas no son de Scrabble: se sustituye el reconocimiento por uno
    # falso que dice B con un cuarto de vuelta, y se comprueba cómo lo une la cadena
    monkeypatch.setattr(letras, 'reconocer_clasico', lambda recorte: ('B', 1, 0.5))
    imagen, verdad = generar(3)
    fichas, enderezada = cadena.procesar(imagen)
    assert enderezada is not None
    assert len(fichas) == len(verdad['fichas'])
    reales = np.array([[f['x'], f['y']] for f in verdad['fichas']])
    for f in fichas:
        assert f['letra'] == 'B' and f['giro'] == 1
        assert f['theta'] == pytest.approx(theta_en_bandeja(f['angulo'], 1))
        assert f['confianza'] == pytest.approx(0.5)  # 1.0 de la detección clásica x 0.5
        assert np.linalg.norm(reales - [f['x'], f['y']], axis=1).min() < 2.0  # mm
    assert cadena.dibujar(enderezada, fichas).shape == enderezada.shape


def test_quita_las_letras_que_no_reconoce(monkeypatch):
    monkeypatch.setattr(letras, 'reconocer_clasico', lambda recorte: ('', 0, 0.0))
    imagen, _ = generar(3)
    fichas, _ = cadena.procesar(imagen)
    assert fichas == []


def pegar_ficha(imagen, h_mm_a_px, recorte, x, y, theta):
    """Pega un recorte real (letra derecha) en la foto, centrado en (x, y) mm y girado a theta."""
    alto, ancho = recorte.shape[:2]
    a_mm = np.array([[18.0 / ancho, 0, -9.0], [0, 20.0 / alto, -10.0], [0, 0, 1]])  # 18 x 20 mm
    giro = theta + math.pi / 2  # el "arriba" de la letra (0, -1) tiene que apuntar a theta
    colocar = np.array([[math.cos(giro), -math.sin(giro), x],
                        [math.sin(giro), math.cos(giro), y], [0, 0, 1]])
    m = h_mm_a_px @ colocar @ a_mm
    tamano = (imagen.shape[1], imagen.shape[0])
    pegada = cv2.warpPerspective(recorte, m, tamano)
    mascara = cv2.warpPerspective(np.full((alto, ancho), 255, np.uint8), m, tamano) > 127
    imagen[mascara] = pegada[mascara]


def pegar_letra(imagen, verdad, letra, x, y, theta):
    """Pega una ficha real de esa letra (recorte de test/datos)."""
    datos = os.path.join(os.path.dirname(__file__), 'datos')
    ruta = sorted(glob.glob(os.path.join(datos, f'{letra}_g*_*.png')))[0]
    giro = int(os.path.basename(ruta).split('_')[1][1:])  # rot90(recorte, giro): derecha
    recorte = np.ascontiguousarray(np.rot90(cv2.imread(ruta), giro))
    pegar_ficha(imagen, np.array(verdad['h_mm_a_px']), recorte, x, y, theta)


@pytest.mark.parametrize('theta', [-1.2, 0.3, 1.9, 3.0])
def test_la_o_sale_a_lo_largo_de_la_ficha(theta):
    # Es simétrica: puede salir boca abajo, pero no tumbada. La pinza la cogería por el lado largo
    imagen, verdad = generar(4, n_fichas=0)
    pegar_letra(imagen, verdad, 'O', 150, 120, theta)
    (ficha,), _ = cadena.procesar(imagen)
    assert ficha['letra'] == 'O'
    assert abs(math.remainder(ficha['theta'] - theta, math.pi)) < math.radians(10)


def test_cadena_completa_con_fichas_reales():
    # Fichas reales de Scrabble (recortes de test/datos) en una bandeja sintética con los 4
    # ArUco: la cadena entera, con las letras de verdad, tiene que dar letra, posición y theta
    imagen, verdad = generar(4, n_fichas=0)
    sitios = {'A': (80, 70, 0.0), 'B': (150, 70, 0.6), 'L': (220, 80, 2.0),
              'O': (80, 160, -1.2), 'V': (150, 170, -2.6), 'W': (220, 170, 1.4)}
    for letra, (x, y, theta) in sitios.items():
        pegar_letra(imagen, verdad, letra, x, y, theta)

    fichas, _ = cadena.procesar(imagen)
    assert sorted(f['letra'] for f in fichas) == sorted(sitios)
    for f in fichas:
        x, y, theta = sitios[f['letra']]
        assert math.hypot(f['x'] - x, f['y'] - y) < 2.0  # mm
        vuelta = math.pi if f['letra'] == 'O' else 2 * math.pi  # la O puede salir boca abajo
        assert abs(math.remainder(f['theta'] - theta, vuelta)) < math.radians(10)


def test_con_memoria_sigue_viendo_igual_aunque_se_tapen_dos_aruco(monkeypatch):
    monkeypatch.setattr(letras, 'reconocer_clasico', lambda recorte: ('B', 1, 1.0))
    imagen, verdad = generar(3)
    tapada = imagen.copy()
    h = np.array(verdad['h_mm_a_px'])
    for i in (2, 3):
        centro = cv2.perspectiveTransform(np.float32([[CENTROS_MM[i]]]), h)[0, 0]
        cv2.circle(tapada, [round(float(c)) for c in centro], 25, (255, 255, 255), -1)  # reflejo
    assert cadena.procesar(tapada) == (None, None)
    memoria = MemoriaAruco()
    enteras, _ = cadena.procesar(imagen, min_aruco=2, memoria=memoria)
    fichas, _ = cadena.procesar(tapada, min_aruco=2, memoria=memoria)
    assert len(fichas) == len(enteras)
    for a, b in zip(enteras, fichas):
        assert math.hypot(a['x'] - b['x'], a['y'] - b['y']) < 0.5  # mm
    # Con el brazo tapándolo todo no se inventa nada
    assert cadena.procesar(np.zeros_like(imagen), min_aruco=2, memoria=memoria) == (None, None)
