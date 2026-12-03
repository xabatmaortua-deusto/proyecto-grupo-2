"""Tests de signos_gestos/clasico/cara.py.

La decisión (clasificar_cara) se prueba con rectángulos inventados, sin imágenes: los
clasificadores Haar necesitan caras reales y se prueban en directo con herramientas/probar_cara.py.

Se ejecuta desde la carpeta signos_gestos/ con:  python -m pytest test/test_cara_clasico.py
"""
import numpy as np

from signos_gestos.clasico import cara as C

CARA = (100, 100, 200, 200)                 # x, y, w, h: centro en x = 200
OJO_IZQ = (130, 150, 40, 40)
OJO_DER = (230, 150, 40, 40)


def test_dos_ojos_es_cara_normal():
    assert C.clasificar_cara(CARA, [OJO_IZQ, OJO_DER]) == 'normal'


def test_un_solo_ojo_es_guino_sea_cual_sea():
    assert C.clasificar_cara(CARA, [OJO_IZQ]) == 'guino'
    assert C.clasificar_cara(CARA, [OJO_DER]) == 'guino'


def test_dos_detecciones_en_la_misma_mitad_siguen_siendo_guino():
    ceja = (130, 110, 40, 20)
    assert C.clasificar_cara(CARA, [OJO_IZQ, ceja]) == 'guino'


def test_sin_ojos_son_ojos_cerrados():
    assert C.clasificar_cara(CARA, []) == 'ojos_cerrados'


def test_sin_cara():
    assert C.clasificar_cara(None, []) == 'sin_cara'


def test_cara_encontrada_solo_al_girar_es_inclinada():
    assert C.clasificar_cara(None, [], girada=True) == 'inclinada'


def test_linea_de_los_ojos_inclinada():
    ojo_der_bajo = (230, 190, 40, 40)       # 40 px más abajo a 100 px: unos 22°
    assert C.angulo_ojos(OJO_IZQ, ojo_der_bajo) > C.UMBRAL_INCLINACION
    assert C.clasificar_cara(CARA, [OJO_IZQ, ojo_der_bajo]) == 'inclinada'
    ojo_der_poco = (230, 160, 40, 40)       # unos 6°: sigue siendo normal
    assert C.clasificar_cara(CARA, [OJO_IZQ, ojo_der_poco]) == 'normal'


def test_angulo_no_depende_del_orden_de_los_ojos():
    ojo_der_bajo = (230, 190, 40, 40)
    assert abs(C.angulo_ojos(OJO_IZQ, ojo_der_bajo) - C.angulo_ojos(ojo_der_bajo, OJO_IZQ)) < 1e-9


def test_girar_mantiene_el_tamano():
    gris = np.zeros((120, 160), np.uint8)
    assert C.girar(gris, C.ANGULO_GIRO).shape == (120, 160)


def test_sin_imagen_no_hay_cara():
    assert C.estado_cara(None) == 'sin_cara'
