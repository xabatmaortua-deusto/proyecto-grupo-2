"""Tests de la ventana del calibrador (sin pantalla: solo el dibujo y los botones)."""

import cv2
import numpy as np
from signos_fichas.calibrador import (ANCHO_PANEL, ANCHO_VISTA, boton_pulsado, BOTONES,
                                      dibujar, ESCALA_TEXTO, GRIS, lineas_panel, VERDE)


def test_ventana_con_panel_de_barras_y_botones():
    imagen = np.zeros((1080, 1920, 3), np.uint8)
    contorno = np.array([[600, 300], [1300, 300], [1300, 900], [600, 900]], np.float32)
    ventana = dibujar(imagen, contorno, True, (1.0, 0.5, 0.0, 0.2), 12,
                      {'calibrar': True, 'guardar': False}, 'Hola\nadios')
    assert ventana.shape == (round(1080 * ANCHO_VISTA / 1920), ANCHO_VISTA + ANCHO_PANEL, 3)
    # CALIBRATE en verde (se puede pulsar) y SAVE en gris (todavía no)
    _, y_calibrar = BOTONES['calibrar']
    _, y_guardar = BOTONES['guardar']
    assert tuple(ventana[y_calibrar + 5, ANCHO_VISTA + 20]) == VERDE
    assert tuple(ventana[y_guardar + 5, ANCHO_VISTA + 20]) == GRIS


def test_boton_pulsado():
    _, y_calibrar = BOTONES['calibrar']
    _, y_guardar = BOTONES['guardar']
    assert boton_pulsado(ANCHO_VISTA + 100, y_calibrar + 20) == 'calibrar'
    assert boton_pulsado(ANCHO_VISTA + 100, y_guardar + 20) == 'guardar'
    assert boton_pulsado(500, y_calibrar + 20) is None  # en la imagen, no en el panel


def test_mensaje_partido_y_sin_tildes():
    lineas = lineas_panel('Error: 1.49 px (3 fotos quitadas).\nHace falta menos de 1.5 px y no '
                          'se puede quitar ninguna foto más sin vaciar una barra: haz más fotos.')
    assert lineas[0] == 'Error: 1.49 px (3 fotos quitadas).'
    assert 'mas' in ' '.join(lineas) and all(linea.isascii() for linea in lineas)
    for linea in lineas:  # todas caben en el panel
        ancho = cv2.getTextSize(linea, cv2.FONT_HERSHEY_SIMPLEX, ESCALA_TEXTO, 1)[0][0]
        assert ancho <= ANCHO_PANEL - 30
    assert 525 + 18 * len(lineas) <= 619  # y caben debajo de los botones
