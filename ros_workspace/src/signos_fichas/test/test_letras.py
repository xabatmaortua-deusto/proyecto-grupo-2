"""Tests de letras.py con recortes reales de las fichas (test/datos)."""

import glob
import os

import cv2
import numpy as np
import pytest

from signos_fichas.letras import (CONFIANZA_MIN_DL, giro_clasico, letra_clasico, MODELO_DL,
                                  reconocer_clasico, reconocer_dl)

# Recortes reales: de detectar_clasico a 4 px/mm (fotos del 23-11) y, los _v, de
# herramientas/fichas/recortes_letras.py (vídeos del 26-11). El nombre es
# <letra>_g<giro>_<n>.png: np.rot90(recorte, giro) deja la letra derecha.
DATOS = sorted(glob.glob(os.path.join(os.path.dirname(__file__), 'datos', '*.png')))
# Letras fuera del alcance (C, E) de los vídeos del 26-11: se tienen que rechazar
OTRAS = sorted(glob.glob(os.path.join(os.path.dirname(__file__), 'datos', 'otras', '*.png')))


def test_hay_recortes_de_prueba():
    assert len(DATOS) >= 10


@pytest.mark.parametrize('ruta', DATOS, ids=os.path.basename)
@pytest.mark.parametrize('k', range(4))
def test_giro_clasico_con_fichas_reales(ruta, k):
    # Girar el recorte k cuartos de vuelta equivale a tener la ficha girada en la bandeja,
    # así cada recorte real prueba los 4 giros
    letra, giro, _ = os.path.basename(ruta).split('_')
    if letra == 'O':
        pytest.skip('la O es simétrica: su giro no se puede saber por la forma')
    recorte = np.rot90(cv2.imread(ruta), k)
    assert giro_clasico(recorte, letra) == (int(giro[1]) - k) % 4


@pytest.mark.parametrize('ruta', DATOS, ids=os.path.basename)
@pytest.mark.parametrize('k', range(4))
def test_letra_clasico_con_fichas_reales(ruta, k):
    letra, giro, _ = os.path.basename(ruta).split('_')
    recorte = np.rot90(cv2.imread(ruta), k)
    letra_obtenida, giro_obtenido, parecido = letra_clasico(recorte)
    assert letra_obtenida == letra
    assert giro_obtenido == (0 if letra == 'O' else (int(giro[1]) - k) % 4)
    assert 0.0 < parecido <= 1.0


def test_sin_letra():
    assert letra_clasico(np.full((60, 60, 3), 200, np.uint8)) == ('', 0, 0.0)  # Ficha lisa


@pytest.mark.parametrize('ruta', DATOS, ids=os.path.basename)
def test_reconocer_clasico_con_fichas_reales(ruta):
    letra, giro, _ = os.path.basename(ruta).split('_')
    assert reconocer_clasico(cv2.imread(ruta)) == (letra, 0 if letra == 'O' else int(giro[1]), 1.0)


@pytest.mark.parametrize('ruta', OTRAS, ids=os.path.basename)
@pytest.mark.parametrize('k', range(4))
def test_reconocer_clasico_rechaza_otras_letras(ruta, k):
    assert reconocer_clasico(np.rot90(cv2.imread(ruta), k)) == ('', 0, 0.0)


@pytest.mark.skipif(not os.path.exists(MODELO_DL), reason=f'faltan los pesos {MODELO_DL} (Drive)')
@pytest.mark.parametrize('ruta', DATOS, ids=os.path.basename)
@pytest.mark.parametrize('k', range(4))
def test_reconocer_dl_con_fichas_reales(ruta, k):
    letra, giro, _ = os.path.basename(ruta).split('_')
    obtenida, giro_obtenido, confianza = reconocer_dl(np.rot90(cv2.imread(ruta), k))
    assert obtenida == letra
    assert giro_obtenido == (0 if letra == 'O' else (int(giro[1]) - k) % 4)
    assert CONFIANZA_MIN_DL <= confianza <= 1.0


@pytest.mark.skipif(not os.path.exists(MODELO_DL), reason=f'faltan los pesos {MODELO_DL} (Drive)')
@pytest.mark.parametrize('ruta', OTRAS, ids=os.path.basename)
def test_reconocer_dl_rechaza_otras_letras(ruta):
    assert reconocer_dl(cv2.imread(ruta)) == ('', 0, 0.0)
