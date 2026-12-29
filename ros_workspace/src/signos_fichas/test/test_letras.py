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


def giro_derecho(letra, giro, recorte):
    """El giro que tiene que dar reconocer_clasico. El de la O sale de la forma de la ficha."""
    return int(recorte.shape[1] > recorte.shape[0]) if letra == 'O' else giro % 4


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
    recorte = cv2.imread(ruta)
    derecho = giro_derecho(letra, int(giro[1]), recorte)
    assert reconocer_clasico(recorte) == (letra, derecho, 1.0)


@pytest.mark.parametrize('ruta', OTRAS, ids=os.path.basename)
@pytest.mark.parametrize('k', range(4))
def test_reconocer_clasico_rechaza_otras_letras(ruta, k):
    assert reconocer_clasico(np.rot90(cv2.imread(ruta), k)) == ('', 0, 0.0)


def como_en_el_laboratorio(recorte, desenfoque):
    """El recorte a 2 px/mm (lo que ve la cadena), algo desenfocado y con ruido."""
    escala = 36 / max(recorte.shape[:2])
    pequeno = cv2.resize(recorte, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    ruido = np.random.default_rng(0).normal(0, 5, pequeno.shape)
    return np.clip(cv2.GaussianBlur(pequeno, (0, 0), desenfoque) + ruido, 0, 255).astype(np.uint8)


@pytest.mark.parametrize('desenfoque', [0.5, 0.8, 1.2])
def test_reconocer_clasico_con_la_resolucion_y_el_desenfoque_del_laboratorio(desenfoque):
    # Los recortes de test/datos son más grandes y nítidos que los de la cámara de la bandeja
    aciertos = 0
    for ruta in DATOS:
        letra, giro, _ = os.path.basename(ruta).split('_')
        recorte = como_en_el_laboratorio(cv2.imread(ruta), desenfoque)
        obtenida, giro_obtenido, _ = reconocer_clasico(recorte)
        assert obtenida in ('', letra), ruta  # No leerla es malo; leer otra letra, peor
        esperado = giro_derecho(letra, int(giro[1]), recorte)
        aciertos += (obtenida, giro_obtenido) == (letra, esperado)
    assert aciertos >= 0.85 * len(DATOS)


def con_canto_y_trazo_flojo(recorte, flojo):
    """Como en la bandeja: el canto oscuro alrededor y media letra casi sin contraste."""
    ficha = cv2.resize(recorte, (36, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    madera = np.median(ficha.reshape(-1, 3), axis=0)
    peso = np.linspace(1, flojo, 36)[None, :, None]  # la letra se va aclarando hacia un lado
    ficha = madera + (ficha - madera) * peso
    canto = np.full((36, 36, 1), 0.65, np.float32)
    canto[2:-2, 2:-2] = 1
    ficha = cv2.GaussianBlur(ficha * canto, (0, 0), 0.8)
    ficha += np.random.default_rng(0).normal(0, 3, ficha.shape)
    return np.clip(ficha, 0, 255).astype(np.uint8)


@pytest.mark.parametrize('letra', ['O', 'W'])
def test_lee_la_o_y_la_w_con_canto_oscuro_y_trazo_flojo(letra):
    # El canto se pegaba a la W y se descartaba, y el lado flojo dejaba la O abierta como una C
    lecturas = []
    for ruta in DATOS:
        real, giro, _ = os.path.basename(ruta).split('_')
        for k in range(4 if real == letra else 0):
            for flojo in (0.6, 0.45):
                recorte = con_canto_y_trazo_flojo(np.rot90(cv2.imread(ruta), k), flojo)
                derecho = giro_derecho(letra, int(giro[1]) - k, recorte)
                lecturas.append((reconocer_clasico(recorte)[:2], (letra, derecho)))
    assert all(leida in (('', 0), buena) for leida, buena in lecturas)
    assert sum(leida == buena for leida, buena in lecturas) >= 0.95 * len(lecturas)


@pytest.mark.parametrize('ruta', OTRAS, ids=os.path.basename)
@pytest.mark.parametrize('desenfoque', [0.5, 0.8])
def test_reconocer_clasico_rechaza_otras_letras_desenfocadas(ruta, desenfoque):
    assert reconocer_clasico(como_en_el_laboratorio(cv2.imread(ruta), desenfoque)) == ('', 0, 0.0)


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
