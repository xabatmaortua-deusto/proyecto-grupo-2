"""Tests de evaluar_letras.py con un reconocedor de mentira."""

import numpy as np

from signos_fichas.evaluar_letras import evaluar


def test_otra_rechazada_cuenta_como_acierto():
    imagen = np.zeros((40, 40, 3), np.uint8)
    r = evaluar([(imagen, 'A', 0), (imagen, 'otra', 0)], lambda recorte: ('', 0, 0.0))
    assert r['n'] == 8
    assert r['letra_bien'] == 4  # los 4 giros de 'otra'
    assert r['rechazados'] == 4  # los 4 giros de la A
