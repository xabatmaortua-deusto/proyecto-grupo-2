"""Tests de signos_gestos/nodo_gestos.py (I1) · Responsable: Keltse.

Sin ROS ni cámaras: la «imagen» es directamente lo que ve cada cámara (una letra o un estado de la
cara), y reconocer y estado_cara la devuelven tal cual. Se usa el Control de verdad.

Se ejecuta desde la carpeta signos_gestos/ con:  python -m pytest test/test_nodo_gestos.py
"""
import pytest

from signos_gestos.comun.control import (FOTOGRAMAS_CERRADOS, FOTOGRAMAS_GUINO,
                                         FOTOGRAMAS_INCLINADA, FOTOGRAMAS_REARMAR)
from signos_gestos.comun.palabra import ESTABLE
from signos_gestos.nodo_gestos import Gestos, funciones_de

DT = 1 / 30


class Reloj:
    """Mueve las dos «cámaras» y el reloj a 30 Hz; apunta lo que se publica."""

    def __init__(self, **opciones):
        self.g = Gestos(lambda letra: letra, lambda cara: cara, **opciones)
        self.t, self.publicados, self.eventos = 0.0, [], []

    def durante(self, n, cara='normal', letra='?', mano=True):
        for _ in range(n):
            self.t += DT
            if mano:
                self.g.imagen_mano(letra, self.t)
            self.g.imagen_cara(cara, self.t)
            evento, mensaje = self.g.paso(self.t)
            if evento:
                self.eventos.append(evento)
            if mensaje:
                self.publicados.append(mensaje)


def deletrear(r, palabra):
    for letra in palabra:
        r.durante(ESTABLE + 2, letra=letra)
        r.durante(3)                          # cambio de gesto (y permite letras dobles)


def test_sin_guino_no_se_escucha_a_la_mano():
    r = Reloj()
    r.durante(60, letra='B')
    assert r.g.control.texto == '' and r.eventos == []


def test_palabra_completa_con_la_cara():
    r = Reloj()
    r.durante(FOTOGRAMAS_GUINO, cara='guino')
    r.durante(FOTOGRAMAS_REARMAR)
    deletrear(r, 'BOLA')
    r.durante(FOTOGRAMAS_CERRADOS, cara='ojos_cerrados')
    assert r.eventos == ['empezar', 'terminar']
    assert r.publicados[-1] == ('BOLA', True)
    textos = [texto for texto, _ in r.publicados]
    assert textos[:5] == ['', 'B', 'BO', 'BOL', 'BOLA']    # se publica cada cambio


def test_inclinar_la_cabeza_borra_la_ultima_letra():
    r = Reloj()
    r.durante(FOTOGRAMAS_GUINO, cara='guino')
    r.durante(FOTOGRAMAS_REARMAR)
    deletrear(r, 'BA')
    r.durante(FOTOGRAMAS_INCLINADA, cara='inclinada')
    r.durante(FOTOGRAMAS_REARMAR)
    deletrear(r, 'O')
    r.durante(FOTOGRAMAS_CERRADOS, cara='ojos_cerrados')
    assert r.eventos == ['empezar', 'borrar', 'terminar']
    assert r.publicados[-1] == ('BO', True)


def test_un_parpadeo_no_termina_la_palabra():
    r = Reloj()
    r.durante(FOTOGRAMAS_GUINO, cara='guino')
    r.durante(FOTOGRAMAS_REARMAR)
    deletrear(r, 'L')
    r.durante(6, cara='ojos_cerrados')        # 0,2 s
    r.durante(10)
    assert r.g.control.terminada is False


def test_camara_de_la_mano_parada_cuenta_como_sin_mano():
    r = Reloj()
    r.durante(FOTOGRAMAS_GUINO, cara='guino')
    r.durante(FOTOGRAMAS_REARMAR)
    r.durante(1, letra='W')                   # última imagen de la mano: una W
    r.durante(60, mano=False)                 # la cámara se para 2 s
    assert r.g.control.texto == ''            # la W vieja no se ha aceptado


def test_repite_el_ultimo_mensaje_aunque_no_cambie():
    r = Reloj(repetir=1.0)
    r.durante(FOTOGRAMAS_GUINO, cara='guino')
    r.durante(FOTOGRAMAS_REARMAR)
    deletrear(r, 'O')
    r.durante(FOTOGRAMAS_CERRADOS, cara='ojos_cerrados')
    antes = len(r.publicados)
    r.durante(95)                             # algo más de 3 s sin cambios
    assert r.publicados[antes:] == [('O', True)] * 3


def test_metodo_desconocido():
    with pytest.raises(ValueError, match='clasico o dl'):
        funciones_de('otro')
