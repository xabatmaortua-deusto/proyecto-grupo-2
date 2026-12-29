"""Tests de signos_robot/esperas.py: esperar sin quedarse colgado para siempre. Sin ROS."""

from types import SimpleNamespace

import pytest

from signos_robot.esperas import Averia, esperar_a, respuesta


class Futuro:
    """Como el de rclpy: tarda `lecturas` consultas en estar listo (None = nunca)."""

    def __init__(self, resultado=None, lecturas=0):
        self.resultado, self.lecturas = resultado, lecturas

    def done(self):
        if self.lecturas is None:
            return False
        self.lecturas -= 1
        return self.lecturas < 0

    def result(self):
        return self.resultado


def test_respuesta_devuelve_el_resultado():
    assert respuesta(Futuro("plan", lecturas=3), lambda: True, "MoveIt") == "plan"


def test_respuesta_no_se_queda_esperando_a_quien_ya_no_esta():
    vivo = iter([True, True, False])
    with pytest.raises(Averia, match="MoveIt"):
        respuesta(Futuro(lecturas=None), lambda: next(vivo), "MoveIt")


def test_respuesta_tiene_un_limite():
    with pytest.raises(Averia, match="La pinza"):
        respuesta(Futuro(lecturas=None), lambda: True, "La pinza", limite=0.05)


def test_esperar_a_dice_lo_que_falta_y_lo_recuerda():
    listo, avisos = iter([False] * 5 + [True]), []
    esperar_a(lambda: next(listo), "la pinza", SimpleNamespace(info=avisos.append), cada=0.01, recordar=0.02)
    assert len(avisos) >= 2 and all("la pinza" in a for a in avisos)


def test_esperar_a_no_avisa_si_ya_esta():
    avisos = []
    esperar_a(lambda: True, "la pinza", SimpleNamespace(info=avisos.append))
    assert avisos == []


def test_esperar_a_con_limite():
    with pytest.raises(Averia, match="la pinza"):
        esperar_a(lambda: False, "la pinza", SimpleNamespace(info=print), limite=0.05, cada=0.01)
