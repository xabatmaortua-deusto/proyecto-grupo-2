"""Tests de sistema.launch.py: qué hace cuando se para un nodo. Necesitan launch (contenedor)."""

import importlib.util
import os
from types import SimpleNamespace

import pytest

pytest.importorskip('launch_ros')

RUTA = os.path.join(os.path.dirname(__file__), '..', 'launch', 'sistema.launch.py')


@pytest.fixture
def al_pararse():
    spec = importlib.util.spec_from_file_location('sistema', RUTA)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo.al_pararse


def parado(nombre, codigo):
    return SimpleNamespace(process_name=nombre, returncode=codigo, cmd=['/bin/true'])


def tipos(acciones):
    return [type(a).__name__ for a in acciones or []]


def test_avisa_si_un_nodo_se_para_solo(al_pararse):
    en_marcha = SimpleNamespace(is_shutdown=False)
    assert tipos(al_pararse(parado('nodo_fichas-9', 1), en_marcha)) == ['LogInfo']


def test_vuelve_a_lanzar_la_pinza(al_pararse):
    en_marcha = SimpleNamespace(is_shutdown=False)
    assert 'TimerAction' in tipos(al_pararse(parado('rg2_control_node-7', 1), en_marcha))


def test_no_dice_nada_si_acaba_bien_o_al_cerrar_con_ctrl_c(al_pararse):
    assert not al_pararse(parado('orquestador-10', 0), SimpleNamespace(is_shutdown=False))
    assert not al_pararse(parado('rg2_control_node-7', -2), SimpleNamespace(is_shutdown=True))
