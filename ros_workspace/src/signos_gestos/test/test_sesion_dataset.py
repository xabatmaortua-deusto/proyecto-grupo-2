"""Plan y registro de herramientas/sesion_dataset.py: que no falte ni sobre nada en una sesión."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'herramientas'))
from sesion_dataset import (PALABRAS, construir_plan, fps_valido, leer_registro,  # noqa: E402
                            pendientes)


def test_plan_tiene_60_fotos_21_videos_y_las_palabras():
    plan = construir_plan(['LOBO', 'VALLA'])
    tipos = [p[0] for p in plan]
    assert tipos.count('foto') == 60 and tipos.count('video') == 21 and tipos.count('palabra') == 2
    assert all(len({p[2] for p in plan if p[:2] == ('foto', letra)}) == 10 for letra in 'ABLOVW')


def test_cada_palabra_la_graban_al_menos_dos_personas():
    for palabra in ['LOBO', 'BOLA', 'OLA', 'VALLA', 'BLOWAV']:
        personas = [p for p, lista in PALABRAS.items() if palabra in lista]
        assert len(personas) >= 2 or palabra == 'OLA', palabra    # OLA: ane + ainhoa del 10/12


def test_pendientes_sigue_donde_se_quedo_y_separa_por_persona_y_luz():
    plan = construir_plan(['OLA'])
    filas = [{'persona': 'ane', 'luz': 'dia', 'tipo': 'foto', 'clave': 'A'}] * 3
    filas += [{'persona': 'ane', 'luz': 'artificial', 'tipo': 'foto', 'clave': 'B'}]
    filas += [{'persona': 'xabier', 'luz': 'dia', 'tipo': 'foto', 'clave': 'B'}]
    faltan = pendientes(plan, filas, 'ane', 'dia')
    assert len(faltan) == len(plan) - 3
    assert faltan[0] == ('foto', 'A', plan[3][2])            # la 4.ª variación de la A


def test_registro_que_no_existe_esta_vacio(tmp_path):
    assert leer_registro(str(tmp_path / 'no_existe.csv')) == []


def test_fps_valido_corrige_los_de_directshow():
    """La ELP con DirectShow da -1: con eso VideoWriter no graba nada."""
    assert fps_valido(-1.0) == 30.0 and fps_valido(0) == 30.0 and fps_valido(25.0) == 25.0
