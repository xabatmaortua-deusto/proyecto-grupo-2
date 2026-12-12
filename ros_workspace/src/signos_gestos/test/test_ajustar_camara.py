"""Nombre de persona de herramientas/ajustar_camara.py: va delante del primer «_» de cada foto."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'herramientas'))
from ajustar_camara import limpiar_persona  # noqa: E402


def test_limpiar_persona_quita_tildes_espacios_y_guiones_bajos():
    """El nombre no puede tener «_» ni caracteres raros: va delante del primer «_» del fichero."""
    assert limpiar_persona('Ane Aizpuru') == 'aneaizpuru'
    assert limpiar_persona('Íñigo_2') == 'inigo2'
    assert limpiar_persona('  ') == ''
