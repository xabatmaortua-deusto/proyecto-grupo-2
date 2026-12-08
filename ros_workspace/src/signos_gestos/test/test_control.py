"""Tests de signos_gestos/comun/control.py.

Cada test simula, fotograma a fotograma, el estado de la cara y la letra de la mano.

Se ejecuta desde la carpeta signos_gestos/ con:  python -m pytest test/test_control.py
"""
from signos_gestos.comun.control import (Control, ESCUCHANDO, ESPERANDO, FOTOGRAMAS_CERRADOS,
                                         FOTOGRAMAS_GUINO, FOTOGRAMAS_INCLINADA,
                                         FOTOGRAMAS_REARMAR)
from signos_gestos.comun.palabra import Palabra


def pasar(control, secuencia):
    """secuencia: lista de (estado_cara, letra_mano, n_fotogramas). Devuelve los eventos."""
    eventos = []
    for cara, letra, n in secuencia:
        for _ in range(n):
            evento = control.actualizar(cara, letra)
            if evento:
                eventos.append(evento)
    return eventos


NORMAL = ('normal', '?', FOTOGRAMAS_REARMAR)
GUINO = ('guino', '?', FOTOGRAMAS_GUINO)


def test_sin_guino_se_ignora_la_mano():
    c = Control(Palabra(estable=10))
    assert pasar(c, [('normal', 'B', 30)]) == []
    assert c.estado == ESPERANDO and c.texto == ''


def test_guino_empieza_a_escuchar_y_las_letras_forman_la_palabra():
    c = Control(Palabra(estable=10))
    assert pasar(c, [NORMAL, GUINO, NORMAL, ('normal', 'B', 12), ('normal', 'O', 12)]) == [
        'empezar']
    assert c.estado == ESCUCHANDO and c.texto == 'BO'


def test_guino_corto_o_parpadeo_no_cuentan():
    c = Control()
    pasar(c, [('guino', '?', FOTOGRAMAS_GUINO - 1), NORMAL,
              ('ojos_cerrados', '?', 8), NORMAL])
    assert c.estado == ESPERANDO


def test_inclinar_la_cabeza_borra_una_letra_por_gesto():
    c = Control(Palabra(estable=10))
    pasar(c, [NORMAL, GUINO, NORMAL, ('normal', 'B', 12), ('normal', 'O', 12)])
    # Mantener la cabeza inclinada mucho rato solo borra una letra
    assert pasar(c, [('inclinada', '?', FOTOGRAMAS_INCLINADA * 3)]) == ['borrar']
    assert c.texto == 'B'
    assert pasar(c, [NORMAL, ('inclinada', '?', FOTOGRAMAS_INCLINADA)]) == ['borrar']
    assert c.texto == ''


def test_sin_volver_a_la_cara_normal_no_hay_segundo_gesto():
    c = Control(Palabra(estable=10))
    pasar(c, [NORMAL, GUINO, NORMAL, ('normal', 'B', 12)])
    assert pasar(c, [('inclinada', '?', FOTOGRAMAS_INCLINADA),
                     ('sin_cara', '?', 3),
                     ('inclinada', '?', FOTOGRAMAS_INCLINADA)]) == ['borrar']


def test_cerrar_los_ojos_termina_y_deja_de_escuchar():
    c = Control(Palabra(estable=10))
    pasar(c, [NORMAL, GUINO, NORMAL, ('normal', 'L', 12)])
    assert pasar(c, [('ojos_cerrados', '?', FOTOGRAMAS_CERRADOS)]) == ['terminar']
    assert c.terminada and c.texto == 'L'
    pasar(c, [NORMAL, ('normal', 'A', 30), GUINO])           # ya no se escucha a la mano
    assert c.terminada and c.texto == 'L'


def test_borrar_y_terminar_no_valen_antes_del_guino():
    c = Control()
    assert pasar(c, [('inclinada', '?', 20), NORMAL, ('ojos_cerrados', '?', 40)]) == []
    assert c.estado == ESPERANDO
