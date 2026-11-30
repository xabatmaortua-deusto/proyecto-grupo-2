"""Tests de signos_gestos/comun/palabra.py · Responsable: Keltse.

Cada test simula la letra que devuelve reconocer() fotograma a fotograma.

Se ejecuta desde la carpeta signos_gestos/ con:  python -m pytest test/test_palabra.py
"""
from signos_gestos.comun.palabra import Palabra


def pasar(palabra, secuencia):
    """secuencia: lista de (letra, n_fotogramas). Devuelve las letras aceptadas en orden."""
    aceptadas = []
    for letra, n in secuencia:
        for _ in range(n):
            nueva = palabra.actualizar(letra)
            if nueva:
                aceptadas.append(nueva)
    return aceptadas


def test_letra_estable_se_acepta_una_sola_vez():
    p = Palabra(estable=10)
    assert pasar(p, [('B', 9)]) == []
    assert pasar(p, [('B', 1)]) == ['B']
    assert pasar(p, [('B', 50)]) == []          # mantener el gesto no la repite
    assert p.texto == 'B'


def test_parpadeo_reinicia_la_cuenta():
    p = Palabra(estable=10)
    pasar(p, [('A', 6), ('?', 1), ('A', 6)])
    assert p.texto == ''


def test_cambio_de_gesto_sin_pausa_forma_lobo():
    p = Palabra(estable=10, hueco=8)
    pasar(p, [('L', 12), ('O', 12), ('B', 12), ('O', 12)])
    assert p.texto == 'LOBO'


def test_letra_doble_necesita_soltar_el_gesto():
    p = Palabra(estable=10, hueco=8)
    pasar(p, [('L', 12), ('?', 3), ('L', 12)])    # pausa demasiado corta
    assert p.texto == 'L'
    pasar(p, [('?', 8), ('L', 12)])                # pausa suficiente
    assert p.texto == 'LL'


def test_none_cuenta_como_sin_letra():
    p = Palabra(estable=3, hueco=2)
    pasar(p, [('V', 3), (None, 2), ('V', 3)])
    assert p.texto == 'VV'


def test_valores_por_defecto():
    p = Palabra()
    assert (p.estable, p.hueco) == (10, 8)


# ------------------------------------------------------------------ fin de la palabra (F5.1)
def test_pausa_larga_tras_la_palabra_la_termina():
    p = Palabra(estable=10, fin=60)
    pasar(p, [('L', 12), ('O', 12), ('B', 12), ('O', 12), ('?', 59)])
    assert not p.terminada                       # aún no: le falta un fotograma
    pasar(p, [('?', 1)])
    assert p.terminada and p.texto == 'LOBO'


def test_pausas_cortas_entre_letras_no_la_terminan():
    p = Palabra(estable=10, hueco=8, fin=60)
    pasar(p, [('V', 12), ('?', 20), ('A', 12), ('?', 30), ('L', 12), ('?', 10), ('L', 12)])
    assert p.texto == 'VALL' and not p.terminada


def test_sin_ninguna_letra_no_termina():
    p = Palabra(fin=60)
    pasar(p, [('?', 500)])                        # nadie delante de la cámara todavía
    assert not p.terminada and p.texto == ''


def test_terminada_no_acepta_mas_letras():
    p = Palabra(estable=10, fin=60)
    pasar(p, [('O', 12), ('?', 60)])
    assert pasar(p, [('A', 30)]) == []
    assert p.texto == 'O' and p.terminada


def test_fin_none_no_termina_nunca():
    p = Palabra(estable=10, fin=None)
    pasar(p, [('O', 12), ('?', 1000), ('A', 12)])
    assert p.texto == 'OA' and not p.terminada
