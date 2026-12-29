"""Tests de signos_robot/orquestador.py (C4) · Responsable: Keltse.

Sin ROS ni robot: se llama a los eventos en el orden en que pasarían (llega a home, llega una
detección, coge, deja...) y se comprueba qué decide el orquestador. Las fichas son como las de
fichas.simulacion de mesa.yaml, con una segunda O para poder formar LOBO.

Se ejecuta desde la carpeta signos_robot/ con:  python -m pytest test/test_orquestador.py
"""
import os
from math import isclose, pi

import yaml

from signos_robot.orquestador import (Estado, Orquestador, combinar_detecciones, elegir_ficha,
                                      estorba, misma_ficha)


def ficha(letra, x, y, theta=0.0, confianza=1.0):
    return {'letra': letra, 'x': x, 'y': y, 'theta': theta, 'confianza': confianza}


BANDEJA = [ficha('B', -0.13, 0.14), ficha('O', -0.18, 0.20, 0.8), ficha('L', -0.23, 0.15, -0.5),
           ficha('A', -0.21, 0.25, 1.57), ficha('O', -0.15, 0.24)]


def colocar_una(o, t):
    """Ciclo completo de una letra desde ESPERA_FICHAS: detección, coger y dejar, vuelta a home."""
    assert o.fichas(BANDEJA, stamp=t + 0.5) == Estado.COGER
    assert o.cogida(True) == Estado.DEJAR
    assert o.dejada(True) == Estado.IR_HOME
    return o.en_home(True, t=t + 1)


# ------------------------------------------------------------------ elegir ficha
def test_elige_una_ficha_de_la_letra():
    assert elegir_ficha(BANDEJA, 'L')['x'] == -0.23


def test_sin_ficha_de_la_letra_da_none():
    assert elegir_ficha(BANDEJA, 'W') is None


def test_no_elige_las_excluidas_aunque_sigan_detectandose():
    primera = elegir_ficha(BANDEJA, 'O')
    segunda = elegir_ficha(BANDEJA, 'O', excluidas=[primera])
    assert segunda is not None and not misma_ficha(primera, segunda)
    assert elegir_ficha(BANDEJA, 'O', excluidas=[primera, segunda]) is None


def test_excluida_se_reconoce_aunque_la_deteccion_varie_unos_milimetros():
    usada = ficha('B', -0.13, 0.14)
    detectada = ficha('B', -0.133, 0.142)          # la visión no da siempre el mismo número
    assert elegir_ficha([detectada], 'B', excluidas=[usada]) is None


def test_prefiere_la_de_mas_confianza_y_luego_la_mas_cercana():
    lejos = ficha('V', 0.0, 0.35, confianza=0.9)
    cerca = ficha('V', 0.0, 0.15, confianza=0.9)
    dudosa = ficha('V', 0.0, 0.10, confianza=0.5)
    assert elegir_ficha([lejos, dudosa, cerca], 'V') is cerca


def test_letra_en_minusculas_tambien_vale():
    assert elegir_ficha(BANDEJA, 'b')['letra'] == 'B'


# ------------------------------------------------------------------ máquina de estados
def test_empieza_yendo_a_home_y_espera_la_palabra():
    o = Orquestador()
    assert o.estado == Estado.IR_HOME
    assert o.en_home(True, t=0.0) == Estado.ESPERA_PALABRA


def test_no_coloca_nada_hasta_que_la_palabra_termina():
    o = Orquestador()
    o.en_home(True, t=0.0)
    assert o.palabra('B', False) == Estado.ESPERA_PALABRA
    assert o.palabra('BO', False) == Estado.ESPERA_PALABRA
    assert o.letra_pendiente() is None
    assert o.palabra('BO', True) == Estado.ESPERA_FICHAS
    assert o.letra_pendiente() == 'B'


def test_una_letra_borrada_antes_de_terminar_no_se_coloca():
    o = Orquestador()
    o.en_home(True, t=0.0)
    for texto in ['B', 'BA', 'B', 'BO']:          # la A se borra inclinando la cabeza
        o.palabra(texto, False)
    o.palabra('BO', True)
    assert colocar_una(o, t=0.0) == Estado.ESPERA_FICHAS
    assert o.colocadas[0]['letra'] == 'B' and o.letra_pendiente() == 'O'


def test_lo_que_llega_despues_de_terminar_se_ignora():
    o = Orquestador()
    o.en_home(True, t=0.0)
    o.palabra('BO', True)
    assert o.palabra('LA', True) == Estado.ESPERA_FICHAS      # otra palabra: no cuenta
    assert o.palabra('', False) == Estado.ESPERA_FICHAS
    assert o.texto == 'BO'


def test_ignora_detecciones_anteriores_a_llegar_a_home():
    o = Orquestador()
    o.palabra('B', True)                           # llega mientras va a home
    assert o.en_home(True, t=10.0) == Estado.ESPERA_FICHAS
    assert o.fichas(BANDEJA, stamp=9.9) == Estado.ESPERA_FICHAS     # imagen de antes: no vale
    assert o.fichas(BANDEJA, stamp=10.1) == Estado.COGER
    assert o.ficha['letra'] == 'B' and o.hueco == 0


def test_lobo_completo_usa_las_dos_o_y_los_huecos_en_orden():
    o = Orquestador()
    o.palabra('LOBO', True)                        # la palabra llega entera (mensajes perdidos)
    o.en_home(True, t=0.0)
    cogidas = []
    for n in range(4):
        assert o.estado == Estado.ESPERA_FICHAS and o.hueco == n
        o.fichas(BANDEJA, stamp=n + 0.5)
        cogidas.append(o.ficha)
        o.cogida(True)
        o.dejada(True)
        o.en_home(True, t=n + 1.0)
    assert o.estado == Estado.FIN
    assert ''.join(f['letra'] for f in cogidas) == 'LOBO'
    assert not misma_ficha(cogidas[1], cogidas[3])  # la segunda O es otra ficha


def test_sin_ficha_reintenta_con_una_deteccion_nueva():
    o = Orquestador()
    o.palabra('W', True)
    o.en_home(True, t=0.0)
    assert o.fichas(BANDEJA, stamp=1.0) == Estado.SIN_FICHA  # no hay ninguna W
    assert o.reintentar(t=5.0) == Estado.ESPERA_FICHAS
    assert o.fichas(BANDEJA + [ficha('W', 0.0, 0.2)], stamp=4.0) == Estado.ESPERA_FICHAS
    assert o.fichas(BANDEJA + [ficha('W', 0.0, 0.2)], stamp=5.5) == Estado.COGER


def test_si_falla_al_coger_vuelve_a_mirar_y_tras_n_fallos_busca_otra_ficha():
    o = Orquestador(max_intentos=3)
    o.palabra('O', True)
    o.en_home(True, t=0.0)
    o.fichas(BANDEJA, stamp=1.0)
    primera = o.ficha
    for n in range(1, 3):                          # mira otra vez y reintenta la misma
        assert o.cogida(False) == Estado.IR_HOME
        assert o.en_home(True, t=2.0 * n) == Estado.ESPERA_FICHAS
        assert o.fichas(BANDEJA, stamp=2.0 * n + 1) == Estado.COGER
        assert misma_ficha(o.ficha, primera) and o.intentos == n
    assert o.cogida(False) == Estado.IR_HOME       # 3 fallos: se descarta
    o.en_home(True, t=6.0)
    o.fichas(BANDEJA, stamp=7.0)
    assert o.estado == Estado.COGER and not misma_ficha(o.ficha, primera)
    assert o.intentos == 0


def test_reintenta_donde_esta_ahora_la_ficha_y_no_donde_estaba():
    """Al fallar, los dedos pueden haberla movido: con la posición de antes quedaría torcida."""
    o = Orquestador()
    o.palabra('B', True)
    o.en_home(True, t=0.0)
    o.fichas([ficha('B', -0.130, 0.140, 0.0)], stamp=1.0)
    o.cogida(False)
    o.en_home(True, t=2.0)
    o.fichas([ficha('B', -0.136, 0.143, 0.3)], stamp=3.0)
    assert o.estado == Estado.COGER and o.intentos == 1
    assert (o.ficha['x'], o.ficha['y'], o.ficha['theta']) == (-0.136, 0.143, 0.3)


def test_dice_cuando_la_unica_ficha_es_una_que_ya_no_vale():
    """No es lo mismo que no haya ninguna: la persona ve la ficha y tiene que saber qué hacer."""
    b = ficha('B', -0.13, 0.14)
    o = Orquestador(max_intentos=1)
    o.palabra('B', True)
    o.en_home(True, t=0.0)
    o.fichas([b], stamp=1.0)
    o.cogida(False)
    o.en_home(True, t=2.0)
    assert o.fichas([b], stamp=3.0) == Estado.SIN_FICHA
    assert o.motivos == ['vetada']
    o.reintentar(t=4.0)
    movida = ficha('B', -0.15, 0.14)
    assert o.fichas([movida], stamp=5.0) == Estado.COGER


def test_averia_para_el_robot_en_cualquier_estado():
    o = Orquestador()
    o.palabra('B', True)
    o.en_home(True, t=0.0)
    o.fichas(BANDEJA, stamp=1.0)
    assert o.estado == Estado.COGER
    assert o.averia() == Estado.ERROR


def test_apunta_la_ultima_deteccion_aunque_no_valga():
    o = Orquestador()
    assert o.ultimo_stamp is None
    o.fichas(BANDEJA, stamp=1.0)                   # yendo a home: no vale, pero la cámara va bien
    assert o.ultimo_stamp == 1.0


def test_fallo_al_dejar_para_el_robot():
    o = Orquestador()
    o.palabra('B', True)
    o.en_home(True, t=0.0)
    o.fichas(BANDEJA, stamp=1.0)
    o.cogida(True)
    assert o.dejada(False) == Estado.ERROR
    assert o.palabra('BO', True) == Estado.ERROR              # ya no hace nada más


def test_fallo_al_ir_a_home_para_el_robot():
    assert Orquestador().en_home(False, t=0.0) == Estado.ERROR


def test_solo_coloca_tantas_letras_como_huecos():
    o = Orquestador(n_huecos=2)
    o.palabra('BOLA', True)
    o.en_home(True, t=0.0)
    colocar_una(o, t=0.0)
    assert colocar_una(o, t=2.0) == Estado.FIN
    assert o.n_colocadas == 2 and o.letras_sobrantes == 'LA'


def test_palabra_terminada_sin_letras_acaba():
    o = Orquestador()
    o.en_home(True, t=0.0)
    assert o.palabra('', True) == Estado.FIN


def test_eventos_fuera_de_su_estado_no_cambian_nada():
    o = Orquestador()
    assert o.fichas(BANDEJA, stamp=1.0) == Estado.IR_HOME     # aún no ha llegado a home
    assert o.cogida(True) == Estado.IR_HOME
    assert o.dejada(True) == Estado.IR_HOME
    assert o.reintentar(t=1.0) == Estado.IR_HOME
    assert o.n_colocadas == 0


# ------------------------------------------------------------------ varias detecciones y alcance
def test_combinar_gana_la_letra_mas_leida_y_la_posicion_mediana():
    detecciones = [[ficha('A', -0.130, 0.300, 0.10)], [ficha('V', -0.131, 0.301, 0.11)],
                   [ficha('A', -0.129, 0.300, 0.12)], [ficha('A', -0.122, 0.300, 0.11)], []]
    (f,) = combinar_detecciones(detecciones)
    assert f['letra'] == 'A'
    assert isclose(f['x'], -0.129)                 # mediana: la que se sale 8 mm no cuenta
    assert isclose(f['theta'], 0.11)
    assert isclose(f['confianza'], 3 / 5)          # 3 lecturas de A en 5 imágenes


def test_combinar_no_se_cree_un_giro_suelto_ni_promedia_mal_en_pi():
    giros = [pi - 0.01, -pi + 0.01, pi - 0.02, pi / 2, -pi + 0.02]
    (f,) = combinar_detecciones([[ficha('L', -0.13, 0.30, g)] for g in giros])
    assert abs(f['theta']) > pi - 0.03             # ni 0 (la media) ni pi/2 (la lectura mala)


def test_combinar_quita_lo_que_solo_sale_en_una_imagen():
    fantasma = ficha('L', -0.20, 0.40)
    b = ficha('B', -0.13, 0.30)
    assert [f['letra'] for f in combinar_detecciones([[b, fantasma], [b], [b]])] == ['B']
    assert combinar_detecciones([[b]]) == [b]      # con una sola imagen, se queda tal cual


def test_combinar_no_mezcla_fichas_vecinas():
    a, o = ficha('A', -0.13, 0.30), ficha('O', -0.13, 0.33)
    assert {f['letra'] for f in combinar_detecciones([[a, o], [o, a]])} == {'A', 'O'}


def test_espera_a_tener_todas_las_detecciones_y_empieza_de_cero_en_cada_home():
    o = Orquestador(n_detecciones=3)
    o.palabra('BO', True)
    o.en_home(True, t=0)
    assert o.fichas(BANDEJA, stamp=1) == Estado.ESPERA_FICHAS
    assert o.fichas(BANDEJA, stamp=2) == Estado.ESPERA_FICHAS
    assert o.fichas(BANDEJA, stamp=3) == Estado.COGER
    assert o.ficha['letra'] == 'B'
    o.cogida(True)
    o.dejada(True)
    o.en_home(True, t=4)
    assert o.fichas(BANDEJA, stamp=5) == Estado.ESPERA_FICHAS   # no valen las de la ficha anterior


def test_no_va_a_por_una_ficha_fuera_de_alcance():
    lejos, cerca = ficha('L', -0.20, 0.50), ficha('L', -0.13, 0.35, confianza=0.6)
    o = Orquestador(alcance=0.45)
    o.palabra('L', True)
    o.en_home(True, t=0)
    assert o.fichas([lejos], stamp=1) == Estado.SIN_FICHA
    assert o.motivos == ['lejos']                  # para decirlo en el log
    o.reintentar(t=2)
    assert o.fichas([lejos, cerca], stamp=3) == Estado.COGER
    assert o.ficha['x'] == cerca['x']


# ------------------------------------------------------------------ sitio para los dedos
def test_una_ficha_al_lado_estorba_y_encima_de_la_letra_no():
    """Los dedos bajan a los lados de la letra: con theta = 0, que mira a +X, son +Y y -Y."""
    b = ficha('B', -0.13, 0.35)
    assert estorba(b, ficha('A', -0.13, 0.35 + 0.030))         # justo donde baja un dedo
    assert estorba(b, ficha('A', -0.13 + 0.010, 0.35 - 0.035))
    assert not estorba(b, ficha('A', -0.13, 0.35 + 0.045))     # más allá del dedo
    assert not estorba(b, ficha('A', -0.13 + 0.022, 0.35))     # pegada por arriba: ahí no bajan
    girada = ficha('B', -0.13, 0.35, pi / 2)                   # ahora los lados son +X y -X
    assert estorba(girada, ficha('A', -0.13 + 0.030, 0.35))
    assert not estorba(girada, ficha('A', -0.13, 0.35 + 0.030))


def test_si_puede_elige_una_ficha_con_sitio_para_los_dedos():
    apretada, vecina = ficha('B', -0.13, 0.33), ficha('A', -0.13, 0.36)
    libre = ficha('B', -0.18, 0.40)
    o = Orquestador()
    o.palabra('B', True)
    o.en_home(True, t=0)
    assert o.fichas([apretada, vecina], stamp=1) == Estado.SIN_FICHA
    assert o.motivos == ['apretada']
    o.reintentar(t=2)
    assert o.fichas([apretada, vecina, libre], stamp=3) == Estado.COGER and o.ficha == libre


def test_una_ficha_ya_cogida_no_estorba_aunque_se_siga_publicando():
    """El nodo falso de fichas las publica siempre todas."""
    b, a = ficha('B', -0.13, 0.33), ficha('A', -0.13, 0.363, pi / 2)
    o = Orquestador()
    o.palabra('AB', True)
    o.en_home(True, t=0)
    assert o.fichas([b, a], stamp=1) == Estado.COGER and o.ficha == a
    o.cogida(True)
    o.dejada(True)
    o.en_home(True, t=2)
    assert o.fichas([b, a], stamp=3) == Estado.COGER and o.ficha == b


def test_las_fichas_de_ejemplo_tienen_sitio():
    paquetes = os.path.join(os.path.dirname(__file__), '..', '..')
    ruta = os.path.join(paquetes, 'signos_bringup', 'config', 'mesa.yaml')
    with open(ruta, encoding='utf-8') as f:
        ejemplo = yaml.safe_load(f)['fichas']['simulacion']
    assert not any(estorba(a, b) for a in ejemplo for b in ejemplo if a is not b)
