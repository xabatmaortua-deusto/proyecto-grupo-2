"""Tests de signos_robot/geometria.py. Se ejecuta desde signos_robot/: python -m pytest test/test_geometria.py"""

import os
from math import atan2, cos, isclose, pi, radians

import yaml

from signos_robot.geometria import (alturas, base_para, cierre_coger, cierre_dejar, desvio, girar_z, giro_maximo,
                                    mas_cercana, misma_postura, muneca, muy_girado, normalizar, objeto_cercano,
                                    posicion_hueco, postura_encima, rotar)

RUTA_MESA = os.path.join(os.path.dirname(__file__), "..", "..", "signos_bringup", "config", "mesa.yaml")


def cargar():
    with open(RUTA_MESA) as f:
        return yaml.safe_load(f)


def yaw(q):
    return 2 * atan2(q[2], q[3])


def test_cierre_coger_perpendicular_a_la_letra_y_muneca_lejos_de_pi_al_dejar():
    for theta in (0.0, 0.8, -0.5, 1.57, 3.0, -2.9):
        for base in (-1.55, 0.0, 1.0):
            cierre = cierre_coger(theta, pi / 2, base)
            assert isclose(cos(cierre - theta), 0.0, abs_tol=1e-9)  # Perpendicular a la letra
            assert abs(muneca(cierre_dejar(theta, cierre, pi / 2), base)) <= pi / 2 + 1e-9


def test_cierre_dejar_deja_la_letra_derecha():
    # La ficha gira lo mismo que los dedos
    for theta, cierre in ((0.0, pi / 2), (0.8, 0.8 - pi / 2), (-0.5, 1.07)):
        giro_dedos = cierre_dejar(theta, cierre, pi / 2) - cierre
        assert isclose(normalizar(giro_dedos - (pi / 2 - theta)), 0.0, abs_tol=1e-9)


def test_muneca_medida_en_simulacion():
    # Medido en la postura palabra (base -1.55)
    assert isclose(muneca(0.02, -1.55), 0.0, abs_tol=0.01)
    assert isclose(muneca(-1.55, -1.55), 1.57, abs_tol=0.01)


def test_girar_z_suma_giros():
    q = girar_z(girar_z((0.0, 0.0, 0.0, 1.0), 0.3), 0.5)
    assert isclose(yaw(q), 0.8, abs_tol=1e-9)
    # Pinza hacia abajo: girar en Z no la inclina
    abajo = girar_z((1.0, 0.0, 0.0, 0.0), 0.7)
    assert isclose(abajo[0] ** 2 + abajo[1] ** 2, 1.0, abs_tol=1e-9)


def test_rotar_un_vector():
    girado = rotar(girar_z((0.0, 0.0, 0.0, 1.0), pi / 2), (1.0, 0.0, 0.5))
    assert all(isclose(a, b, abs_tol=1e-9) for a, b in zip(girado, (0.0, 1.0, 0.5)))
    # Con la pinza hacia abajo (media vuelta en X), lo que era +Y y +Z pasa a ser -Y y -Z
    boca_abajo = rotar((1.0, 0.0, 0.0, 0.0), (1.0, 2.0, 3.0))
    assert all(isclose(a, b, abs_tol=1e-9) for a, b in zip(boca_abajo, (1.0, -2.0, -3.0)))


def test_huecos_en_fila_y_alcanzables():
    config = cargar()
    x0, y0 = posicion_hueco(config, 0)
    x5, y5 = posicion_hueco(config, 5)
    assert y0 == y5 and isclose(x5 - x0, 5 * config["palabra"]["separacion"])
    assert (x5 ** 2 + y5 ** 2) ** 0.5 < 0.40  # El UR3e llega cómodo hasta ~40 cm


def test_alturas_coger_en_la_bandeja_y_dejar_en_la_mesa():
    config = cargar()
    z_coger, z_dejar = alturas(config)
    punta_coger = z_coger - config["robot"]["longitud_pinza"]
    assert punta_coger > config["mesa"]["z"] + config["bandeja"]["grosor_base"]  # Los dedos no tocan el fondo
    assert punta_coger < config["mesa"]["z"] + config["fichas"]["tamano"][2]     # pero bajan hasta la ficha
    assert z_dejar - config["robot"]["longitud_pinza"] > config["mesa"]["z"]


def test_objeto_cercano():
    objetos = {"ficha_B_0": (-0.13, 0.20), "ficha_O_1": (-0.18, 0.26)}
    assert objeto_cercano(objetos, -0.132, 0.201) == "ficha_B_0"
    assert objeto_cercano(objetos, 0.0, 0.0) is None
    assert objeto_cercano({}, 0.0, 0.0) is None


# ------------------------------------------------------------------ que el brazo no dé vueltas
def grados(*valores):
    return [radians(v) for v in valores]


HOME = grados(0, -90, -90, -90, 90, 0)


def test_base_medida_en_simulacion():
    # Dónde está la muñeca (x, y) con la base en 0 (home) y en -1.55 (palabra)
    assert isclose(base_para(-0.2986, 0.1314), 0.0, abs_tol=0.01)
    assert isclose(base_para(0.1253, 0.3011), -1.55, abs_tol=0.01)


def test_postura_encima_es_home_girando_la_base_y_la_muneca():
    cierre = 0.4
    postura = postura_encima(-0.14, 0.40, cierre, HOME)
    assert postura[1:5] == HOME[1:5]
    assert isclose(postura[5], muneca(cierre, postura[0]))
    assert radians(-70) < postura[0] < radians(-40)  # Hacia la bandeja, por el camino corto


def test_misma_postura_rechaza_las_que_dan_la_vuelta_al_brazo():
    # Posturas finales que elegía MoveIt para ir encima de una ficha (simulación, 23-12)
    buena = grados(-49, -118, -61, -90, 90, -48)
    codo_al_reves = grados(-52, -179, 83, -175, 90, 147)
    vuelta_entera = grados(308, -161, 21, 229, -269, 134)
    assert misma_postura(buena, HOME[:5] + [buena[5]])
    assert not misma_postura(codo_al_reves, HOME[:5] + [codo_al_reves[5]])
    assert not misma_postura(vuelta_entera, HOME[:5] + [vuelta_entera[5]])


def test_mas_cercana_quita_las_vueltas_de_mas():
    assert isclose(mas_cercana(radians(308), radians(-50)), radians(-52))
    assert isclose(mas_cercana(radians(-269), radians(90)), radians(91))
    assert isclose(mas_cercana(0.3, 0.0), 0.3)


def test_desvio_solo_cuenta_lo_que_se_aparta_del_camino_directo():
    directo = [[0.0, 0.0], [0.5, -1.0], [1.0, -2.0]]
    rodeo = [[0.0, 0.0], [-1.5, -1.0], [1.0, -2.0]]  # La primera se va 1,5 rad hacia el otro lado
    assert isclose(desvio(directo), 0.0, abs_tol=1e-9)
    assert isclose(desvio(rodeo), 1.5)


def test_giro_maximo_ve_un_salto_aunque_vuelva():
    assert isclose(giro_maximo([[0.0, 0.0], [0.1, 2.0], [0.2, 0.0]]), 2.0)


def test_los_huecos_y_las_fichas_de_ejemplo_estan_al_alcance():
    config = cargar()
    sitios = [posicion_hueco(config, n) for n in range(config["orquestador"]["n_huecos"])]
    sitios += [(f["x"], f["y"]) for f in config["fichas"]["simulacion"]]
    assert all((x ** 2 + y ** 2) ** 0.5 < config["robot"]["alcance"] for x, y in sitios)


def test_no_va_a_home_si_el_brazo_tendria_que_dar_una_vuelta():
    home = [0.0, -pi / 2, -pi / 2, -pi / 2, pi / 2, 0.0]

    def girado(articulacion, grados):
        return [a + radians(grados) if n == articulacion else a for n, a in enumerate(home)]

    assert not muy_girado(home, home)
    assert not muy_girado([radians(-89), *home[1:]], home)      # Sobre la palabra
    assert not muy_girado(girado(5, 180), home)                 # La muñeca gira hasta media vuelta al dejar
    assert not muy_girado([0.0, -pi / 2, 0.0, -pi / 2, 0.0, 0.0], home)  # Vertical: así arranca la simulación
    assert muy_girado(girado(0, 300), home) and muy_girado(girado(0, -300), home)  # Una vuelta de más
    assert muy_girado(girado(0, 179), home)                     # Mirando hacia atrás
    assert muy_girado(girado(3, 360), home)
