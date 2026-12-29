"""Cuentas de coger y dejar fichas, sin ROS (C2). Ángulos en rad en el plano XY de world."""

from math import asin, atan2, cos, hypot, pi, radians, sin


def normalizar(angulo: float, periodo: float = 2 * pi) -> float:
    """Lleva el ángulo a [-periodo/2, periodo/2)."""
    return (angulo + periodo / 2) % periodo - periodo / 2


# Con la pinza hacia abajo: cierre de los dedos = DESFASE_CIERRE + base - muñeca (medido en simulación)
DESFASE_CIERRE = pi / 2


def muneca(cierre: float, base: float) -> float:
    """Ángulo de la muñeca (wrist_3) para que los dedos cierren en `cierre`."""
    return normalizar(DESFASE_CIERRE + base - cierre)


def cierre_coger(theta: float, theta_destino: float, base_palabra: float) -> float:
    """Dirección de cierre para coger la ficha: perpendicular a theta (lado de 18 mm).

    Hay dos opciones (giradas 180°); se elige la que deja la muñeca más cerca de 0 al dejarla,
    porque MoveIt no sabe pasar la muñeca por ±pi.
    """
    opciones = (theta + pi / 2, theta - pi / 2)
    mejor = min(opciones, key=lambda c: abs(muneca(cierre_dejar(theta, c, theta_destino), base_palabra)))
    return normalizar(mejor)


def cierre_dejar(theta: float, cierre: float, theta_destino: float) -> float:
    """Dirección de cierre al dejar la ficha con la letra en theta_destino."""
    return normalizar(theta_destino + cierre - theta)


# La muñeca no queda en la línea de la base: va desplazada esto hacia un lado (medido en simulación)
DESPLAZAMIENTO_MUNECA = 0.1314


def base_para(x: float, y: float) -> float:
    """Ángulo de la base (shoulder_pan) con el que la muñeca, con la pinza hacia abajo, puede ponerse en (x, y)."""
    return normalizar(atan2(y, x) + asin(min(1.0, DESPLAZAMIENTO_MUNECA / hypot(x, y))) - pi)


def postura_encima(x: float, y: float, cierre: float, home: list) -> list:
    """Postura parecida a la que hay que tener sobre (x, y): home con la base y la muñeca ya giradas."""
    base = base_para(x, y)
    return [base, *home[1:5], muneca(cierre, base)]


# Cuánto se puede apartar cada articulación de la postura esperada. Sobre la bandeja se apartan 60° como mucho; con el
# codo al revés o una vuelta de más, más de 110° (simulación, 23-12)
CAMBIO_MAX = radians(90)
# Lo que se puede desviar una articulación de su camino directo para esquivar algo
DESVIO_MAX = radians(30)
# Lo que puede girar una articulación en una línea recta: las nuestras son de 15 cm como mucho y giran menos de 45°
GIRO_MAX_RECTA = radians(60)


# Lo que se deja girar para ir a home al empezar. Trabajando, la base va de -89° a 20° y la muñeca gira media vuelta;
# con más, el brazo barrería sitios por los que nunca pasa y que MoveIt no conoce (personas, otras mesas)
GIRO_MAX_BASE = radians(120)
GIRO_MAX_HOME = radians(185)


def mas_cercana(angulo: float, referencia: float) -> float:
    """El mismo ángulo, con las vueltas enteras que lo dejan más cerca de `referencia`."""
    return referencia + normalizar(angulo - referencia)


def misma_postura(articulaciones: list, referencia: list) -> bool:
    """Di si el brazo está colocado como en `referencia`: ni el codo al revés ni vueltas de más."""
    return all(abs(a - r) <= CAMBIO_MAX for a, r in zip(articulaciones, referencia))


def muy_girado(articulaciones: list, home: list) -> bool:
    """Di si para ir a home habría que dar media vuelta a la base o una vuelta entera a otra articulación."""
    giros = [abs(a - h) for a, h in zip(articulaciones, home)]
    return giros[0] > GIRO_MAX_BASE or max(giros) > GIRO_MAX_HOME


def giro_maximo(puntos: list) -> float:
    """Lo que gira la articulación que más se mueve en una trayectoria (lista de posturas)."""
    return max(max(a) - min(a) for a in zip(*puntos))


def desvio(puntos: list) -> float:
    """Lo que más se aparta una articulación del camino directo entre la primera postura y la última."""
    return max(max(a) - min(a) - abs(a[-1] - a[0]) for a in zip(*puntos))


def girar_z(q: tuple, angulo: float) -> tuple:
    """Cuaternión (x, y, z, w) girado `angulo` en Z."""
    x, y, z, w = q
    s, c = sin(angulo / 2), cos(angulo / 2)
    return (c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z)


def rotar(q: tuple, v: tuple) -> tuple:
    """El vector v (x, y, z) girado por el cuaternión q (x, y, z, w)."""
    qx, qy, qz, qw = q
    x, y, z = v
    tx, ty, tz = 2 * (qy * z - qz * y), 2 * (qz * x - qx * z), 2 * (qx * y - qy * x)
    return (x + qw * tx + qy * tz - qz * ty, y + qw * ty + qz * tx - qx * tz, z + qw * tz + qx * ty - qy * tx)


def posicion_hueco(config: dict, n: int) -> tuple:
    """(x, y) del hueco n de la zona de la palabra."""
    palabra = config["palabra"]
    x0, y0 = palabra["hueco_0"]
    return x0 + n * palabra["separacion"], y0


def alturas(config: dict) -> tuple:
    """Altura de la muñeca (z_coger, z_dejar): en la bandeja y en la mesa."""
    robot, z_mesa = config["robot"], config["mesa"]["z"]
    punta = robot["altura_agarre"] + robot["longitud_pinza"]
    return z_mesa + config["bandeja"]["grosor_base"] + punta, z_mesa + punta + robot["margen_dejar"]


def objeto_cercano(objetos: dict, x: float, y: float, tolerancia: float = 0.01):
    """Id del objeto {id: (x, y)} a menos de `tolerancia` de (x, y), o None."""
    cerca = [(hypot(ox - x, oy - y), ident) for ident, (ox, oy) in objetos.items()]
    distancia, ident = min(cerca, default=(None, None))
    return ident if cerca and distancia < tolerancia else None
