"""
Bandeja: detectar los ArUco, enderezar la imagen y pasar de píxel a mm.

Es la base común de los métodos clásico y DL, y no depende de ROS.
Sigue el material de ArUco de clase (DICT_4X4_50, marcadores de 80 mm, ArucoDetector)
y su recomendación: homografía con cv2.findHomography usando las esquinas de todos los
marcadores frente a sus esquinas reales, y cv2.warpPerspective para enderezar.

Colocación: 4 ArUco sueltos en las esquinas de la bandeja, vistos desde la cámara:

    0 ---- 1
    |      |
    2 ---- 3

Coordenadas de la bandeja (mm): origen en el centro del ArUco 0, +X hacia el ArUco 1
y +Y hacia el ArUco 2. Para pasarlas al marco world del robot está bandeja_a_world, con dos
datos que se miden en el laboratorio (B3): el centro del ArUco 0 en world y el ángulo 0 -> 1.

Lente: si hay calibracion_camara.json (de herramientas/aruco/calibrar.py), se corrige la
distorsión de la imagen entera con corregir_lente ANTES de detectar los ArUco. Así todo lo que
viene después (homografía, enderezar, detección de fichas) trabaja ya sin distorsión.
"""

import json
import math
import os

import cv2
import numpy as np

LADO_ARUCO_MM = 80.0  # lado del marcador, borde negro incluido
ANCHO_MM = 300.0  # entre los centros de los ArUco 0 y 1 (PROVISIONAL: falta medir)
FONDO_MM = 250.0  # entre los centros de los ArUco 0 y 2 (PROVISIONAL: falta medir)
CENTROS_MM = {0: (0.0, 0.0), 1: (ANCHO_MM, 0.0), 2: (0.0, FONDO_MM), 3: (ANCHO_MM, FONDO_MM)}

DETECTOR = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
MAPAS_LENTE = {}  # mapas de corregir_lente ya calculados, por (alto, ancho, k1, k2)


def cargar_calibracion(ruta):
    """Lee calibracion_camara.json (k1, k2) de calibrar.py. Devuelve None si no existe."""
    if not os.path.exists(ruta):
        return None
    with open(ruta, encoding='utf-8') as f:
        return json.load(f)


def corregir_lente(imagen, calibracion):
    """
    Quita la distorsión de la lente a toda la imagen. Sin calibración, la devuelve tal cual.

    Es el modelo de LensModel.undistort (medir_arucos.py de clase): con c el centro de la imagen
    y R su semidiagonal, un punto p se corrige a c + R·v·(1 + k1·r² + k2·r⁴), con v = (p - c)/R.
    Para la imagen hace falta lo contrario: de qué píxel de la original viene cada píxel de la
    corregida. Se despeja v con unas pocas iteraciones y se usa cv2.remap.
    Los mapas solo dependen del tamaño y de la calibración: se calculan una vez y se reutilizan.
    """
    if not calibracion or (calibracion['k1'] == 0 and calibracion['k2'] == 0):
        return imagen
    k1, k2 = calibracion['k1'], calibracion['k2']
    alto, ancho = imagen.shape[:2]
    clave = (alto, ancho, k1, k2)
    if clave not in MAPAS_LENTE:
        MAPAS_LENTE[clave] = _mapas_lente(alto, ancho, k1, k2)
    mapa_x, mapa_y = MAPAS_LENTE[clave]
    return cv2.remap(imagen, mapa_x, mapa_y, cv2.INTER_LINEAR)


def _mapas_lente(alto, ancho, k1, k2):
    """Para cada píxel de la imagen corregida, la x y la y del píxel de la original."""
    centro = np.float32([ancho / 2, alto / 2])
    semidiagonal = np.hypot(ancho, alto) / 2
    filas, columnas = np.indices((alto, ancho), np.float32)
    u = (np.dstack([columnas, filas]) - centro) / semidiagonal  # píxeles de la corregida
    v = u.copy()
    for _ in range(10):  # v = u / (1 + k1·r² + k2·r⁴), con r calculado con la v anterior
        r2 = (v ** 2).sum(axis=2, keepdims=True)
        v = u / (1 + k1 * r2 + k2 * r2 ** 2)
    mapa = (centro + semidiagonal * v).astype(np.float32)
    return mapa[..., 0].copy(), mapa[..., 1].copy()


def esquinas_mm(id_aruco):
    """Devuelve las 4 esquinas reales de un ArUco en el orden de OpenCV (sup-izq, sup-der...)."""
    cx, cy = CENTROS_MM[id_aruco]
    m = LADO_ARUCO_MM / 2
    return np.array([[cx - m, cy - m], [cx + m, cy - m],
                     [cx + m, cy + m], [cx - m, cy + m]], np.float32)


def detectar_aruco(imagen):
    """Detecta los ArUco de la bandeja y devuelve {id: esquinas (4, 2) en píxeles}."""
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    esquinas, ids, _ = DETECTOR.detectMarkers(gris)
    if ids is None:
        return {}
    return {int(i): e.reshape(4, 2) for i, e in zip(ids.flatten(), esquinas)
            if int(i) in CENTROS_MM}


def calcular_homografia(esquinas_px, minimo=3):
    """
    Calcula la homografía píxel -> mm con las esquinas de todos los ArUco que se ven.

    Con 3 ArUco (12 esquinas) sigue siendo fiable; con menos devuelve None. minimo=1 solo
    para hacer datasets con fotos donde se ve un ArUco: lejos de él el error crece.
    """
    if len(esquinas_px) < minimo:
        return None
    ids = sorted(esquinas_px)
    px = np.concatenate([esquinas_px[i] for i in ids])
    mm = np.concatenate([esquinas_mm(i) for i in ids])
    homografia, _ = cv2.findHomography(px, mm)
    return homografia


def px_a_mm(homografia, puntos_px):
    """Convierte puntos (N, 2) de píxeles de la imagen a mm de la bandeja."""
    puntos = np.float32(puntos_px).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(puntos, homografia).reshape(-1, 2)


def enderezar(imagen, homografia, px_por_mm=2.0):
    """
    Devuelve la bandeja vista desde arriba, entre los centros de los ArUco.

    En la imagen enderezada, el píxel (u, v) es el punto (u / px_por_mm, v / px_por_mm) en mm.
    """
    escala = np.array([[px_por_mm, 0, 0], [0, px_por_mm, 0], [0, 0, 1]])
    tamano = (round(ANCHO_MM * px_por_mm), round(FONDO_MM * px_por_mm))
    return cv2.warpPerspective(imagen, escala @ homografia, tamano)


def bandeja_a_world(x_mm, y_mm, theta, aruco_0, angulo_0_1):
    """
    Pasa una ficha de la bandeja (mm, theta en rad) al marco world del robot (m, rad).

    aruco_0: centro del ArUco 0 en world (x, y) en metros. angulo_0_1: dirección del ArUco 0
    al 1 en world, en rad. Las dos se miden en el laboratorio llevando la pinza a los ArUco.

    La cámara mira desde arriba, pero en la imagen la Y va hacia abajo y en world (z hacia
    arriba) la Y "de la pantalla" va hacia arriba. Por eso no es solo un giro: es una
    reflexión. El eje X de la bandeja en world es (cos a, sin a) y el Y es (sin a, -cos a),
    y por la reflexión theta cambia de signo: theta_world = a - theta.
    """
    a = angulo_0_1
    x = aruco_0[0] + (x_mm * math.cos(a) + y_mm * math.sin(a)) / 1000
    y = aruco_0[1] + (x_mm * math.sin(a) - y_mm * math.cos(a)) / 1000
    return x, y, math.remainder(a - theta, 2 * math.pi)


def colocacion_desde_aruco(centro_0, centro_1):
    """
    Devuelve (aruco_0, angulo_0_1) a partir de los centros de los ArUco 0 y 1 en world (m).

    Son las dos medidas de B3: se lleva la pinza encima del centro de cada ArUco y se apunta
    su posición. El centro del ArUco 2 sirve para comprobar el resultado.
    """
    angulo_0_1 = math.atan2(centro_1[1] - centro_0[1], centro_1[0] - centro_0[0])
    return (centro_0[0], centro_0[1]), angulo_0_1
