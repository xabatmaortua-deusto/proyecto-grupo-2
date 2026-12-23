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

Lente: con la calibración de la cámara (camara_bandeja.yaml, ver docs/CALIBRACION.md) se corrige
la distorsión de la imagen entera con corregir_lente ANTES de detectar los ArUco. Así todo lo que
viene después (homografía, enderezar, detección de fichas) trabaja ya sin distorsión.
"""

import math
import os

import cv2
import numpy as np

from signos_fichas.calibracion import CalibracionCamara

LADO_ARUCO_MM = 80.0  # lado del marcador, borde negro incluido
ANCHO_MM = 544.5  # entre los centros de los ArUco 0 y 1 (medido el 10-12)
FONDO_MM = 340.0  # entre los centros de los ArUco 0 y 2 (medido el 10-12)
CENTROS_MM = {0: (0.0, 0.0), 1: (ANCHO_MM, 0.0), 2: (0.0, FONDO_MM), 3: (ANCHO_MM, FONDO_MM)}

DETECTOR = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
CALIBRACION = '~/ros_workspace/src/signos_bringup/config/camara_bandeja.yaml'
ARUCO_MOVIDO_PX = 3.0  # si una esquina cambia más que esto, se ha movido la cámara o la bandeja
ALPHA_ENTERA = 1.0  # al corregir se conserva la imagen entera: no se recorta ningún ArUco


def cargar_calibracion(ruta=CALIBRACION):
    """
    Lee la calibración de la cámara (camara_bandeja.yaml). Devuelve None si no existe.

    Es la CalibracionCamara de calibracion.py (la clase de la práctica 2), con alpha = 1: la
    imagen corregida se conserva entera, con bordes negros, para no perder ningún ArUco que
    esté cerca del borde de la imagen.
    """
    ruta = os.path.expanduser(ruta)
    if not os.path.exists(ruta):
        return None
    return CalibracionCamara.desde_yaml(ruta, ALPHA_ENTERA)


def corregir_lente(imagen, calibracion):
    """Quita la distorsión de la lente con la calibración. Sin calibración, la deja igual."""
    if calibracion is None:
        return imagen
    return calibracion.corregir(imagen)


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


class MemoriaAruco:
    """
    Recuerda dónde estaban los ArUco que ahora no se ven (los tapa un reflejo o una sombra).

    La cámara y la bandeja están fijas, así que siguen en el mismo sitio. Se comprueba con los que
    sí se ven: si alguno se ha movido, o ninguno se había visto antes, se olvida todo lo anterior.
    """

    def __init__(self):
        self.vistos = {}

    def completar(self, esquinas_px):
        """Añade a los ArUco de esta imagen los recordados y devuelve {id: esquinas} con todos."""
        cambios = [np.abs(esquinas - self.vistos[i]).max()
                   for i, esquinas in esquinas_px.items() if i in self.vistos]
        if not cambios or max(cambios) > ARUCO_MOVIDO_PX:
            self.vistos = {}
        self.vistos.update(esquinas_px)
        return dict(self.vistos)


def calcular_homografia(esquinas_px, minimo=3, matriz=None):
    """
    Calcula la homografía píxel -> mm con las esquinas de todos los ArUco que se ven.

    Con 3 ArUco (12 esquinas) sigue siendo fiable; con menos devuelve None. minimo=1 solo
    para hacer datasets con fotos donde se ve un ArUco: lejos de él el error crece.

    matriz: la de la cámara, con la imagen ya corregida. Si no se ven los 4 ArUco, los que faltan
    dejan parte de la bandeja sin sujetar y la homografía se deforma allí (con 2, hasta 7-8 mm de
    error de media). Con la matriz se busca solo dónde está la cámara (6 números en vez de 8) y el
    error baja a menos de la mitad.
    """
    if len(esquinas_px) < minimo:
        return None
    ids = sorted(esquinas_px)
    px = np.concatenate([esquinas_px[i] for i in ids])
    mm = np.concatenate([esquinas_mm(i) for i in ids])
    if matriz is not None and len(ids) < len(CENTROS_MM):
        return _homografia_de_la_pose(px, mm, matriz)
    homografia, _ = cv2.findHomography(px, mm)
    return homografia


def _homografia_de_la_pose(px, mm, matriz):
    """Homografía píxel -> mm a partir de la posición de la cámara respecto a la bandeja."""
    puntos = np.c_[mm, np.zeros(len(mm), np.float32)]  # la bandeja es el plano z = 0
    _, giro, posicion = cv2.solvePnP(puntos, px, matriz, None, flags=cv2.SOLVEPNP_IPPE)
    giro, posicion = cv2.solvePnPRefineLM(puntos, px, matriz, None, giro, posicion)
    ejes, _ = cv2.Rodrigues(giro)
    return np.linalg.inv(matriz @ np.c_[ejes[:, 0], ejes[:, 1], posicion])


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
