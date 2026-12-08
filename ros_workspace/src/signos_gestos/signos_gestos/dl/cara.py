"""Estado de la cara en cada fotograma con MediaPipe (vía DL). Tarea K2.

Qué hace
--------
Ofrece la función común a las dos vías para la cámara de la cara:

    estado_cara(frame_bgr) -> 'normal' | 'guino' | 'ojos_cerrados' |
                             'inclinada' | 'sin_cara'

Por dentro:
    1. Detecta los puntos de la cara con FaceLandmarker (sesión 5).
    2. Calcula la apertura de cada ojo mediante los puntos de los párpados.
    3. Calcula la inclinación con la línea entre los centros de los ojos.
    4. Clasifica el estado de la cara mediante las medidas obtenidas.

comun/control.py convierte esos estados en eventos (empezar, borrar, terminar).

Técnicas: FaceLandmarker de MediaPipe (sesión 5), distancias euclídeas
y ángulo de la recta entre dos puntos.

El modelo se descarga con herramientas/descargar_modelos_cara.py.

Pruebas: test/test_cara_dl.py.
"""
import math
import os

import cv2

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELO_CARA = os.path.join(RAIZ, 'modelos', 'face_landmarker.task')

# Puntos de MediaPipe: extremos del ojo, párpado superior e inferior.
OJO_DERECHO = (33, 133, 159, 145)
OJO_IZQUIERDO = (362, 263, 386, 374)

# Valores iniciales: se ajustan con los vídeos de entrenamiento.
UMBRAL_APERTURA = 0.17       # por debajo se considera cerrado
UMBRAL_INCLINACION = 15      # grados respecto a la horizontal

_detector = None


def crear_detector():
    """Carga el FaceLandmarker en modo imagen (una sola vez)."""
    global _detector

    if _detector is None:
        if not os.path.exists(MODELO_CARA):
            raise FileNotFoundError(
                f'No existe {MODELO_CARA}. Descárgalo con '
                'herramientas/descargar_modelos_cara.py')

        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        with open(MODELO_CARA, 'rb') as fichero:
            opciones = vision.FaceLandmarkerOptions(
                base_options=mpt.BaseOptions(
                    model_asset_buffer=fichero.read()),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1)

        _detector = vision.FaceLandmarker.create_from_options(opciones)

    return _detector


def detectar(frame_bgr):
    """Devuelve los puntos faciales en píxeles, o None si no hay cara."""
    import mediapipe as mp

    alto, ancho = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    imagen = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb)

    resultado = crear_detector().detect(imagen)

    if not resultado.face_landmarks:
        return None

    # Convertir las coordenadas normalizadas a píxeles
    return [(p.x * ancho, p.y * alto)
            for p in resultado.face_landmarks[0]]


def apertura_ojo(puntos, indices):
    """Relación entre la apertura del ojo y su anchura."""
    a, b, superior, inferior = [puntos[i] for i in indices]

    anchura = math.dist(a, b)
    apertura = math.dist(superior, inferior)

    if anchura == 0:
        return 0.0

    return apertura / anchura


def centro_ojo(puntos, indices):
    """Centro del ojo a partir de sus dos extremos."""
    a, b = [puntos[i] for i in indices[:2]]

    return ((a[0] + b[0]) / 2,
            (a[1] + b[1]) / 2)


def angulo_ojos(puntos):
    """Ángulo en grados de la recta entre los centros de los ojos."""
    a = centro_ojo(puntos, OJO_DERECHO)
    b = centro_ojo(puntos, OJO_IZQUIERDO)

    # Ordenar los puntos de izquierda a derecha en la imagen
    if b[0] < a[0]:
        a, b = b, a

    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def clasificar_cara(apertura_derecha, apertura_izquierda, angulo):
    """Decide el estado de la cara a partir de las medidas. Se prueba sola."""
    if abs(angulo) > UMBRAL_INCLINACION:
        return 'inclinada'

    derecho_cerrado = apertura_derecha < UMBRAL_APERTURA
    izquierdo_cerrado = apertura_izquierda < UMBRAL_APERTURA

    if derecho_cerrado and izquierdo_cerrado:
        return 'ojos_cerrados'

    if derecho_cerrado or izquierdo_cerrado:
        return 'guino'

    return 'normal'


def estado_cara(frame_bgr):
    """Función común a las dos vías: estado de la cara en el fotograma."""
    if frame_bgr is None or frame_bgr.size == 0:
        return 'sin_cara'

    puntos = detectar(frame_bgr)

    if puntos is None:
        return 'sin_cara'

    derecha = apertura_ojo(puntos, OJO_DERECHO)
    izquierda = apertura_ojo(puntos, OJO_IZQUIERDO)
    angulo = angulo_ojos(puntos)

    return clasificar_cara(derecha, izquierda, angulo)