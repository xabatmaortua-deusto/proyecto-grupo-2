"""Estado de la cara en cada fotograma con clasificadores Haar (vía clásica).

Qué hace
--------
Ofrece la función común a las dos vías para la cámara de la cara:

    estado_cara(frame_bgr) -> 'normal' | 'guino' | 'ojos_cerrados' | 'inclinada' | 'sin_cara'

comun/control.py convierte esos estados en eventos (empezar, borrar, terminar).

Por dentro:
    1. Busca la cara más grande con el clasificador Haar de caras frontales (sesión 5, Demo 7).
    2. Si no la encuentra, gira la imagen ±ANGULO_GIRO con cv2.warpAffine (Práctica 4) y la vuelve
       a buscar: el clasificador frontal no ve caras muy inclinadas, así que una cara que solo
       aparece al girar la imagen es una cabeza inclinada.
    3. Busca los ojos con el clasificador Haar de ojos en la mitad de arriba de la cara. Este
       clasificador encuentra los ojos ABIERTOS: un ojo cerrado no se detecta.
    4. Decide con clasificar_cara():
           cara inclinada (por el giro o por la línea entre los ojos)   → 'inclinada'
           ojo en las dos mitades de la cara                             → 'normal'
           ojo solo en una mitad                                         → 'guino'
           ningún ojo                                                    → 'ojos_cerrados'

Los ficheros .xml de Haar no vienen con OpenCV 5: se descargan con
herramientas/descargar_modelos_cara.py en la carpeta modelos/ (fuera de git).

Técnicas: clasificadores Haar (sesión 5), cv2.cvtColor y cv2.warpAffine (Práctica 4) y el ángulo
de la recta entre dos puntos. Todas vistas en clase.

Pruebas: test/test_cara_clasico.py (la decisión, con rectángulos inventados) y
herramientas/probar_cara.py (en directo con la cámara).
"""
import math
import os

import cv2

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CARPETA_MODELOS = os.path.join(RAIZ, 'modelos')
FICHERO_CARAS = 'haarcascade_frontalface_default.xml'
# El de ojos «con gafas» se usa en muchos detectores de parpadeo porque casi nunca detecta un ojo
# cerrado. Si con nuestra cámara funciona peor, se puede probar haarcascade_eye.xml.
FICHERO_OJOS = 'haarcascade_eye_tree_eyeglasses.xml'

# Valores iniciales: se ajustan con los vídeos de gestos de cara de entrenamiento.
ESCALA = 1.1                    # parámetros de detectMultiScale, como en la Demo 7
VECINOS_CARA = 5
VECINOS_OJOS = 5
FRACCION_MIN_CARA = 0.15        # la cara ocupa al menos esta fracción del alto de la imagen
FRACCION_ZONA_OJOS = 0.6        # los ojos se buscan en el 60 % de arriba de la cara
ANGULO_GIRO = 25                # grados que se gira la imagen para buscar una cara inclinada
UMBRAL_INCLINACION = 15         # grados de la línea entre los ojos para contar como inclinada

_clasificadores = {}


def _clasificador(nombre):
    """Carga un clasificador Haar de modelos/ (una sola vez)."""
    if nombre not in _clasificadores:
        ruta = os.path.join(CARPETA_MODELOS, nombre)
        clasificador = cv2.CascadeClassifier(ruta)
        if clasificador.empty():
            raise FileNotFoundError(
                f'No se pudo cargar {ruta}. Descárgalo con herramientas/descargar_modelos_cara.py')
        _clasificadores[nombre] = clasificador
    return _clasificadores[nombre]


def cara_mas_grande(gris):
    """Rectángulo (x, y, w, h) de la cara más grande, o None."""
    lado = int(FRACCION_MIN_CARA * gris.shape[0])
    caras = _clasificador(FICHERO_CARAS).detectMultiScale(
        gris, scaleFactor=ESCALA, minNeighbors=VECINOS_CARA, minSize=(lado, lado))
    if len(caras) == 0:
        return None
    return tuple(int(v) for v in max(caras, key=lambda c: c[2] * c[3]))


def girar(gris, angulo):
    """Gira la imagen alrededor de su centro (cv2.warpAffine, Práctica 4)."""
    alto, ancho = gris.shape[:2]
    matriz = cv2.getRotationMatrix2D((ancho / 2, alto / 2), angulo, 1.0)
    return cv2.warpAffine(gris, matriz, (ancho, alto))


def ojos_en(gris, cara):
    """Rectángulos de los ojos dentro de la cara, en coordenadas de la imagen entera."""
    x, y, w, h = cara
    zona = gris[y:y + int(FRACCION_ZONA_OJOS * h), x:x + w]
    lado = max(w // 10, 1)
    ojos = _clasificador(FICHERO_OJOS).detectMultiScale(
        zona, scaleFactor=ESCALA, minNeighbors=VECINOS_OJOS, minSize=(lado, lado))
    return [(int(ox) + x, int(oy) + y, int(ow), int(oh)) for ox, oy, ow, oh in ojos]


def angulo_ojos(ojo_a, ojo_b):
    """Ángulo (grados, de -90 a 90) de la recta entre los centros de dos ojos con la horizontal."""
    (xa, ya), (xb, yb) = [(x + w / 2, y + h / 2) for x, y, w, h in (ojo_a, ojo_b)]
    if xb < xa:
        xa, ya, xb, yb = xb, yb, xa, ya
    return math.degrees(math.atan2(yb - ya, xb - xa))


def clasificar_cara(cara, ojos, girada=False):
    """Decide el estado de la cara a partir de lo detectado. No usa la imagen: se prueba sola.

    cara: (x, y, w, h) o None. ojos: lista de (x, y, w, h). girada: la cara solo se ha encontrado
    girando la imagen.
    """
    if girada:
        return 'inclinada'
    if cara is None:
        return 'sin_cara'
    x, _, w, _ = cara
    centro = x + w / 2
    izquierda = [o for o in ojos if o[0] + o[2] / 2 < centro]
    derecha = [o for o in ojos if o[0] + o[2] / 2 >= centro]
    if izquierda and derecha:
        # El ojo más grande de cada mitad: a veces se detecta también una ceja o la nariz
        a = max(izquierda, key=lambda o: o[2] * o[3])
        b = max(derecha, key=lambda o: o[2] * o[3])
        if abs(angulo_ojos(a, b)) > UMBRAL_INCLINACION:
            return 'inclinada'
        return 'normal'
    if izquierda or derecha:
        return 'guino'
    return 'ojos_cerrados'


def detectar(frame_bgr):
    """Lo que encuentra en el fotograma: (cara, ojos, girada). Lo usa también probar_cara.py."""
    gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    cara = cara_mas_grande(gris)
    if cara is not None:
        return cara, ojos_en(gris, cara), False
    for angulo in (ANGULO_GIRO, -ANGULO_GIRO):
        if cara_mas_grande(girar(gris, angulo)) is not None:
            return None, [], True
    return None, [], False


def estado_cara(frame_bgr):
    """Función común a las dos vías: el estado de la cara en este fotograma."""
    if frame_bgr is None:
        return 'sin_cara'
    return clasificar_cara(*detectar(frame_bgr))
