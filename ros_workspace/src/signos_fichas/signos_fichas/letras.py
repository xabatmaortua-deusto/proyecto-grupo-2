"""
Etapa 3: qué letra tiene un recorte de ficha y cuántos cuartos de vuelta la dejan derecha.

Las fichas reales son de Scrabble: no tienen raya, así que el giro sale de la forma de la letra.

Clásico: se saca la máscara de la letra y se compara con una plantilla de cada letra en sus 4 giros
(y un poco inclinada, por si el recorte no está recto). Gana la que más se parece, y las dos cosas,
letra y giro, salen a la vez. Las plantillas son los trazos de cada letra (TRAZOS), copiados de la
tipografía de las fichas. La O es simétrica: su giro sale de la ficha, que es más larga a lo alto
de la letra, y no se sabe si está boca abajo.
Las letras fuera del alcance (E, F...) se parecen poco a todas y se rechazan; la C, la D y la G,
que se parecen a la O, tienen su propia plantilla para poder rechazarlas. A una letra se le pide
más parecido si no tiene los agujeros que le tocan (A 1, B 2, O 1): puede ser otra.

DL: clasificador YOLO con una clase por letra y giro (A0..W3), O y 'otra'. Se entrena con
herramientas/fichas/dataset_letras.py.
"""

import functools
import itertools
import math
import os

import cv2
import numpy as np

LADO = 32  # px del cuadrado donde se comparan letra y plantilla
LADO_RECORTE = 120  # px a los que se amplía el recorte: a 2 px/mm el trazo solo tiene 2-3 px
CORTE_MAX = 5  # px, ya ampliado: cortes del trazo que se cierran
BORDE = 0.05  # del lado del recorte: el canto oscuro de la ficha, que no se mira
UMBRALES = (1.0, 0.8, 0.65)  # x Otsu: con los bajos no se pierden los trazos flojos
LETRA_MIN = (0.15, 0.3)  # lado corto y largo de la letra, en lados del recorte: el número es menor
AGUJERO_MIN = 0.02  # un agujero ocupa al menos esto del rectángulo de la letra
INCLINACIONES = (-10, -5, 0, 5, 10)  # grados que puede estar torcida la letra en el recorte
ANCHOS_O = (0.8, 1.0, 1.25)  # la O cambia más que las otras: a veces es un óvalo
GROSOR = 0.13  # del trazo de las plantillas, en alturas de letra

# Parecido mínimo (0..1) con la plantilla. Medido con las fichas reales, también desenfocadas: las
# letras buenas dan 0.7-0.97 y las de fuera del alcance, menos de 0.8 casi siempre
PARECIDO_DOS_AGUJEROS = 0.60  # la B con los suyos: ninguna otra letra tiene dos
PARECIDO_UN_AGUJERO = 0.70  # A y O con el suyo
PARECIDO_SIN_AGUJEROS = 0.80  # L, V y W: también C, E, F y G están sin agujeros
PARECIDO_OTROS_AGUJEROS = 0.85  # la letra no tiene los agujeros que le tocan
PARECIDO_RECHAZO = 0.77  # C, D y G: una O cortada también se les parece, pero algo menos

AGUJEROS = {'A': 1, 'B': 2, 'L': 0, 'O': 1, 'V': 0, 'W': 0}  # las letras que se reconocen


def _arco(desde, hasta):
    """Trozo de la O entre dos ángulos (grados, desde la derecha y hacia abajo)."""
    return [(0.52 + 0.52 * math.cos(a), 0.5 + 0.5 * math.sin(a))
            for a in np.radians(np.linspace(desde, hasta, 33))]


# Trazos de cada letra derecha: puntos (x, y) en alturas de letra, con la y hacia abajo. La C, la D
# y la G, solo para rechazarlas
TRAZOS = {
    'A': [[(0, 1), (0.45, 0), (0.9, 1)], [(0.17, 0.64), (0.73, 0.64)]],
    'B': [[(0, 0), (0.4, 0), (0.62, 0.07), (0.68, 0.24), (0.6, 0.42), (0.4, 0.48), (0, 0.48)],
          [(0.4, 0.48), (0.66, 0.54), (0.75, 0.74), (0.66, 0.94), (0.42, 1), (0, 1), (0, 0)]],
    'C': [_arco(45, 315)],
    'D': [[(0, 0), (0, 1), (0.36, 1), (0.62, 0.9), (0.76, 0.7), (0.8, 0.5), (0.76, 0.3),
           (0.62, 0.1), (0.36, 0), (0, 0)]],
    'G': [_arco(0, 315), [(1.04, 0.5), (0.6, 0.5)]],
    'L': [[(0, 0), (0, 1), (0.62, 1)]],
    'O': [_arco(0, 360)],
    'V': [[(0, 0), (0.47, 1), (0.94, 0)]],
    'W': [[(0, 0), (0.3, 1), (0.62, 0.06), (0.94, 1), (1.24, 0)]],
}

MODELO_DL = os.path.expanduser('~/ros_workspace/modelos/letras_dl.pt')
CONFIANZA_MIN_DL = 0.5

_modelo_dl = None


def reconocer_dl(recorte, modelo=MODELO_DL):
    """Igual que reconocer_clasico, con el clasificador YOLO. confianza: la del clasificador."""
    global _modelo_dl
    if _modelo_dl is None:
        from ultralytics import YOLO  # solo hace falta con el método DL
        _modelo_dl = YOLO(modelo)
    probs = _modelo_dl.predict(recorte, verbose=False)[0].probs
    clase, confianza = _modelo_dl.names[probs.top1], float(probs.top1conf)
    if clase == 'otra' or confianza < CONFIANZA_MIN_DL:
        return '', 0, 0.0
    return clase[0], int(clase[1:] or 0), confianza  # 'A2' -> ('A', 2), 'O' -> ('O', 0)


def reconocer_clasico(recorte):
    """
    Devuelve (letra, giro, confianza), o ('', 0, 0.0) si no es una letra conocida.

    giro: np.rot90(recorte, giro) deja la letra derecha. confianza: 1.0 si la regla es clara.
    """
    letra, giro, parecido, minimo = _leer(recorte)
    if letra not in AGUJEROS or parecido < minimo:
        return '', 0, 0.0
    if letra == 'O':
        alto, ancho = recorte.shape[:2]
        giro = int(ancho > alto)
    return letra, giro, 1.0


def letra_clasico(recorte):
    """
    Devuelve (letra, giro, parecido) de la plantilla que más se parece, aunque se parezca poco.

    Si el recorte no tiene ninguna letra devuelve ('', 0, 0.0).
    """
    return _leer(recorte)[:3]


def giro_clasico(recorte, letra):
    """Devuelve el giro k (0..3) tal que np.rot90(recorte, k) deja `letra` derecha."""
    return _leer(recorte, letra)[1]


def _leer(recorte, solo_letra=None):
    """
    (letra, giro, parecido, parecido mínimo) de la máscara que mejor se lee.

    Es la que más pasa de su mínimo, no la que más se parece: una O cerrada con un umbral bajo es
    mejor prueba que la misma O abierta con otro más alto, que se parece mucho a una C.
    """
    leidas = []
    for mascara in mascaras_letra(recorte):
        letra, giro, parecido = _mas_parecida(mascara, solo_letra)
        leidas.append((letra, giro, parecido, _parecido_minimo(letra, len(agujeros(mascara)))))
    return max(leidas, key=lambda leida: leida[2] - leida[3], default=('', 0, 0.0, 0.0))


def _parecido_minimo(letra, n_agujeros):
    """Parecido que hay que pedirle a la letra, según los agujeros que se le ven."""
    if letra not in AGUJEROS:
        return PARECIDO_RECHAZO
    if n_agujeros != AGUJEROS[letra]:
        return PARECIDO_OTROS_AGUJEROS
    return (PARECIDO_SIN_AGUJEROS, PARECIDO_UN_AGUJERO, PARECIDO_DOS_AGUJEROS)[n_agujeros]


def _mas_parecida(mascara, solo_letra=None):
    """(letra, giro, parecido) de la plantilla que más se parece. solo_letra: solo las de esa."""
    clases, plantillas = _plantillas()
    # Sin @: el numpy de pip lo reparte entre todos los núcleos y se los quita al control del robot
    parecidos = (plantillas * _vector(mascara)).sum(axis=1)
    if solo_letra:
        parecidos = np.where([letra == solo_letra for letra, _ in clases], parecidos, -1)
    mejor = int(np.argmax(parecidos))
    return (*clases[mejor], min(1.0, float(parecidos[mejor])))


@functools.lru_cache
def _plantillas():
    """Devuelve ([(letra, giro)], matriz con el vector de cada plantilla en una fila)."""
    clases, vectores = [], []
    for letra in TRAZOS:
        giros, anchos = ((0,), ANCHOS_O) if letra == 'O' else (range(4), (1.0,))
        for giro, grados, ancho in itertools.product(giros, INCLINACIONES, anchos):
            # Con la ficha girada -giro cuartos de vuelta, np.rot90(recorte, giro) la endereza
            clases.append((letra, giro))
            vectores.append(_vector(plantilla_letra(letra, grados - 90 * giro, ancho)))
    return clases, np.array(vectores)


def _vector(mascara):
    """Máscara encajada en LADO x LADO, suavizada y normalizada: a @ b es su correlación."""
    suave = cv2.GaussianBlur(normalizar(mascara).astype(np.float32), (0, 0), 1.5).ravel()
    suave -= suave.mean()
    return suave / max(np.linalg.norm(suave), 1e-6)


def agujeros(mascara):
    """Tamaño de cada agujero de la letra, como fracción de su rectángulo."""
    contornos, jerarquia = cv2.findContours(mascara, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if jerarquia is None:
        return []
    _, _, w, h = cv2.boundingRect(mascara)
    huecos = [cv2.contourArea(c) / (w * h) for c, j in zip(contornos, jerarquia[0]) if j[3] >= 0]
    return [a for a in huecos if a > AGUJERO_MIN]


def mascaras_letra(recorte):
    """
    Máscaras que pueden ser la letra: las manchas oscuras de su tamaño, con varios umbrales.

    El black-hat quita la sombra: deja solo los trazos oscuros y finos. El borde del recorte no se
    mira, porque el canto oscuro de la ficha se pegaría a la letra y subiría el umbral. Con un solo
    umbral, si medio trazo es flojo, la O se queda abierta y a la W le falta un brazo.
    """
    gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
    escala = LADO_RECORTE / max(gris.shape)
    if escala > 1:
        gris = cv2.resize(gris, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)
    k = max(3, min(gris.shape) // 4) | 1  # más ancho que el trazo
    elipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    trazos = cv2.morphologyEx(gris, cv2.MORPH_BLACKHAT, elipse)
    borde = max(1, round(BORDE * min(gris.shape)))
    trazos = trazos[borde:-borde, borde:-borde].copy()
    otsu, _ = cv2.threshold(trazos, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    corte = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CORTE_MAX, CORTE_MAX))
    corto_min, largo_min = (lado * max(trazos.shape) for lado in LETRA_MIN)
    mascaras = []
    for umbral in UMBRALES:
        oscuro = (trazos > umbral * otsu).astype(np.uint8) * 255
        oscuro = cv2.morphologyEx(oscuro, cv2.MORPH_CLOSE, corte)
        n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(oscuro)
        for i in range(1, n):
            corto, largo = sorted(stats[i][2:4])
            if corto >= corto_min and largo >= largo_min:
                mascaras.append((etiquetas == i).astype(np.uint8) * 255)
    return mascaras


def plantilla_letra(letra, grados=0, ancho=1.0):
    """Máscara de la letra dibujada con sus trazos, estirada a lo ancho y girada (antihorario)."""
    alto, lado = 80, 200
    a = math.radians(grados)
    giro = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])  # y hacia abajo
    lienzo = np.zeros((lado, lado), np.uint8)
    for trazo in TRAZOS[letra]:
        puntos = (np.array(trazo) - 0.5) * [ancho, 1] @ giro.T * alto + lado / 2
        cv2.polylines(lienzo, [np.int32(np.round(puntos * 8))], False, 255, round(GROSOR * alto),
                      cv2.LINE_AA, 3)
    return lienzo


def normalizar(mascara):
    """Encaja la letra en un cuadrado de LADO px sin deformarla, para comparar sus formas."""
    x, y, w, h = cv2.boundingRect(mascara)
    if w == 0:
        return np.zeros((LADO, LADO), bool)
    escala = (LADO - 2) / max(w, h, 1)
    letra = cv2.resize(mascara[y:y + h, x:x + w],
                       (max(1, round(w * escala)), max(1, round(h * escala))))
    cuadrado = np.zeros((LADO, LADO), np.uint8)
    y0, x0 = (LADO - letra.shape[0]) // 2, (LADO - letra.shape[1]) // 2
    cuadrado[y0:y0 + letra.shape[0], x0:x0 + letra.shape[1]] = letra
    return cuadrado > 127
