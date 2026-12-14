"""
Etapa 3: qué letra tiene un recorte de ficha y cuántos cuartos de vuelta la dejan derecha.

Las fichas reales son de Scrabble: no tienen raya, así que el giro sale de la forma de la letra.

Letra, por agujeros y cortes con líneas (no depende del giro):
- 2 agujeros: B.   1 agujero: O si es grande, A si es pequeño.
- Sin agujeros: L, V o W según cuántos trazos corta una línea horizontal (1, 2 o 4).
Giro: se compara la letra en sus 4 giros con una plantilla de la letra derecha (cv2.putText) y
gana el que más se parece. La O es simétrica: su giro no se puede saber y se devuelve 0.
Letras fuera del alcance: la E (3 cortes) y la C (se parece poco a la V) se rechazan; la D pasa
por O y la M por W.

DL: clasificador YOLO con una clase por letra y giro (A0..W3), O y 'otra'. Se entrena con
herramientas/fichas/dataset_letras.py.
"""

import os

import cv2
import numpy as np

LADO = 32  # px del cuadrado donde se comparan letra y plantilla
AGUJERO_MIN = 0.02  # un agujero ocupa al menos esto del rectángulo de la letra
AGUJERO_O = 0.25  # el de la O ocupa ~50 % y el de la A ~8 % (vídeos del 26-11)
PARECIDO_MIN = 0.27  # IoU con la plantilla: las letras reales dan >= 0.27 y la C ~0.2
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
    letra, giro, parecido = letra_clasico(recorte)
    if not letra or parecido < PARECIDO_MIN:
        return '', 0, 0.0
    return letra, giro, 1.0


def letra_clasico(recorte):
    """
    Devuelve (letra, giro, parecido): letra, giro k que la deja derecha e IoU con la plantilla.

    Si no encuentra una letra conocida devuelve ('', 0, 0.0).
    """
    mascara = mascara_letra(recorte)
    letra = _letra(mascara)
    if not letra:
        return '', 0, 0.0
    parecidos = _parecidos(normalizar(mascara), letra)
    giro = 0 if letra == 'O' else int(np.argmax(parecidos))
    return letra, giro, float(max(parecidos))


def giro_clasico(recorte, letra):
    """Devuelve el giro k (0..3) tal que np.rot90(recorte, k) deja `letra` derecha."""
    return int(np.argmax(_parecidos(normalizar(mascara_letra(recorte)), letra)))


def _letra(mascara):
    """Letra por agujeros y cortes, o '' si no es ninguna conocida."""
    if not mascara.any():
        return ''
    huecos = agujeros(mascara)
    if len(huecos) == 2:
        return 'B'
    if len(huecos) == 1:
        return 'O' if huecos[0] > AGUJERO_O else 'A'
    if not huecos:
        return {1: 'L', 2: 'V', 4: 'W'}.get(cortes(normalizar(mascara)), '')  # 3: la E
    return ''


def _parecidos(mascara, letra):
    """Parecido (IoU) de la letra en sus 4 giros con la plantilla de `letra` derecha."""
    plantilla = normalizar(plantilla_letra(letra))
    return [iou(np.rot90(mascara, k), plantilla) for k in range(4)]


def agujeros(mascara):
    """Tamaño de cada agujero de la letra, como fracción de su rectángulo."""
    contornos, jerarquia = cv2.findContours(mascara, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if jerarquia is None:
        return []
    _, _, w, h = cv2.boundingRect(mascara)
    huecos = [cv2.contourArea(c) / (w * h) for c, j in zip(contornos, jerarquia[0]) if j[3] >= 0]
    return [a for a in huecos if a > AGUJERO_MIN]


def cortes(mascara):
    """
    Trazos que corta una línea horizontal a media altura, en el giro donde corta más.

    Se toma la mediana de las filas entre el 30 y el 60 % de la altura de la letra.
    """
    mas = 0
    for k in range(4):
        girada = np.rot90(mascara, k)
        filas = np.flatnonzero(girada.any(axis=1))
        alto = filas[-1] - filas[0]
        tramos = [np.count_nonzero(np.diff(girada[y].astype(np.int8)) == 1) + girada[y][0]
                  for y in range(filas[0] + int(0.3 * alto), filas[0] + int(0.6 * alto) + 1)]
        mas = max(mas, int(np.median(tramos)))
    return mas


def mascara_letra(recorte):
    """
    Máscara de la letra: la mancha oscura más grande que no toca el borde del recorte.

    Así se quedan fuera el número pequeño de Scrabble y el canto oscuro que a veces entra por
    los bordes. El black-hat quita la sombra: deja solo los trazos oscuros y finos.
    """
    gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
    k = max(3, min(gris.shape) // 4) | 1  # más ancho que el trazo
    elipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    trazos = cv2.morphologyEx(gris, cv2.MORPH_BLACKHAT, elipse)
    _, oscuro = cv2.threshold(trazos, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(oscuro)
    alto, ancho = oscuro.shape
    mejor, area_mejor = 0, 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        toca_borde = x == 0 or y == 0 or x + w == ancho or y + h == alto
        if not toca_borde and area > area_mejor:
            mejor, area_mejor = i, area
    return (etiquetas == mejor).astype(np.uint8) * 255 if mejor else np.zeros_like(oscuro)


def plantilla_letra(letra):
    """Máscara de la letra derecha dibujada con una tipografía sencilla, como la de las fichas."""
    lienzo = np.zeros((120, 120), np.uint8)
    cv2.putText(lienzo, letra, (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 3, 255, 8, cv2.LINE_AA)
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


def iou(a, b):
    """Intersección entre unión de dos máscaras: 1 si son iguales, 0 si no se tocan."""
    return (a & b).sum() / max((a | b).sum(), 1)
