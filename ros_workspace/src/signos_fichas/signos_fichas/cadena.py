"""
Cadena completa de visión de fichas: de una foto de la cámara cenital a las fichas con su letra.

Une las etapas de docs/PLAN_FICHAS.md, cada una en su módulo:
    1. bandeja.py    corregir la lente, ArUco, homografía y enderezar (px -> mm)
    2. deteccion.py  dónde hay fichas: centro, ángulo y recorte (clásico o YOLO)
    3. letras.py     qué letra es y cuántos cuartos de vuelta la dejan derecha
    4. aquí          theta = ángulo de la detección + giro de la letra

Cada ficha es un dict con letra, x, y (mm de la bandeja), theta (rad) y confianza, más lo que
viene de la detección (angulo, recorte) y el giro de la letra. Las fichas cuya letra no se
reconoce (C, E...) se quitan. El paso al marco world del robot lo hace el nodo (nodo_fichas.py).

Para probarlo con fotos (dibuja y escribe lo que encuentra):
    ros2 run signos_fichas ver_fichas foto1.png foto2.png --metodo clasico
    python3 -m signos_fichas.cadena fotos/*.png --metodo dl --salida dibujos
"""

import argparse
import math
import os

import cv2
import numpy as np

from signos_fichas import letras
from signos_fichas.bandeja import (calcular_homografia, CALIBRACION, cargar_calibracion,
                                   corregir_lente, detectar_aruco, enderezar)
from signos_fichas.deteccion import (detectar_clasico, detectar_dl, MARGEN_RECORTE_MM,
                                     PX_POR_MM, theta_en_bandeja)

METODOS = ('clasico', 'dl')


def reconocedor(metodo):
    """Devuelve la función de letras del método: letras.reconocer_clasico o reconocer_dl."""
    return getattr(letras, f'reconocer_{metodo}')


def procesar(imagen, metodo='clasico', calibracion=None, px_por_mm=PX_POR_MM, min_aruco=3,
             memoria=None):
    """
    Pasa una foto de la cámara por la cadena completa.

    Devuelve (fichas, enderezada), o (None, None) si no se ven al menos min_aruco ArUco.
    memoria: MemoriaAruco, para una cámara fija; añade los ArUco que se vieron antes.
    """
    if metodo not in METODOS:
        raise ValueError(f'metodo tiene que ser clasico o dl, no {metodo}')
    imagen = corregir_lente(imagen, calibracion)
    matriz = None if calibracion is None else calibracion.matriz_corregida
    esquinas = detectar_aruco(imagen)
    if memoria is not None and len(esquinas) >= min_aruco:
        esquinas = memoria.completar(esquinas)
    homografia = calcular_homografia(esquinas, min_aruco, matriz)
    if homografia is None:
        return None, None
    enderezada = enderezar(imagen, homografia, px_por_mm)
    if metodo == 'dl':
        detectadas = detectar_dl(enderezada, px_por_mm)
    else:
        detectadas = detectar_clasico(enderezada, px_por_mm)
    reconocer = reconocedor(metodo)
    fichas = []
    for ficha in detectadas:
        letra, giro, confianza = reconocer(ficha['recorte'])
        if not letra:
            continue
        fichas.append({**ficha, 'letra': letra, 'giro': giro,
                       'theta': theta_en_bandeja(ficha['angulo'], giro),
                       'confianza': ficha['confianza'] * confianza})
    return fichas, enderezada


def dibujar(enderezada, fichas, px_por_mm=PX_POR_MM):
    """Dibuja cada ficha: su rectángulo, su letra y una flecha hacia la parte de arriba (theta)."""
    imagen = enderezada.copy()
    margen = 2 * MARGEN_RECORTE_MM * px_por_mm
    for f in fichas:
        centro = np.array([f['x'], f['y']]) * px_por_mm
        alto, ancho = f['recorte'].shape[:2]
        rect = (tuple(centro), (ancho + margen, alto + margen), math.degrees(f['angulo']) + 90)
        cv2.polylines(imagen, [np.intp(np.round(cv2.boxPoints(rect)))], True, (0, 255, 0), 2)
        punta = centro + 0.9 * alto * np.array([math.cos(f['theta']), math.sin(f['theta'])])
        cv2.arrowedLine(imagen, tuple(np.intp(centro)), tuple(np.intp(punta)), (0, 0, 255), 2,
                        tipLength=0.3)
        texto = tuple(np.intp(centro + [alto * 0.7, -alto * 0.7]))
        cv2.putText(imagen, f['letra'], texto, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(imagen, f['letra'], texto, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return imagen


def main():
    p = argparse.ArgumentParser(description='Pasa fotos de la bandeja por la cadena completa.')
    p.add_argument('fotos', nargs='+', help='fotos de la cámara cenital, con los ArUco')
    p.add_argument('--metodo', choices=METODOS, default='clasico')
    p.add_argument('--calibracion', default=CALIBRACION,
                   help=f'YAML de la calibración de la cámara ({CALIBRACION})')
    p.add_argument('--salida', help='carpeta donde guardar los dibujos (si no, se muestran)')
    args = p.parse_args()
    calibracion = cargar_calibracion(args.calibracion)
    if calibracion is None:
        print(f'Aviso: no hay calibración en {args.calibracion}; no se corrige la lente')
    for ruta in args.fotos:
        fichas, enderezada = procesar(cv2.imread(ruta), args.metodo, calibracion)
        if fichas is None:
            print(f'{ruta}: no se ven 3 ArUco')
            continue
        print(f'{ruta}: {len(fichas)} fichas ({args.metodo})')
        for f in fichas:
            print(f"  {f['letra']}: x = {f['x']:6.1f} mm, y = {f['y']:6.1f} mm, "
                  f"theta = {math.degrees(f['theta']):6.1f}°, confianza = {f['confianza']:.2f}")
        dibujo = dibujar(enderezada, fichas)
        if args.salida:
            os.makedirs(args.salida, exist_ok=True)
            cv2.imwrite(os.path.join(args.salida, os.path.basename(ruta)), dibujo)
        else:
            cv2.imshow('fichas (cualquier tecla: siguiente)', dibujo)
            cv2.waitKey(0)


if __name__ == '__main__':
    main()
