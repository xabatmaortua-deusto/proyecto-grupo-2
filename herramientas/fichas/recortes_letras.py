"""
Recortes etiquetados de vídeos de una sola letra, todas derechas: t1_<letra>_<luz>.mp4 -> <letra>_g0_*.png.

Recorta como en ejecución (enderezada a 2 px/mm). --sin-aruco: vídeos del 26-11.

    export PYTHONPATH=ros_workspace/src/signos_fichas
    python3 herramientas/fichas/recortes_letras.py crudo/2026-12-10/t1_*.mp4 \
        --calibracion ros_workspace/src/signos_bringup/config/camara_bandeja.yaml --salida letras_1210
    python3 herramientas/fichas/recortes_letras.py crudo/2026-11-26/t1_*.mp4 --sin-aruco --cada 20 --salida letras
"""

import argparse
import os

import cv2
import numpy as np

from signos_fichas.calibracion import CalibracionCamara
from signos_fichas.compuestas import enderezar_foto
from signos_fichas.deteccion import (CONTRASTE_MIN, PX_POR_MM, _ficha, _rectangulo_de_ficha,
                                     detectar_clasico)

PX_POR_MM_SIN_ARUCO = 3.3  # vídeos del 26-11


def recortes(fotograma, min_aruco=3):
    """Recortes de las fichas como en ejecución: enderezada + detectar_clasico."""
    enderezada = enderezar_foto(fotograma, min_aruco)
    if enderezada is None:
        return []
    return [f['recorte'] for f in detectar_clasico(enderezada)]


def recortes_sin_aruco(fotograma, px_por_mm=PX_POR_MM_SIN_ARUCO):
    """Recortes buscando las fichas en el fotograma tal cual, escalados a PX_POR_MM."""
    brillo = cv2.cvtColor(fotograma, cv2.COLOR_BGR2HSV)[:, :, 2]
    otsu, _ = cv2.threshold(brillo, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binaria = (brillo > max(otsu, np.median(brillo) + CONTRASTE_MIN)).astype(np.uint8) * 255
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contornos, _ = cv2.findContours(binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [_rectangulo_de_ficha(c, px_por_mm) for c in contornos]
    escala = PX_POR_MM / px_por_mm
    return [cv2.resize(_ficha(fotograma, r, px_por_mm, 1.0)['recorte'], None, fx=escala, fy=escala,
                       interpolation=cv2.INTER_AREA) for r in rects if r is not None]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('videos', nargs='+')
    parser.add_argument('--salida', required=True)
    parser.add_argument('--cada', type=int, default=10, help='un fotograma de cada tantos (10 = 1 s a 10 FPS)')
    parser.add_argument('--calibracion', help='YAML de la cámara para quitar la distorsión')
    parser.add_argument('--min-aruco', type=int, default=3)
    parser.add_argument('--sin-aruco', action='store_true')
    args = parser.parse_args()

    calibracion = CalibracionCamara.desde_yaml(args.calibracion) if args.calibracion else None
    os.makedirs(args.salida, exist_ok=True)
    for ruta in args.videos:
        nombre = os.path.splitext(os.path.basename(ruta))[0]  # t1_A_luzlab
        letra = nombre.split('_')[1]
        video = cv2.VideoCapture(ruta)
        n_fotograma = n_recortes = 0
        while True:
            ok, fotograma = video.read()
            if not ok:
                break
            if n_fotograma % args.cada == 0:
                if calibracion:
                    fotograma = calibracion.corregir(fotograma)
                encontrados = recortes_sin_aruco(fotograma) if args.sin_aruco else recortes(fotograma, args.min_aruco)
                for recorte in encontrados:
                    cv2.imwrite(os.path.join(args.salida, f'{letra}_g0_{nombre}_{n_recortes:03d}.png'), recorte)
                    n_recortes += 1
            n_fotograma += 1
        print(f'{nombre}: {n_recortes} recortes de {n_fotograma // args.cada + 1} fotogramas')


if __name__ == '__main__':
    main()
