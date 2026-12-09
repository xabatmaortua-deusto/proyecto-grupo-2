"""
Saca recortes de fichas etiquetados de los vídeos de una sola letra (tipo 1 de la sesión de fotos).

En esos vídeos todas las fichas son de la misma letra y están derechas (±30°), así que la letra
sale del nombre del vídeo (t1_<letra>_...) y el giro es 0. No hace falta enderezar con los ArUco:
la cámara es cenital y se busca la ficha en el fotograma tal cual, con el mismo recorte que
signos_fichas.deteccion. Los recortes se guardan como <letra>_g0_<vídeo>_<n>.png.

    export PYTHONPATH=ros_workspace/src/signos_fichas
    python3 herramientas/fichas/recortes_letras.py ros_workspace/datasets/fichas/crudo/2026-11-26/t1_*.mp4 \
        --salida ros_workspace/datasets/fichas/letras
"""

import argparse
import os

import cv2
import numpy as np

from signos_fichas.deteccion import CONTRASTE_MIN, _ficha, _rectangulo_de_ficha

PX_POR_MM = 3.3  # vídeos del 26-11: una ficha mide unos 62-66 px


def recortes(fotograma, px_por_mm=PX_POR_MM):
    """Recortes de las fichas de un fotograma (como deteccion.detectar_clasico, sin los ArUco)."""
    brillo = cv2.cvtColor(fotograma, cv2.COLOR_BGR2HSV)[:, :, 2]
    otsu, _ = cv2.threshold(brillo, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binaria = (brillo > max(otsu, np.median(brillo) + CONTRASTE_MIN)).astype(np.uint8) * 255
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contornos, _ = cv2.findContours(binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [_rectangulo_de_ficha(c, px_por_mm) for c in contornos]
    return [_ficha(fotograma, r, px_por_mm, 1.0)['recorte'] for r in rects if r is not None]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('videos', nargs='+')
    parser.add_argument('--salida', required=True)
    parser.add_argument('--cada', type=int, default=20, help='un fotograma de cada tantos (20 = ~1 s)')
    parser.add_argument('--px-por-mm', type=float, default=PX_POR_MM)
    args = parser.parse_args()

    os.makedirs(args.salida, exist_ok=True)
    for ruta in args.videos:
        nombre = os.path.splitext(os.path.basename(ruta))[0]  # t1_A_luzlab_1
        letra = nombre.split('_')[1]
        video = cv2.VideoCapture(ruta)
        n_fotograma = n_recortes = 0
        while True:
            ok, fotograma = video.read()
            if not ok:
                break
            if n_fotograma % args.cada == 0:
                for recorte in recortes(fotograma, args.px_por_mm):
                    cv2.imwrite(os.path.join(args.salida, f'{letra}_g0_{nombre}_{n_recortes:03d}.png'), recorte)
                    n_recortes += 1
            n_fotograma += 1
        print(f'{nombre}: {n_recortes} recortes de {n_fotograma // args.cada + 1} fotogramas')


if __name__ == '__main__':
    main()
