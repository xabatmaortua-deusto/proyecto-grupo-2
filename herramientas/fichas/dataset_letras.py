"""
Crea el dataset del clasificador de letras (reconocer_dl) a partir de recortes etiquetados.

Los recortes se llaman <letra>_g<giro>_<vídeo>_<n>.png, como los de recortes_letras.py
(np.rot90(recorte, giro) deja la letra derecha; letra = 'otra' para las que no son de las 6).
Cada recorte se guarda en sus 4 giros y la clase es la letra con su giro (A0..A3, B0..B3...),
salvo la O y 'otra', que no tienen giro. Así la red da la letra y el giro de una vez.

La validación es el último 20 % de los recortes de cada vídeo (no hay un vídeo por letra para
separar por vídeo, y así los fotogramas casi iguales no caen en train y val a la vez).

    python3 herramientas/fichas/dataset_letras.py ros_workspace/datasets/fichas/letras \
        ros_workspace/datasets/fichas/letras_otras --salida ros_workspace/datasets/fichas/letras_dl

Entrenar (fliplr=0: una letra en espejo no es la misma letra):
    yolo classify train data=ros_workspace/datasets/fichas/letras_dl model=yolo11n-cls.pt \
        imgsz=64 epochs=30 fliplr=0 project=runs
"""

import argparse
import glob
import os
from collections import defaultdict

import cv2
import numpy as np

VAL = 0.2


def clase(letra, giro):
    return letra if letra in ('O', 'otra') else f'{letra}{giro}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('carpetas', nargs='+')
    parser.add_argument('--salida', required=True)
    args = parser.parse_args()

    por_video = defaultdict(list)
    for carpeta in args.carpetas:
        for ruta in glob.glob(os.path.join(carpeta, '*.png')):
            por_video[os.path.basename(ruta).rsplit('_', 1)[0]].append(ruta)

    n = defaultdict(int)
    for rutas in por_video.values():
        rutas.sort()
        corte = round(len(rutas) * (1 - VAL))
        for i, ruta in enumerate(rutas):
            split = 'train' if i < corte else 'val'
            nombre = os.path.basename(ruta)
            letra, giro = nombre.split('_')[:2]
            imagen = cv2.imread(ruta)
            for k in range(4):
                carpeta = os.path.join(args.salida, split, clase(letra, (int(giro[1]) - k) % 4))
                os.makedirs(carpeta, exist_ok=True)
                cv2.imwrite(os.path.join(carpeta, f'r{k}_{nombre}'), np.rot90(imagen, k))
                n[split] += 1
    print(f"train: {n['train']} imágenes, val: {n['val']}")


if __name__ == '__main__':
    main()
