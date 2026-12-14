"""
Dataset del clasificador de letras: clase = letra + giro (A0..W3), O y 'otra' sin giro.

Cada recorte <letra>_g<giro>_<vídeo>_<n>.png se guarda en sus 4 giros ('otra', en uno solo).
Val: último 20 % de cada vídeo. Desde ros_workspace/datasets/fichas:

    python3 ../../../herramientas/fichas/dataset_letras.py letras_1210 letras letras_t2 letras_otras --salida letras_dl
    yolo classify train data=letras_dl model=yolo11n-cls.pt imgsz=64 epochs=30 fliplr=0 project=$PWD/runs name=letras
"""

import argparse
import glob
import os
from collections import defaultdict

import cv2
import numpy as np

VAL = 0.2
LETRAS = 'ABLOVW'


def clase(letra, giro):
    if letra not in LETRAS:
        return 'otra'
    return letra if letra == 'O' else f'{letra}{giro}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('carpetas', nargs='+')
    parser.add_argument('--salida', required=True)
    args = parser.parse_args()

    por_video = defaultdict(list)
    for carpeta in args.carpetas:
        for ruta in glob.glob(os.path.join(carpeta, '*.png')):
            por_video[ruta.rsplit('_', 1)[0]].append(ruta)

    n = defaultdict(int)
    for rutas in por_video.values():
        rutas.sort()
        corte = round(len(rutas) * (1 - VAL))
        for i, ruta in enumerate(rutas):
            split = 'train' if i < corte else 'val'
            nombre = os.path.basename(ruta)
            letra, giro = nombre.split('_')[:2]
            origen = os.path.basename(os.path.dirname(ruta))  # carpetas distintas repiten nombres
            imagen = cv2.imread(ruta)
            # 'otra' tiene muchas más imágenes que el resto: de cada recorte, un solo giro
            for k in ([i % 4] if clase(letra, 0) == 'otra' else range(4)):
                carpeta = os.path.join(args.salida, split, clase(letra, (int(giro[1]) - k) % 4))
                os.makedirs(carpeta, exist_ok=True)
                cv2.imwrite(os.path.join(carpeta, f'r{k}_{origen}_{nombre}'), np.rot90(imagen, k))
                n[split] += 1
    print(f"train: {n['train']} imágenes, val: {n['val']}")


if __name__ == '__main__':
    main()
