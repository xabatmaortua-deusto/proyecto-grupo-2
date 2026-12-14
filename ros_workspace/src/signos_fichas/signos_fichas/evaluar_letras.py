"""
Evaluación del reconocimiento de letras (etapa 3) con recortes etiquetados.

Cada recorte se llama <letra>_g<giro>_<lo que sea>.png: np.rot90(recorte, giro) deja la letra
derecha. Se prueba en sus 4 giros y se cuenta la matriz de confusión (con '-' = rechazado), el
acierto de la letra, el del giro (sin la O, que es simétrica) y el tiempo por recorte.
Las letras fuera del alcance se llaman otra_g0_*.png: lo correcto es rechazarlas.

Uso:
    python3 -m signos_fichas.evaluar_letras carpeta [carpeta ...] [--metodo dl]
"""

import argparse
from collections import Counter
import glob
import os
import time

import cv2
import numpy as np

from signos_fichas import letras
from signos_fichas.letras import reconocer_clasico


def evaluar(recortes, reconocer=reconocer_clasico):
    """recortes: [(imagen, letra, giro)]. Devuelve la matriz {(real, obtenida): n} y totales."""
    matriz, giros_bien, giros_total, tiempo = Counter(), 0, 0, 0.0
    for imagen, letra, giro in recortes:
        for k in range(4):
            inicio = time.perf_counter()
            obtenida, giro_obtenido, _ = reconocer(np.rot90(imagen, k))
            tiempo += time.perf_counter() - inicio
            matriz[(letra, obtenida or '-')] += 1  # 'otra' bien = ('otra', '-')
            if obtenida == letra and letra != 'O':
                giros_total += 1
                giros_bien += giro_obtenido == (giro - k) % 4
    n = 4 * len(recortes)
    return {'matriz': matriz, 'n': n,
            'letra_bien': sum(v for (r, o), v in matriz.items()
                              if r == o or (r == 'otra' and o == '-')),
            'rechazados': sum(v for (r, o), v in matriz.items() if o == '-' and r != 'otra'),
            'giro_bien': giros_bien, 'giro_total': giros_total, 'ms': 1000 * tiempo / max(n, 1)}


def cargar(carpetas):
    """Lee los recortes etiquetados de las carpetas."""
    recortes = []
    for carpeta in carpetas:
        for ruta in sorted(glob.glob(os.path.join(carpeta, '*.png'))):
            letra, giro = os.path.basename(ruta).split('_')[:2]
            recortes.append((cv2.imread(ruta), letra, int(giro[1])))
    return recortes


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('carpetas', nargs='+')
    parser.add_argument('--metodo', choices=['clasico', 'dl'], default='clasico')
    args = parser.parse_args()
    r = evaluar(cargar(args.carpetas), getattr(letras, f'reconocer_{args.metodo}'))
    reales = sorted({real for real, _ in r['matriz']})
    columnas = [c for c in reales if c != 'otra'] + ['-']
    print('real \\ obtenida ' + ''.join(f'{c:>6}' for c in columnas))
    for real in reales:
        print(f'{real:>16}' + ''.join(f"{r['matriz'][(real, c)]:>6}" for c in columnas))
    print(f"\nLetra bien:   {r['letra_bien']}/{r['n']} ({100 * r['letra_bien'] / r['n']:.1f} %)"
          f"   rechazadas siendo nuestras: {r['rechazados']}")
    print(f"Giro bien:    {r['giro_bien']}/{r['giro_total']} "
          f"({100 * r['giro_bien'] / max(r['giro_total'], 1):.1f} %, sin la O)")
    print(f"Tiempo:       {r['ms']:.2f} ms por recorte")


if __name__ == '__main__':
    main()
