"""Saca los puntos de MediaPipe de los vídeos de letras, con el MISMO nombre que el vídeo.

herramientas/sesion_dataset.py graba solo el vídeo (en Windows no hace falta MediaPipe). Este
script crea, para cada datos/videos/<LETRA>/<id>.mp4 que todavía no tenga sus puntos:

    dataset_letras/<LETRA>/<id>.npz     igual que los de grabar_letras.py (mismos campos)

No se usa grabar_letras.py --video porque ese hace otra copia del vídeo con otro nombre. Aquí
el vídeo no se toca: el fotograma n es puntos[n], así que extraer_recortes.py sigue valiendo.
Los vídeos en los que casi no se ve la mano NO se borran: se avisa y se revisan a mano.

Uso, desde la carpeta signos_gestos/ (la del package.xml), donde esté MediaPipe
(pip install -r requirements.txt):
    python herramientas/puntos_videos.py                  # todos los vídeos sin .npz
    python herramientas/puntos_videos.py --letras A nada  # solo esas clases
    python herramientas/puntos_videos.py --rehacer        # también los que ya tienen .npz
"""
import argparse
import glob
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)     # letras_comun.py está en la raíz del paquete

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from letras_comun import CARPETA_DATOS, CARPETA_VIDEOS, VENTANA  # noqa: E402
from letras_comun import crear_detector, detectar  # noqa: E402


def ruta_npz(video):
    """datos/videos/<LETRA>/<id>.mp4 -> dataset_letras/<LETRA>/<id>.npz."""
    letra = os.path.basename(os.path.dirname(video))
    ident = os.path.splitext(os.path.basename(video))[0]
    return os.path.join(CARPETA_DATOS, letra, ident + '.npz')


def puntos_de_video(video):
    """Pasa MediaPipe por todo el vídeo. Devuelve (puntos, lados, fps).

    Los puntos van en píxeles del vídeo tal cual (sin reducir), para que coincidan con lo que
    lee extraer_recortes.py. Fotograma sin mano: None.
    """
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    puntos, lados, n = [], [], 0
    with crear_detector() as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            p, lado, _ = detectar(detector, frame, n * 1000 / fps)
            puntos.append(p)
            if lado:
                lados.append(lado)
            n += 1
    cap.release()
    return puntos, lados, fps


def guardar_npz(ruta, video, puntos, lados, fps):
    """Guarda los puntos con los campos de grabar_letras.guardar(). False si hay poca mano."""
    con_mano = sum(p is not None for p in puntos)
    if con_mano < VENTANA:
        return False
    nombre = os.path.splitext(os.path.basename(video))[0]
    arr = np.stack([p if p is not None else np.full((21, 3), np.nan, np.float32) for p in puntos])
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    np.savez_compressed(ruta, puntos=arr, lado=max(set(lados), key=lados.count), fps=float(fps),
                        letra=os.path.basename(os.path.dirname(video)),
                        persona=nombre.split('_')[0],
                        video=os.path.relpath(video, RAIZ).replace(os.sep, '/'), origen='')
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--letras', nargs='+', help='solo estas clases (por defecto todas)')
    ap.add_argument('--rehacer', action='store_true', help='también los que ya tienen .npz')
    args = ap.parse_args()

    videos = sorted(glob.glob(os.path.join(CARPETA_VIDEOS, '*', '*.mp4')))
    if args.letras:
        videos = [v for v in videos if os.path.basename(os.path.dirname(v)) in args.letras]
    hechos, revisar = 0, []
    for video in videos:
        ruta = ruta_npz(video)
        if os.path.exists(ruta) and not args.rehacer:
            continue
        puntos, lados, fps = puntos_de_video(video)
        nombre = os.path.relpath(video, RAIZ)
        if guardar_npz(ruta, video, puntos, lados, fps):
            hechos += 1
            print(f'{nombre}: {sum(p is not None for p in puntos)}/{len(puntos)} con mano')
        else:
            revisar.append(nombre)
            print(f'{nombre}: casi no se ve la mano, no se guarda (revisar o repetir)')
    print(f'\n{hechos} .npz nuevos en {os.path.relpath(CARPETA_DATOS, RAIZ)}/')
    if revisar:
        print('Para revisar:\n  ' + '\n  '.join(revisar))


if __name__ == '__main__':
    main()
