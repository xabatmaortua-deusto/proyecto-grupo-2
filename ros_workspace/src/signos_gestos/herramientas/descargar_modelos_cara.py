"""Descargar los modelos de la cámara de la cara en modelos/ (fuera de git).

- Vía clásica: los clasificadores Haar de caras y ojos. OpenCV 5 ya no los trae dentro del
  paquete, así que se descargan del repositorio de OpenCV (los mismos de la sesión 5).
- Vía DL: el FaceLandmarker de MediaPipe (sesión 5), en una ruta con versión fija.

Uso (desde cualquier carpeta):
    python herramientas/descargar_modelos_cara.py
"""
import os
import urllib.request

CARPETA_MODELOS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'modelos')
HAAR = 'https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/'
MODELOS = {
    'haarcascade_frontalface_default.xml': HAAR + 'haarcascade_frontalface_default.xml',
    'haarcascade_eye_tree_eyeglasses.xml': HAAR + 'haarcascade_eye_tree_eyeglasses.xml',
    'haarcascade_eye.xml': HAAR + 'haarcascade_eye.xml',
    'face_landmarker.task': ('https://storage.googleapis.com/mediapipe-models/face_landmarker/'
                             'face_landmarker/float16/1/face_landmarker.task'),
}


def main():
    """Descarga los modelos que faltan en modelos/."""
    os.makedirs(CARPETA_MODELOS, exist_ok=True)
    for nombre, url in MODELOS.items():
        ruta = os.path.join(CARPETA_MODELOS, nombre)
        if os.path.exists(ruta):
            print(f'Ya está: {ruta}')
            continue
        print(f'Descargando {nombre}...')
        urllib.request.urlretrieve(url, ruta)
    print(f'Modelos en {CARPETA_MODELOS}')


if __name__ == '__main__':
    main()
