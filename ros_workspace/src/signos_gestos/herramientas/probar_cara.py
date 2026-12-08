r"""Probar en directo el control con la cara (vía clásica y DL) y grabar vídeos de gestos de cara.
Qué hace
--------
Abre la cámara de la cara y, si se indica, también la de la mano.
En la imagen de la cara dibuja las detecciones de Haar (clasico/cara.py)
o los puntos faciales de MediaPipe (dl/cara.py), según la vía seleccionada,
y escribe:
    - el estado de la cara en este fotograma (normal, guino, ojos_cerrados, inclinada, sin_cara),
    - el estado del control (esperando, escuchando, terminada) y la palabra (comun/control.py),
    - el último evento (empezar, borrar, terminar).
Con la cámara de la mano, la letra que reconoce clasico/reconocer.py entra en la palabra mientras
el control está escuchando: es el sistema completo sin ROS.

También graba vídeos limpios (sin dibujos) de la cámara de la cara para el dataset de gestos, en
datos/cara/<GESTO>/<persona>_<fecha>.mp4. Las instrucciones están en docs/CONTROL_CARA.md.

Uso
---
    Uso
---
    python herramientas/probar_cara.py --cara 0 --via clasico  # Haar
    python herramientas/probar_cara.py --cara 0 --via dl       # MediaPipe
    python herramientas/probar_cara.py --cara 0 --mano 1       # cara + mano
    python herramientas/probar_cara.py --cara 0 --persona ane  # grabar vídeos

En Windows se puede ejecutar sobre el repo clonado en WSL (WSL no ve las cámaras USB):
    python \\wsl.localhost\Ubuntu-24.04\home\<usuario>\proyecto-grupo-2\...\probar_cara.py --cara 0

Teclas (con la ventana seleccionada)
------------------------------------
    1 ... 4 gesto que se va a grabar: 1 guino, 2 inclinada, 3 ojos_cerrados, 4 nada
    g       empieza / para la grabación del gesto elegido
    r       reinicia el control (vuelve a esperando, palabra vacía)
    q       salir
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

CARPETA_HERRAMIENTAS = os.path.dirname(os.path.abspath(__file__))
CARPETA_PAQUETE = os.path.dirname(CARPETA_HERRAMIENTAS)
sys.path.insert(0, CARPETA_PAQUETE)

from signos_gestos.clasico.cara import clasificar_cara, detectar  # noqa: E402
from signos_gestos.clasico.reconocer import reconocer  # noqa: E402
from signos_gestos.comun.control import Control  # noqa: E402
from signos_gestos.dl import cara as cara_dl  # noqa: E402

ANCHO, ALTO = 1280, 720
GESTOS = ['guino', 'inclinada', 'ojos_cerrados', 'nada']   # la tecla 1 es GESTOS[0]...
CARPETA_DATASET = os.path.join(CARPETA_PAQUETE, 'datos', 'cara')
VERDE, AMARILLO, ROJO, BLANCO = (0, 200, 0), (0, 220, 255), (0, 0, 255), (255, 255, 255)
NOMBRE_VENTANA = 'Control con la cara (q: salir)'


def abrir_camara(numero):
    """Abre la cámara a 1280x720 en MJPG (como ajustar_camara.py)."""
    if os.name == 'nt':
        cap = cv2.VideoCapture(numero, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(numero)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO)
    if not cap.isOpened():
        raise SystemExit(f'No se pudo abrir la cámara {numero}')
    return cap


def escribir(imagen, texto, fila, color=BLANCO):
    """Escribe una línea de texto con borde negro, para que se lea sobre cualquier fondo."""
    y = 40 + 40 * fila
    cv2.putText(imagen, texto, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
    cv2.putText(imagen, texto, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)


def dibujar_cara(imagen, cara, ojos):
    """Dibuja la cara en verde y los ojos en amarillo."""
    if cara is not None:
        x, y, w, h = cara
        cv2.rectangle(imagen, (x, y), (x + w, y + h), VERDE, 3)
    for x, y, w, h in ojos:
        cv2.rectangle(imagen, (x, y), (x + w, y + h), AMARILLO, 2)

def dibujar_cara_dl(imagen, puntos):
    """Dibuja los puntos de los ojos y la línea entre sus centros."""
    if puntos is None:
        return

    for indice in cara_dl.OJO_DERECHO + cara_dl.OJO_IZQUIERDO:
        x, y = puntos[indice]
        cv2.circle(imagen, (int(x), int(y)), 4, AMARILLO, -1)

    a = cara_dl.centro_ojo(puntos, cara_dl.OJO_DERECHO)
    b = cara_dl.centro_ojo(puntos, cara_dl.OJO_IZQUIERDO)

    cv2.line(imagen,
             (int(a[0]), int(a[1])),
             (int(b[0]), int(b[1])),
             VERDE, 2)


def nuevo_grabador(gesto, persona, tam):
    """Abre un vídeo en datos/cara/<gesto>/<persona>_<fecha>.mp4; devuelve (ruta, grabador)."""
    carpeta = os.path.join(CARPETA_DATASET, gesto)
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, f'{persona}_{time.strftime("%Y%m%d-%H%M%S")}.mp4')
    return ruta, cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*'mp4v'), 30, tam)


def main():
    """Bucle principal: lee las cámaras, actualiza el control, dibuja y atiende las teclas."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cara', type=int, default=0, help='número de la cámara de la cara')
    ap.add_argument('--mano', type=int, help='número de la cámara de la mano (opcional)')
    ap.add_argument('--persona', default='prueba',
                    help='nombre para los vídeos grabados (solo letras y números, minúsculas)')
    ap.add_argument('--via', choices=['clasico', 'dl'], default='clasico',
                help='método de reconocimiento facial')
    args = ap.parse_args()

    cam_cara = abrir_camara(args.cara)
    cam_mano = abrir_camara(args.mano) if args.mano is not None else None
    control = Control()
    evento, gesto, grabador, ruta = '-', GESTOS[0], None, None
    cv2.namedWindow(NOMBRE_VENTANA, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    while True:
        ok, frame = cam_cara.read()
        if not ok:
            break
        if grabador is not None:
            grabador.write(frame)                       # el vídeo se guarda sin dibujos        
        if args.via == 'clasico':
            cara, ojos, girada = detectar(frame)
            estado = clasificar_cara(cara, ojos, girada)
        else:
            puntos = cara_dl.detectar(frame)

            if puntos is None:
                estado = 'sin_cara'
            else:
                derecha = cara_dl.apertura_ojo(puntos, cara_dl.OJO_DERECHO)
                izquierda = cara_dl.apertura_ojo(puntos, cara_dl.OJO_IZQUIERDO)
                angulo = cara_dl.angulo_ojos(puntos)

                estado = cara_dl.clasificar_cara(derecha, izquierda, angulo)

        letra = '?'
        mano = None
        if cam_mano is not None:
            ok_mano, mano = cam_mano.read()
            if ok_mano:
                letra = reconocer(mano)
        nuevo = control.actualizar(estado, letra)
        if nuevo:
            evento = nuevo
            print(f'{nuevo:9s} palabra={control.texto!r}', flush=True)

        vista = frame.copy()

        if args.via == 'clasico':
            dibujar_cara(vista, cara, ojos)
        else:
            dibujar_cara_dl(vista, puntos)

        escribir(vista, f'cara ({args.via}): {estado}', 0)

        escribir(vista, f'control: {control.estado}   palabra: {control.texto or "-"}', 1,
                 VERDE if control.estado == 'escuchando' else AMARILLO)
        escribir(vista, f'ultimo evento: {evento}   mano: {letra}', 2)
        escribir(vista, f'grabar (g): {gesto}' + ('   GRABANDO' if grabador else ''), 3,
                 ROJO if grabador else BLANCO)
        if mano is not None:
            alto = vista.shape[0]                       # misma altura para ponerlas juntas
            mano = cv2.resize(mano, (int(mano.shape[1] * alto / mano.shape[0]), alto))
            vista = np.hstack([vista, mano])
        cv2.imshow(NOMBRE_VENTANA, vista)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q'):
            break
        if ord('1') <= tecla < ord('1') + len(GESTOS) and grabador is None:
            gesto = GESTOS[tecla - ord('1')]
        elif tecla == ord('g'):
            if grabador is None:
                ruta, grabador = nuevo_grabador(gesto, args.persona,
                                                (frame.shape[1], frame.shape[0]))
            else:
                grabador.release()
                grabador = None
                print(f'Guardado {ruta}', flush=True)
        elif tecla == ord('r'):
            control, evento = Control(), '-'

    if grabador is not None:
        grabador.release()
        print(f'Guardado {ruta}')
    cam_cara.release()
    if cam_mano is not None:
        cam_mano.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
