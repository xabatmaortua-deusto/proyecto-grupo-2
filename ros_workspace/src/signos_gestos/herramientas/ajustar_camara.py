r"""Ajustar la cámara ELP viendo en directo la máscara de piel y la letra reconocida (vía clásica).

Qué hace
--------
Abre la cámara y muestra, en una sola ventana, la imagen (con los píxeles quemados en rojo) y la
máscara de clasico/segmentar.py. Arriba a la izquierda escribe los valores de la cámara, la letra
que reconoce clasico/reconocer.py y las medidas de la mano. Permite cambiar la exposición, la
ganancia y el balance de blancos con el teclado y ver el efecto al momento.

También sirve para hacer fotos etiquetadas para el dataset: se elige la letra real con los números
(la tabla de abajo a la derecha de la ventana dice qué número es cada letra) y cada foto se guarda
en datos/fotos/<LETRA>/<persona>_<fecha>.jpg, el mismo formato que las fotos del 26/11. La persona
se pide al arrancar y se cambia con la n: así se puede separar por persona al entrenar y evaluar.
Las instrucciones completas están en docs/CAMARA.md.

Uso
---
    python herramientas/ajustar_camara.py [numero_camara] [--persona NOMBRE]   (cámara 1 por defecto)

En Windows se puede ejecutar sobre el repo clonado en WSL:
    python \\wsl.localhost\Ubuntu-24.04\home\<usuario>\proyecto-grupo-2\...\ajustar_camara.py 1

Teclas (con la ventana seleccionada)
------------------------------------
    1 ... 6 letra real de las fotos: 1 A, 2 B, 3 L, 4 O, 5 V, 6 W
    0       sin letra: las fotos son de prueba y van a herramientas/fotos_camara/
    f       guarda una foto, sin anotaciones
    n       cambia de persona (se escribe el nombre en la terminal)
    e / E   exposición - / +   (escala de Windows: -6 = 1/64 s, -5 = 1/32 s, -4 = 1/16 s)
    g / G   ganancia - / +
    b / B   balance de blancos - / + (100 K)
    a       vuelve a poner todo en automático
    p       abre la ventana de propiedades del driver (solo en Windows)
    q       salir (escribe los valores finales, para apuntarlos)

Técnicas vistas en clase (tema 4):
    cv2.VideoCapture, cv2.imshow, cv2.putText y la segmentación por color de la Práctica 4.
"""
import argparse
import os
import sys
import time
import unicodedata

import cv2
import numpy as np

# Carpeta del paquete (la del package.xml), para poder importar signos_gestos se ejecute desde
# donde se ejecute (también desde Windows con una ruta \\wsl.localhost\...).
CARPETA_HERRAMIENTAS = os.path.dirname(os.path.abspath(__file__))
CARPETA_PAQUETE = os.path.dirname(CARPETA_HERRAMIENTAS)
sys.path.insert(0, CARPETA_PAQUETE)

from signos_gestos.clasico.medidas import medidas  # noqa: E402
from signos_gestos.clasico.reconocer import clasificar_medidas  # noqa: E402
from signos_gestos.clasico.segmentar import mascara_mano  # noqa: E402

ANCHO, ALTO = 1280, 720              # la misma resolución al grabar y en la demo (docs/CAMARA.md)
UMBRAL_QUEMADO = 250                 # un píxel está quemado si su canal más alto llega a esto
LETRAS = ['A', 'B', 'L', 'O', 'V', 'W']   # la tecla 1 es LETRAS[0], la 2 es LETRAS[1]...
CARPETA_DATASET = os.path.join(CARPETA_PAQUETE, 'datos', 'fotos')
CARPETA_PRUEBAS = os.path.join(CARPETA_HERRAMIENTAS, 'fotos_camara')
# Lo que va antes del primer «_» del nombre de la foto es la persona para evaluar.py, el cuaderno
# de análisis y entrenar.ipynb: con ella se separan entrenamiento, validación y test.
EN_WINDOWS = sys.platform.startswith('win')
NOMBRE_VENTANA = 'ELP (q para salir)'

VERDE = (0, 255, 0)                  # colores en BGR
AMARILLO = (0, 255, 255)
BLANCO = (255, 255, 255)
NEGRO = (0, 0, 0)
GRIS = (90, 90, 90)


def abrir_camara(numero):
    """Abre la cámara en MJPG a ANCHO x ALTO. En Windows usa DirectShow (permite los ajustes)."""
    if EN_WINDOWS:
        cap = cv2.VideoCapture(numero, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(numero)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO)
    return cap


def valores(cap):
    """Texto con los ajustes actuales de la cámara."""
    return (f'exposicion={cap.get(cv2.CAP_PROP_EXPOSURE):g}  '
            f'ganancia={cap.get(cv2.CAP_PROP_GAIN):g}  '
            f'blancos={cap.get(cv2.CAP_PROP_WB_TEMPERATURE):g} K  '
            f'resolucion={int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x'
            f'{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}')


def escribir(imagen, texto, posicion, color=BLANCO, escala=0.7):
    """Escribe texto con borde negro, para que se lea sobre cualquier fondo."""
    grosor = max(2, int(escala * 2))
    cv2.putText(imagen, texto, posicion, cv2.FONT_HERSHEY_SIMPLEX, escala, NEGRO, grosor + 2)
    cv2.putText(imagen, texto, posicion, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor)


def dibujar_tabla_letras(imagen, etiqueta):
    """Dibuja abajo a la derecha la tabla «tecla → letra», con la letra elegida en verde."""
    lado, margen = 60, 10
    alto, ancho = imagen.shape[:2]
    x0 = ancho - len(LETRAS) * lado - margen
    y0 = alto - 2 * lado - margen
    escribir(imagen, 'Letra real (pulsa el numero)  ·  0 = prueba', (x0, y0 - 10), BLANCO, 0.55)
    for i, letra in enumerate(LETRAS):
        x = x0 + i * lado
        elegida = letra == etiqueta
        cv2.rectangle(imagen, (x, y0), (x + lado, y0 + 2 * lado), VERDE if elegida else GRIS, -1)
        cv2.rectangle(imagen, (x, y0), (x + lado, y0 + 2 * lado), BLANCO, 1)
        escribir(imagen, str(i + 1), (x + 20, y0 + 40), BLANCO, 0.9)
        escribir(imagen, letra, (x + 17, y0 + 100), BLANCO, 1.2)


def componer_vista(frame, cap, etiqueta, persona):
    """Imagen con quemados en rojo y anotaciones, al lado de la máscara con la tabla de letras."""
    mascara = mascara_mano(frame)
    resultado = medidas(mascara)
    letra = clasificar_medidas(resultado) if resultado['valida'] else '-'

    vista = frame.copy()
    quemados = frame.max(axis=2) >= UMBRAL_QUEMADO
    vista[quemados] = (0, 0, 255)
    escribir(vista, valores(cap), (10, 30))
    escribir(vista, f'reconoce: {letra}   quemado: {100 * quemados.mean():.1f} % imagen',
             (10, 60), AMARILLO)
    if resultado['valida']:
        escribir(vista, f"dedos={resultado['n_dedos']} agujero={resultado['tiene_agujero']} "
                        f"solidez={resultado['solidez']:.2f} "
                        f"alarg={resultado['alargamiento']:.2f}", (10, 90))
    destino = f'guarda en datos/fotos/{etiqueta}/' if etiqueta else 'guarda en fotos_camara/'
    escribir(vista, f"letra real: {etiqueta or '- (prueba)'}   f: {destino}", (10, 120),
             VERDE if etiqueta else BLANCO)
    escribir(vista, f'persona: {persona}   (n: cambiar)', (10, 150), VERDE)

    alto, ancho = frame.shape[:2]
    tamano = (ancho * 2 // 3, alto * 2 // 3)
    mascara_bgr = cv2.cvtColor(mascara, cv2.COLOR_GRAY2BGR)
    lado_derecho = cv2.resize(mascara_bgr, tamano)
    dibujar_tabla_letras(lado_derecho, etiqueta)
    return np.hstack([cv2.resize(vista, tamano), lado_derecho])


def limpiar_persona(texto):
    """Nombre de persona apto para el fichero: minúsculas, sin tildes, solo letras y números.

    Sin «_» a propósito: lo que va antes del primer «_» es la persona. 'Ane Aizpuru' → 'aneaizpuru'.
    """
    sin_tildes = unicodedata.normalize('NFKD', texto).encode('ascii', 'ignore').decode()
    return ''.join(c for c in sin_tildes.lower() if c.isalnum())


def pedir_persona():
    """Pregunta en la terminal quién sale en las fotos, hasta que haya un nombre válido."""
    while True:
        persona = limpiar_persona(input('¿Quién sale en las fotos? (nombre): '))
        if persona:
            print(f'Persona: {persona}')
            return persona


def guardar_foto(frame, etiqueta, persona):
    """Guarda la foto sin anotaciones y devuelve su ruta.

    Con letra: datos/fotos/<LETRA>/<persona>_<fecha>.jpg. Sin letra: herramientas/fotos_camara/.
    """
    carpeta = os.path.join(CARPETA_DATASET, etiqueta) if etiqueta else CARPETA_PRUEBAS
    os.makedirs(carpeta, exist_ok=True)
    base = os.path.join(carpeta, f"{persona}_{time.strftime('%Y%m%d-%H%M%S')}")
    ruta, n = base + '.jpg', 2
    while os.path.exists(ruta):          # dos fotos en el mismo segundo
        ruta, n = f'{base}-{n}.jpg', n + 1
    cv2.imwrite(ruta, frame)
    return ruta


def ajustar(tecla, cap):
    """Cambia los ajustes de la cámara según la tecla (exposición, ganancia, blancos...)."""
    if tecla in (ord('e'), ord('E')):
        paso = -1 if tecla == ord('e') else 1
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)              # 0.25 = manual
        cap.set(cv2.CAP_PROP_EXPOSURE, cap.get(cv2.CAP_PROP_EXPOSURE) + paso)
    elif tecla in (ord('g'), ord('G')):
        paso = -5 if tecla == ord('g') else 5
        cap.set(cv2.CAP_PROP_GAIN, max(0, cap.get(cv2.CAP_PROP_GAIN) + paso))
    elif tecla in (ord('b'), ord('B')):
        paso = -100 if tecla == ord('b') else 100
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        cap.set(cv2.CAP_PROP_WB_TEMPERATURE, cap.get(cv2.CAP_PROP_WB_TEMPERATURE) + paso)
    elif tecla == ord('a'):
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)              # 0.75 = automática
        cap.set(cv2.CAP_PROP_AUTO_WB, 1)
    elif tecla == ord('p'):
        cap.set(cv2.CAP_PROP_SETTINGS, 1)


def main():
    """Bucle principal: leer imagen, mostrar vista y atender el teclado."""
    parser = argparse.ArgumentParser(description='Ajustar la cámara viendo la máscara de piel.')
    parser.add_argument('camara', nargs='?', type=int, default=1,
                        help='número de la cámara (por defecto 1; la 0 suele ser la del portátil)')
    parser.add_argument('--persona', help='quién sale en las fotos (si no se da, se pregunta)')
    args = parser.parse_args()
    persona = limpiar_persona(args.persona or '') or pedir_persona()

    cap = abrir_camara(args.camara)
    if not cap.isOpened():
        sys.exit(f'No se puede abrir la cámara {args.camara}')

    print(__doc__)
    print('Valores iniciales:', valores(cap))
    # Ventana redimensionable (sin deformar la imagen): con la escala de pantalla de Windows
    # (125 %, 150 %...) la ventana a tamaño fijo no cabía. Empieza a 1280 de ancho.
    cv2.namedWindow(NOMBRE_VENTANA, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(NOMBRE_VENTANA, 1280, 360)
    etiqueta = None
    while True:
        ok, frame = cap.read()
        if not ok:
            print('No llega imagen de la cámara (¿la está usando otro programa?)')
            break
        cv2.imshow(NOMBRE_VENTANA, componer_vista(frame, cap, etiqueta, persona))

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q'):
            break
        elif ord('1') <= tecla < ord('1') + len(LETRAS):
            etiqueta = LETRAS[tecla - ord('1')]
        elif tecla == ord('0'):
            etiqueta = None
        elif tecla == ord('f'):
            print('Guardada', guardar_foto(frame, etiqueta, persona), '·', valores(cap))
        elif tecla == ord('n'):
            persona = pedir_persona()        # la ventana se para mientras se escribe
        else:
            ajustar(tecla, cap)

    print('Valores finales (apúntalos en docs/CAMARA.md):', valores(cap))
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
