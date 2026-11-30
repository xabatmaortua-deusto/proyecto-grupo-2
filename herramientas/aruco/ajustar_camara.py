"""
Vista previa de la ELP con el panel de ajustes de Windows abierto a la vez.

Es el paso 4 de docs/GUIA_CALIBRACION.md: fijar enfoque, exposición y balance de blancos.

Uso:  python ajustar_camara.py 1        (1 = número de la ELP que dio capturar.py --list-cams)
Teclas: p = volver a abrir el panel de ajustes · q = salir
"""
import sys

import cv2

cam = int(sys.argv[1]) if len(sys.argv) > 1 else 1
cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
ok, frame = cap.read()
if not ok:
    sys.exit(f'No se pudo abrir la cámara {cam}')
print(f'Resolución: {frame.shape[1]}x{frame.shape[0]}  (apúntala)')
cap.set(cv2.CAP_PROP_SETTINGS, 1)  # abre el panel de ajustes de la cámara

while True:
    ok, frame = cap.read()
    if not ok:
        continue
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gris.shape
    centro = frame[h // 2 - 300:h // 2 + 300, w // 2 - 400:w // 2 + 400]  # trozo a tamaño real
    nitidez = cv2.Laplacian(cv2.cvtColor(centro, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    quemado = 100 * (gris >= 250).mean()
    vista = cv2.resize(frame, (1280, round(1280 * h / w)))
    for i, (texto, color) in enumerate([
            (f'nitidez (centro): {nitidez:.0f}  -> lo mas alto posible', (0, 255, 0)),
            (f'quemado: {quemado:.1f} %  -> por debajo de 0.5 %',
             (0, 255, 0) if quemado < 0.5 else (0, 0, 255))]):
        cv2.putText(vista, texto, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(vista, texto, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.imshow('Vista (p = panel, q = salir)', vista)
    cv2.imshow('Centro a tamano real (para enfocar)', centro)
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord('p'):
        cap.set(cv2.CAP_PROP_SETTINGS, 1)
    if tecla in (ord('q'), 27):
        break
cap.release()
cv2.destroyAllWindows()
