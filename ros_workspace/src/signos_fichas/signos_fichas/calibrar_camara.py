"""
Calibra la cámara con las fotos de la hoja de 4 ArUco y guarda el YAML de camera_calibration.

    ros2 run signos_fichas calibrar_camara
    ros2 run signos_fichas calibrar_camara --fotos carpeta --salida camara_bandeja.yaml

Escribe el error de cada foto, las que se descartan y el resultado. Un error total por debajo
de 1,5 px es una buena calibración. El YAML va por defecto a
signos_bringup/config/camara_bandeja.yaml, que es el que carga la cámara de la bandeja (usb_cam lo
publica en camera_info).
"""

import argparse
import glob
import os

FOTOS = '~/ros_workspace/datasets/fichas/calibracion'
SALIDA = '~/ros_workspace/src/signos_bringup/config/camara_bandeja.yaml'
NOMBRE_CAMARA = 'camara_bandeja'  # el camera_name de usb_cam en camara_bandeja.launch.py


def main():
    """Calibra con las fotos de la carpeta y guarda el YAML."""
    import cv2
    import numpy as np
    from signos_fichas.calibracion import a_camera_info, calibrar, puntos_de_imagen
    import yaml

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--fotos', default=FOTOS, help=f'carpeta con las fotos ({FOTOS})')
    p.add_argument('--salida', default=SALIDA, help=f'YAML de la calibración ({SALIDA})')
    args = p.parse_args()

    rutas = sorted(glob.glob(os.path.join(os.path.expanduser(args.fotos), '*.png')))
    vistas, usadas, tamano = [], [], None
    for ruta in rutas:
        imagen = cv2.imread(ruta)
        if tamano is None:
            tamano = (imagen.shape[1], imagen.shape[0])
        elif (imagen.shape[1], imagen.shape[0]) != tamano:
            raise SystemExit(f'{ruta} tiene otra resolución: todas tienen que ser de '
                             f'{tamano[0]}x{tamano[1]}')
        puntos = puntos_de_imagen(imagen)
        if puntos is None:
            print(f'{os.path.basename(ruta)}: no vale (menos de 3 ArUco o un número repetido)')
            continue
        vistas.append(puntos)
        usadas.append(os.path.basename(ruta))
    print(f'{len(vistas)} fotos válidas de {len(rutas)}')
    try:
        resultado = calibrar(vistas, tamano)
    except ValueError as error:
        raise SystemExit(str(error))

    validas = [n for i, n in enumerate(usadas) if i not in resultado['descartadas']]
    for nombre, error in zip(validas, resultado['errores_px']):
        print(f'  {nombre}: {error:.2f} px')
    for i in resultado['descartadas']:
        print(f'  {usadas[i]}: descartada, su error es muy alto (¿movida?)')
    np.set_printoptions(precision=3, suppress=True)
    print(f'Error de reproyección: {resultado["error_px"]:.3f} px')
    print(f'Matriz de la cámara (K):\n{resultado["matriz"]}')
    print(f'Distorsión (k1, k2, p1, p2, k3): {resultado["distorsion"]}')

    salida = os.path.expanduser(args.salida)
    os.makedirs(os.path.dirname(salida) or '.', exist_ok=True)
    with open(salida, 'w', encoding='utf-8') as f:
        yaml.safe_dump(a_camera_info(resultado['matriz'], resultado['distorsion'], tamano,
                                     NOMBRE_CAMARA), f, sort_keys=False, default_flow_style=None)
    print(f'Guardado {salida} ({tamano[0]}x{tamano[1]})')


if __name__ == '__main__':
    main()
