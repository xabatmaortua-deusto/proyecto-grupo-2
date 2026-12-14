"""
Calibrador de la cámara con la hoja de 4 ArUco, con una ventana como la de cameracalibrator.

    ros2 run signos_fichas calibrador

Como en la práctica 2: a la derecha, las barras X, Y, Size y Skew se llenan a medida que la hoja
se ve en sitios, distancias e inclinaciones distintas (solo cuentan las fotos con al menos 3 ArUco
de la hoja y distintas de las ya guardadas). CALIBRATE solo se activa con las 4 barras llenas, y
SAVE solo si la calibración sale con menos de 1,5 px de error; si no, hay que seguir moviendo la
hoja y volver a calibrar. SAVE escribe signos_bringup/config/camara_bandeja.yaml (formato de
camera_calibration) y guarda las fotos usadas. q o Esc para salir.
"""

import glob
import os
import unicodedata

import cv2
import numpy as np

TOPIC_IMAGEN = '/camara_bandeja/image_raw'
SALIDA = '~/ros_workspace/src/signos_bringup/config/camara_bandeja.yaml'
DIRECTORIO_FOTOS = '~/ros_workspace/datasets/fichas/calibracion'  # fuera de git
NOMBRE_CAMARA = 'camara_bandeja'
VENTANA = 'Calibrador (hoja de 4 ArUco)'
ANCHO_VISTA = 1100  # la imagen se ve reducida para que la ventana quepa en la pantalla
ANCHO_PANEL = 300
BARRAS = ('X', 'Y', 'Size', 'Skew')
BOTONES = {'calibrar': ('CALIBRATE', 380), 'guardar': ('SAVE', 450)}  # texto y altura en el panel
ESCALA_TEXTO = 0.42  # tamaño de la letra de los mensajes
GRIS, VERDE, ROJO, AMARILLO = (90, 90, 90), (60, 180, 60), (50, 50, 200), (0, 200, 230)


def dibujar(imagen, contorno, quieta, progreso_barras, n_fotos, activos, mensaje):
    """
    Devuelve la ventana: la imagen reducida con el contorno de la hoja y el panel de la derecha.

    El contorno sale verde si la hoja está quieta (la foto puede contar) y amarillo si se mueve.

    activos dice qué botones se pueden pulsar ({'calibrar': bool, 'guardar': bool}).
    """
    escala = ANCHO_VISTA / imagen.shape[1]
    vista = cv2.resize(imagen, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    if contorno is not None:
        cv2.polylines(vista, [np.int32(contorno * escala)], True, VERDE if quieta else AMARILLO,
                      2)
    panel = np.full((vista.shape[0], ANCHO_PANEL, 3), 30, np.uint8)
    for i, (nombre, valor) in enumerate(zip(BARRAS, progreso_barras)):
        y = 40 + i * 60
        cv2.putText(panel, nombre, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
        cv2.rectangle(panel, (15, y + 10), (ANCHO_PANEL - 15, y + 30), GRIS, 1)
        lleno = 15 + round(valor * (ANCHO_PANEL - 30))
        cv2.rectangle(panel, (15, y + 10), (lleno, y + 30), VERDE if valor >= 1 else ROJO, -1)
    cv2.putText(panel, f'fotos: {n_fotos}', (15, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (230, 230, 230), 1)
    for clave, (texto, y) in BOTONES.items():
        color = VERDE if activos.get(clave) else GRIS
        cv2.rectangle(panel, (15, y), (ANCHO_PANEL - 15, y + 50), color, -1)
        cv2.putText(panel, texto, (30, y + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    for i, linea in enumerate(lineas_panel(mensaje)):
        cv2.putText(panel, linea, (15, 525 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, ESCALA_TEXTO,
                    AMARILLO, 1)
    return np.hstack([vista, panel])


def lineas_panel(mensaje, ancho=ANCHO_PANEL - 30):
    """
    Parte el mensaje en líneas que caben en el panel, sin tildes ni eñes.

    cv2.putText solo pinta ASCII: 'más' saldría como 'm??s'. Cada salto de línea empieza otra.
    """
    ascii_ = unicodedata.normalize('NFKD', mensaje).encode('ascii', 'ignore').decode()
    lineas = []
    for parrafo in ascii_.split('\n'):
        linea = ''
        for palabra in parrafo.split():
            prueba = f'{linea} {palabra}'.strip()
            if linea and cv2.getTextSize(prueba, cv2.FONT_HERSHEY_SIMPLEX, ESCALA_TEXTO,
                                         1)[0][0] > ancho:
                lineas.append(linea)
                linea = palabra
            else:
                linea = prueba
        lineas.append(linea)
    return lineas


def guardar_fotos(directorio, fotos):
    """Guarda las fotos usadas como calibracion_XX.png, borrando las de la vez anterior."""
    os.makedirs(directorio, exist_ok=True)
    for vieja in glob.glob(os.path.join(directorio, 'calibracion_*.png')):
        os.remove(vieja)
    for i, foto in enumerate(fotos):
        cv2.imwrite(os.path.join(directorio, f'calibracion_{i:02d}.png'), foto)


def boton_pulsado(x, y):
    """Devuelve el botón ('calibrar' o 'guardar') en el punto (x, y) de la ventana, o None."""
    for clave, (_, alto) in BOTONES.items():
        if ANCHO_VISTA + 15 <= x <= ANCHO_VISTA + ANCHO_PANEL - 15 and alto <= y <= alto + 50:
            return clave
    return None


def main():
    """Muestra la ventana y atiende la cámara hasta q o Esc."""
    from cv_bridge import CvBridge
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image
    from signos_fichas.calibracion import (a_camera_info, calibrar, contorno_en_imagen,
                                           ERROR_MAX_PX, es_nueva, esta_quieta,
                                           listo_para_calibrar, parametros_vista, progreso,
                                           puntos_de_imagen)
    import yaml

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    nodo = rclpy.create_node('calibrador')
    topic = nodo.declare_parameter('topic_imagen', TOPIC_IMAGEN).value
    salida = os.path.expanduser(nodo.declare_parameter('salida', SALIDA).value)
    directorio = os.path.expanduser(nodo.declare_parameter('directorio', DIRECTORIO_FOTOS).value)
    puente = CvBridge()
    ultima = {'imagen': None}
    nodo.create_subscription(
        Image, topic, lambda m: ultima.update(imagen=puente.imgmsg_to_cv2(m, 'bgr8')), 1)

    vistas, parametros, fotos = [], [], []
    estado = {'resultado': None, 'pulsado': None, 'anterior': None,
              'mensaje': 'Mueve la hoja por toda la imagen:\nesquinas, cerca, lejos e inclinada.'}
    cv2.namedWindow(VENTANA)
    cv2.setMouseCallback(VENTANA, lambda evento, x, y, *_: estado.update(pulsado=boton_pulsado(
        x, y)) if evento == cv2.EVENT_LBUTTONDOWN else None)
    nodo.get_logger().info(f'Esperando imágenes en {topic}')
    try:
        while rclpy.ok():
            rclpy.spin_once(nodo, timeout_sec=0.01)
            imagen = ultima['imagen']
            if imagen is None:
                if cv2.waitKey(30) & 0xFF in (ord('q'), 27):
                    break
                continue
            ultima['imagen'] = None
            tamano = (imagen.shape[1], imagen.shape[0])
            puntos = puntos_de_imagen(imagen)
            contorno, quieta = None, False
            if puntos is not None:
                contorno = contorno_en_imagen(*puntos)
                # Como max_chessboard_speed de camera_calibration: si se mueve, esquinas malas
                quieta = esta_quieta(contorno, estado['anterior'])
                valores = parametros_vista(contorno, tamano)
                if quieta and es_nueva(valores, parametros):
                    vistas.append(puntos)
                    parametros.append(valores)
                    fotos.append(imagen)
                    estado['resultado'] = None  # con una foto más hay que volver a calibrar
                    llenas = progreso(parametros)
                    barras = ' '.join(f'{n} {p:.0%}' for n, p in zip(BARRAS, llenas))
                    nodo.get_logger().info(f'Foto {len(fotos)}: {barras}')
            estado['anterior'] = contorno
            resultado = estado['resultado']
            activos = {'calibrar': listo_para_calibrar(parametros),
                       'guardar': resultado is not None and resultado['error_px'] < ERROR_MAX_PX}
            pulsado, estado['pulsado'] = estado['pulsado'], None
            if pulsado == 'calibrar' and activos['calibrar']:
                resultado = estado['resultado'] = calibrar(vistas, tamano, parametros)
                error = resultado['error_px']
                quitadas = len(resultado['descartadas'])
                estado['mensaje'] = (f'Error: {error:.2f} px ({quitadas} fotos quitadas).\n' + (
                    'Bien: pulsa SAVE.' if error < ERROR_MAX_PX else
                    f'Hace falta menos de {ERROR_MAX_PX:.1f} px y no se puede quitar ninguna '
                    'foto más sin vaciar una barra: haz más fotos, quieta, y calibra otra vez.'))
                nodo.get_logger().info(f'Calibración con {len(vistas)} fotos: {error:.3f} px, '
                                       f'K = {resultado["matriz"].ravel().round(1).tolist()}, '
                                       f'D = {resultado["distorsion"].round(3).tolist()}')
                usadas = [i for i in range(len(vistas)) if i not in resultado['descartadas']]
                peores = sorted(zip(resultado['errores_px'], usadas), reverse=True)[:5]
                nodo.get_logger().info('Fotos con más error: ' + ', '.join(
                    f'calibracion_{i:02d} {e:.2f} px' for e, i in peores) + '. Descartadas: '
                    + (', '.join(f'calibracion_{i:02d}' for i in resultado['descartadas'])
                       or 'ninguna'))
                guardar_fotos(directorio, fotos)  # para poder revisarlas aunque no se guarde
            elif pulsado == 'guardar' and activos['guardar']:
                os.makedirs(os.path.dirname(salida), exist_ok=True)
                with open(salida, 'w', encoding='utf-8') as f:
                    yaml.safe_dump(a_camera_info(resultado['matriz'], resultado['distorsion'],
                                                 tamano, NOMBRE_CAMARA),
                                   f, sort_keys=False, default_flow_style=None)
                guardar_fotos(directorio, fotos)
                estado['mensaje'] = f'Guardado {os.path.basename(salida)}\ny {len(fotos)} fotos.'
                nodo.get_logger().info(f'Guardado {salida} y {len(fotos)} fotos en {directorio}')
            cv2.imshow(VENTANA, dibujar(imagen, contorno, quieta, progreso(parametros),
                                        len(parametros), activos, estado['mensaje']))
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    nodo.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
