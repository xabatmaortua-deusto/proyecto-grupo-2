"""
Comprueba si la calibración guardada de la cámara de la bandeja sigue valiendo, sin calibrar.

    ros2 run signos_fichas comprobar_calibracion
    ros2 run signos_fichas comprobar_calibracion --ros-args -p fotos:=8

Con la cámara en marcha (camara_bandeja.launch.py), se pone la hoja de 4 ArUco en varios sitios
de la imagen, sobre todo cerca de los bordes y las esquinas, y quieta en cada uno. De cada foto
se calcula el error de reproyección con la K y la D de camara_bandeja.yaml, sin recalcularlas.
Si el error total está por debajo de 1,5 px (lo mismo que pide SAVE en el calibrador), la
calibración vale; si no, probablemente se ha tocado el enfoque o la lente y hay que recalibrar.
"""

import os

TOPIC_IMAGEN = '/camara_bandeja/image_raw'
CALIBRACION = '~/ros_workspace/src/signos_bringup/config/camara_bandeja.yaml'
FOTOS = 5  # fotos en sitios distintos: una sola foto esconde parte del error


def main():
    """Recoge las fotos de la hoja, escribe el error de cada una y si la calibración vale."""
    from cv_bridge import CvBridge
    import numpy as np
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image
    from signos_fichas.calibracion import (calibracion_vale, CalibracionCamara,
                                           contorno_en_imagen, ERROR_MAX_PX, error_reproyeccion,
                                           es_nueva, esta_quieta, parametros_vista,
                                           puntos_de_imagen)

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    nodo = rclpy.create_node('comprobar_calibracion')
    log = nodo.get_logger()
    ruta = os.path.expanduser(nodo.declare_parameter('ruta_calibracion', CALIBRACION).value)
    topic = nodo.declare_parameter('topic_imagen', TOPIC_IMAGEN).value
    n_fotos = nodo.declare_parameter('fotos', FOTOS).value
    calibracion = CalibracionCamara.desde_yaml(ruta)
    ancho, alto = calibracion.tamano_imagen
    puente = CvBridge()
    ultima = {'imagen': None}
    nodo.create_subscription(
        Image, topic, lambda m: ultima.update(imagen=puente.imgmsg_to_cv2(m, 'bgr8')), 1)
    log.info(f'Calibración de {ruta} ({ancho}x{alto}). Pon la hoja quieta en {n_fotos} sitios '
             'distintos, sobre todo cerca de los bordes y las esquinas de la imagen')

    errores, parametros, anterior = [], [], None
    try:
        while rclpy.ok() and len(errores) < n_fotos:
            rclpy.spin_once(nodo, timeout_sec=0.1)
            imagen, ultima['imagen'] = ultima['imagen'], None
            if imagen is None:
                continue
            if (imagen.shape[1], imagen.shape[0]) != (ancho, alto):
                log.error(f'La cámara da {imagen.shape[1]}x{imagen.shape[0]} y la calibración es '
                          f'de {ancho}x{alto}: lanza la cámara a esa resolución o recalibra')
                break
            puntos = puntos_de_imagen(imagen)
            contorno = None if puntos is None else contorno_en_imagen(*puntos)
            if contorno is not None and esta_quieta(contorno, anterior):
                valores = parametros_vista(contorno, (ancho, alto))
                if es_nueva(valores, parametros):
                    parametros.append(valores)
                    errores.append(error_reproyeccion(puntos, calibracion.matriz_camara,
                                                      calibracion.coeficientes_distorsion))
                    log.info(f'Foto {len(errores)}/{n_fotos}: {errores[-1]:.2f} px')
            anterior = contorno
    except KeyboardInterrupt:
        pass

    if len(errores) == n_fotos:
        total = float(np.sqrt(np.mean(np.square(errores))))
        if calibracion_vale(errores):
            log.info(f'Error total {total:.2f} px (< {ERROR_MAX_PX} px): la calibración vale')
        else:
            log.warning(f'Error total {total:.2f} px (>= {ERROR_MAX_PX} px): la calibración ya no '
                        'vale (¿enfoque o lente tocados?). Hay que recalibrar: '
                        'ros2 run signos_fichas calibrador')
    nodo.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
