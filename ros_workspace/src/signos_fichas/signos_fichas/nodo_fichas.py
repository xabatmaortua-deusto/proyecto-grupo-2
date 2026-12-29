"""
Nodo de visión de fichas (B7): lee la cámara de la bandeja y publica /signos/fichas.

Es una capa fina sobre cadena.py: cada imagen pasa por la cadena completa (lente, ArUco,
enderezar, detección y letra, con metodo:=clasico|dl) y las fichas se pasan al marco world del
robot con bandeja_a_world. Publica una FichaArray con todas las fichas reconocidas, con el stamp
de la imagen y frame_id "world" (contrato de CLAUDE.md). Si no se ven min_aruco (2) ArUco no
publica nada; los que se han visto antes y ahora tapa un reflejo se recuerdan (MemoriaAruco).

    ros2 launch signos_bringup camara_bandeja.launch.py visor:=false
    ros2 run signos_fichas nodo_fichas --ros-args -p metodo:=clasico -p ver:=true

Dónde está la bandeja respecto al robot sale de mesa.yaml (bandeja.aruco_0 y bandeja.angulo_0_1,
medidos con la pinza en B3). Mientras no estén, se supone la bandeja centrada en bandeja.centro
con el ArUco 0 -> 1 hacia +X de world, y el nodo avisa de que las posiciones son provisionales.
"""

import os
import time

from signos_fichas.bandeja import ANCHO_MM, bandeja_a_world, CALIBRACION, FONDO_MM

TOPIC_IMAGEN = '/camara_bandeja/image_raw'
TOPIC_FICHAS = '/signos/fichas'
# Como mucho 5 imágenes por segundo: el robot junta 5 por ficha, y mirar todas las que manda la
# cámara ocupa dos núcleos del ordenador que también mueve el brazo
PERIODO_S = 0.2


def colocacion_de_config(config):
    """
    Devuelve (aruco_0, angulo_0_1, medida) de la sección bandeja de mesa.yaml.

    Si aún no se han medido (B3), se sacan de bandeja.centro suponiendo el ArUco 0 -> 1 hacia +X
    de world, y medida es False.
    """
    bandeja = config['bandeja']
    if 'aruco_0' in bandeja and 'angulo_0_1' in bandeja:
        x, y = bandeja['aruco_0']
        return (float(x), float(y)), float(bandeja['angulo_0_1']), True
    cx, cy = bandeja['centro']
    # Con angulo_0_1 = 0, el centro de la bandeja queda en (ancho/2, -fondo/2) desde el ArUco 0
    return (cx - ANCHO_MM / 2000, cy + FONDO_MM / 2000), 0.0, False


def fichas_a_world(fichas, aruco_0, angulo_0_1):
    """Pasa las fichas de la cadena (mm de la bandeja) a dicts del mensaje Ficha en world (m)."""
    salida = []
    for f in fichas:
        x, y, theta = bandeja_a_world(f['x'], f['y'], f['theta'], aruco_0, angulo_0_1)
        salida.append({'letra': f['letra'], 'x': x, 'y': y, 'theta': theta,
                       'confianza': float(f['confianza'])})
    return salida


def en_la_bandeja(ficha, bandeja):
    """
    Comprueba si la ficha (en world) cae dentro de la bandeja de mesa.yaml.

    La cámara ve todo lo que hay entre los ArUco, también la palabra: esas no se publican.
    """
    cx, cy = bandeja['centro']
    return (abs(ficha['x'] - cx) <= bandeja['ancho'] / 2
            and abs(ficha['y'] - cy) <= bandeja['fondo'] / 2)


def main():
    """Publica las fichas de cada imagen de la cámara hasta Ctrl+C."""
    from ament_index_python.packages import get_package_share_directory
    import cv2
    from cv_bridge import CvBridge
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from sensor_msgs.msg import Image
    from signos_fichas.bandeja import cargar_calibracion, MemoriaAruco
    from signos_fichas.cadena import dibujar, METODOS, procesar
    from signos_interfaces.msg import Ficha, FichaArray
    import yaml

    rclpy.init()
    nodo = rclpy.create_node('nodo_fichas')
    log = nodo.get_logger()
    metodo = nodo.declare_parameter('metodo', 'clasico').value
    if metodo not in METODOS:
        raise SystemExit(f'metodo tiene que ser clasico o dl, no {metodo}')
    topic_imagen = nodo.declare_parameter('topic_imagen', TOPIC_IMAGEN).value
    ruta_calibracion = nodo.declare_parameter('ruta_calibracion', CALIBRACION).value
    defecto = os.path.join(get_package_share_directory('signos_bringup'), 'config', 'mesa.yaml')
    ruta_config = nodo.declare_parameter('config', defecto).value
    ver = nodo.declare_parameter('ver', False).value
    # Con 2 basta (a veces los reflejos tapan el 2 y el 3); lejos de los que se ven, más error
    min_aruco = nodo.declare_parameter('min_aruco', 2).value

    calibracion = cargar_calibracion(ruta_calibracion)
    if calibracion is None:
        log.warn(f'No hay calibración en {ruta_calibracion}: no se corrige la lente')
    with open(ruta_config, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    aruco_0, angulo_0_1, medida = colocacion_de_config(config)
    if not medida:
        log.warn('La posición de la bandeja en world es PROVISIONAL (falta medirla en B3: '
                 'bandeja.aruco_0 y bandeja.angulo_0_1 en mesa.yaml)')
    puente = CvBridge()
    memoria = MemoriaAruco()
    publicador = nodo.create_publisher(FichaArray, TOPIC_FICHAS, 10)
    anterior = 0.0

    def recibir(mensaje):
        nonlocal anterior
        if time.monotonic() - anterior < PERIODO_S:
            return
        anterior = time.monotonic()
        imagen = puente.imgmsg_to_cv2(mensaje, desired_encoding='bgr8')
        try:
            fichas, enderezada = procesar(imagen, metodo, calibracion, min_aruco=min_aruco,
                                          memoria=memoria)
        except ValueError as error:  # p. ej., la imagen no es de la resolución calibrada
            log.error(str(error), throttle_duration_sec=5.0)
            return
        if fichas is None:
            log.warn(f'No se ven {min_aruco} ArUco: no se publican fichas',
                     throttle_duration_sec=5.0)
            return
        en_world = [f for f in fichas_a_world(fichas, aruco_0, angulo_0_1)
                    if en_la_bandeja(f, config['bandeja'])]
        salida = FichaArray(fichas=[Ficha(**f) for f in en_world])
        salida.header.stamp = mensaje.header.stamp  # el instante de la imagen
        salida.header.frame_id = 'world'
        publicador.publish(salida)
        if ver:
            cv2.imshow(f'nodo_fichas ({metodo})', dibujar(enderezada, fichas))
            cv2.waitKey(1)

    # Cola de 1: si el procesado va más lento que la cámara, se usa siempre la última imagen
    nodo.create_subscription(Image, topic_imagen, recibir, 1)
    log.info(f'Método {metodo}: {topic_imagen} -> {TOPIC_FICHAS}')
    try:
        rclpy.spin(nodo)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
