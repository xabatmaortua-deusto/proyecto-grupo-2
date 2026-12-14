"""
Graba en MP4 la cámara de la bandeja, sin corregir.

En el contenedor, con la cámara lanzada:

    python3 grabar_video.py ~/ros_workspace/datasets/fichas/crudo/2026-12-10/t1_A_luzlab.mp4
"""

import argparse

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('salida')
    parser.add_argument('--topic', default='/camara_bandeja/image_raw')
    parser.add_argument('--fps', type=float, default=10.0, help='los de la cámara')
    parser.add_argument('--segundos', type=float, default=30.0)
    args = parser.parse_args()

    rclpy.init()
    nodo = rclpy.create_node('grabar_video')
    puente = CvBridge()
    estado = {'video': None, 'n': 0}

    def recibir(mensaje):
        imagen = puente.imgmsg_to_cv2(mensaje, desired_encoding='bgr8')
        if estado['video'] is None:
            alto, ancho = imagen.shape[:2]
            estado['video'] = cv2.VideoWriter(args.salida, cv2.VideoWriter_fourcc(*'mp4v'),
                                              args.fps, (ancho, alto))
            nodo.get_logger().info(f'Grabando {ancho}x{alto} en {args.salida}')
        estado['video'].write(imagen)
        estado['n'] += 1

    nodo.create_subscription(Image, args.topic, recibir, 10)
    try:
        while rclpy.ok() and estado['n'] < args.segundos * args.fps:
            rclpy.spin_once(nodo, timeout_sec=1.0)
    except (KeyboardInterrupt, ExternalShutdownException):  # Ctrl+C: se cierra el vídeo igual
        pass
    if estado['video'] is not None:
        estado['video'].release()
    print(f"{estado['n']} imágenes en {args.salida}")
    nodo.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
