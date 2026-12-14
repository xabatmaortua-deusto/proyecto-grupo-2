"""
Nodo que corrige la distorsión de la cámara de la bandeja y publica la imagen corregida.

Es el de la práctica 2: sirve para ver que la calibración está bien (las líneas rectas, como los
bordes de la hoja o de la bandeja, salen rectas también cerca de los bordes de la imagen).

    ros2 run signos_fichas corrector_distorsion
    ros2 run signos_fichas corrector_distorsion --ros-args -p alpha:=1.0
"""

TOPIC_IMAGEN = '/camara_bandeja/image_raw'
TOPIC_CORREGIDA = '/camara_bandeja/image_corregida'
CALIBRACION = '~/ros_workspace/src/signos_bringup/config/camara_bandeja.yaml'


def main():
    """Corrige cada imagen que llega hasta Ctrl+C."""
    import os

    from cv_bridge import CvBridge
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image
    from signos_fichas.calibracion import ALPHA_SIN_BORDES, CalibracionCamara

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    nodo = rclpy.create_node('corrector_distorsion')
    ruta = os.path.expanduser(nodo.declare_parameter('ruta_calibracion', CALIBRACION).value)
    alpha = nodo.declare_parameter('alpha', ALPHA_SIN_BORDES).value
    entrada = nodo.declare_parameter('topic_imagen', TOPIC_IMAGEN).value
    salida = nodo.declare_parameter('topic_imagen_corregida', TOPIC_CORREGIDA).value
    calibracion = CalibracionCamara.desde_yaml(ruta, alpha)
    puente = CvBridge()
    publicador = nodo.create_publisher(Image, salida, 10)

    def recibir(mensaje):
        corregida = calibracion.corregir(puente.imgmsg_to_cv2(mensaje, desired_encoding='bgr8'))
        salida_msg = puente.cv2_to_imgmsg(corregida, encoding='bgr8')
        salida_msg.header = mensaje.header  # es la misma captura
        publicador.publish(salida_msg)

    nodo.create_subscription(Image, entrada, recibir, 10)
    nodo.get_logger().info(f'Calibración de {ruta}: corrigiendo {entrada} en {salida}')
    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        pass
    nodo.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
