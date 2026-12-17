"""Nodo de gestos con dos cámaras (I1): mano y cara → /signos/palabra · Responsable: Keltse.

Es una capa fina, como el nodo de fichas: cada imagen de la cámara de la mano pasa por
reconocer(frame_bgr) y cada imagen de la cámara de la cara por estado_cara(frame_bgr), de la vía
elegida con metodo:=clasico|dl. Lo que se ve se lo cuenta a Control (comun/control.py), que decide
cuándo se escucha a la mano, cuándo se borra la última letra y cuándo termina la palabra. Publica
PalabraEnCurso (texto y terminada), como dice el contrato de CLAUDE.md.

    ros2 run signos_gestos nodo_gestos --ros-args -p metodo:=clasico
    ros2 run signos_gestos nodo_gestos --ros-args -p metodo:=dl -p ver:=true
    ros2 run signos_gestos nodo_gestos --ros-args -p topic_mano:=/cam1/image_raw \
        -p topic_cara:=/cam2/image_raw

Por qué un reloj aparte
-----------------------
Las dos cámaras no van sincronizadas ni a la misma velocidad (la ELP da 10 o 30 fps según la
luz), y Control y Palabra cuentan FOTOGRAMAS (p. ej. 30 = 1 s con los ojos cerrados). Por eso las
imágenes solo actualizan «lo último que se ha visto» y un temporizador a `frecuencia` Hz (30,
la de los umbrales) le pasa a Control la última letra y el último estado de la cara. Así los
tiempos de los gestos no dependen de la cámara. Si una cámara deja de mandar imágenes más de
`caducidad` s, se toma como «sin mano» / «sin cara».

Se publica la palabra cada vez que cambia y, además, se repite cada `repetir` s: si se pierde el
mensaje con terminada = true, el robot no empezaría nunca.

La lógica (la clase Gestos) no usa ROS: se prueba en test/test_nodo_gestos.py.
"""

NADA = '?'
SIN_CARA = 'sin_cara'
TOPIC_MANO = '/camara_mano/image_raw'
TOPIC_CARA = '/camara_cara/image_raw'
TOPIC_PALABRA = '/signos/palabra'
FRECUENCIA = 30.0    # Hz: la de los umbrales en fotogramas de Control y Palabra
# s sin imágenes de una cámara para darla por perdida. Algo más que el hueco entre imágenes a
# 10 fps (0,1 s), pero menos que ESTABLE tics (10 / 30 Hz): si la cámara se para, su última
# imagen no dura lo bastante para que Palabra acepte una letra que ya no se ve.
CADUCIDAD = 0.2
REPETIR = 1.0        # s entre repeticiones del último mensaje


class Gestos:
    """Lo último que ve cada cámara y el Control de la palabra. Sin ROS.

    reconocer(frame_bgr) -> letra o '?' y estado_cara(frame_bgr) -> estado de la cara son las
    funciones de la vía elegida. Los tiempos (t) son segundos de un mismo reloj.
    """

    def __init__(self, reconocer, estado_cara, control=None, caducidad=CADUCIDAD,
                 repetir=REPETIR):
        from signos_gestos.comun.control import Control
        self.reconocer, self.estado_cara = reconocer, estado_cara
        self.control = control or Control()
        self.caducidad, self.repetir = caducidad, repetir
        self.letra, self.t_mano = NADA, None
        self.cara, self.t_cara = SIN_CARA, None
        self.publicado, self.t_publicado = None, None    # (texto, terminada) y cuándo

    def imagen_mano(self, frame_bgr, t):
        """Llega una imagen de la cámara de la mano."""
        self.letra, self.t_mano = self.reconocer(frame_bgr), t

    def imagen_cara(self, frame_bgr, t):
        """Llega una imagen de la cámara de la cara."""
        self.cara, self.t_cara = self.estado_cara(frame_bgr), t

    def paso(self, t):
        """Un tic del reloj: actualiza Control y devuelve (evento, mensaje).

        evento: 'empezar', 'borrar', 'terminar' o None. mensaje: (texto, terminada) que hay que
        publicar ahora, o None si no toca.
        """
        letra = self.letra if self._reciente(self.t_mano, t) else NADA
        cara = self.cara if self._reciente(self.t_cara, t) else SIN_CARA
        evento = self.control.actualizar(cara, letra)
        actual = (self.control.texto, self.control.terminada)
        if actual != self.publicado or t - self.t_publicado >= self.repetir:
            self.publicado, self.t_publicado = actual, t
            return evento, actual
        return evento, None

    def _reciente(self, t_imagen, t):
        return t_imagen is not None and t - t_imagen <= self.caducidad


def funciones_de(metodo):
    """Devuelve reconocer y estado_cara de la vía elegida: clasico o dl."""
    if metodo == 'clasico':
        from signos_gestos.clasico.cara import estado_cara
        from signos_gestos.clasico.reconocer import reconocer
        return reconocer, estado_cara
    if metodo == 'dl':
        from signos_gestos.dl.cara import estado_cara
        from signos_gestos.dl.reconocer import ReconocedorDL
        return ReconocedorDL().reconocer, estado_cara
    raise ValueError(f'metodo tiene que ser clasico o dl, no {metodo}')


def main():
    """Nodo ROS: dos suscripciones a imagen, un temporizador y el publicador de la palabra."""
    import cv2
    from cv_bridge import CvBridge
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from sensor_msgs.msg import Image
    from signos_interfaces.msg import PalabraEnCurso

    rclpy.init()
    nodo = rclpy.create_node('nodo_gestos')
    log = nodo.get_logger()
    metodo = nodo.declare_parameter('metodo', 'clasico').value
    topic_mano = nodo.declare_parameter('topic_mano', TOPIC_MANO).value
    topic_cara = nodo.declare_parameter('topic_cara', TOPIC_CARA).value
    frecuencia = nodo.declare_parameter('frecuencia', FRECUENCIA).value
    ver = nodo.declare_parameter('ver', False).value

    gestos = Gestos(*funciones_de(metodo))
    puente = CvBridge()
    publicador = nodo.create_publisher(PalabraEnCurso, TOPIC_PALABRA, 10)
    vistas = {}

    def ahora():
        return nodo.get_clock().now().nanoseconds / 1e9

    def recibir_mano(mensaje):
        imagen = puente.imgmsg_to_cv2(mensaje, desired_encoding='bgr8')
        gestos.imagen_mano(imagen, ahora())
        vistas['mano'] = imagen

    def recibir_cara(mensaje):
        imagen = puente.imgmsg_to_cv2(mensaje, desired_encoding='bgr8')
        gestos.imagen_cara(imagen, ahora())
        vistas['cara'] = imagen

    def tic():
        evento, salida = gestos.paso(ahora())
        if evento:
            log.info(f'{evento}: palabra «{gestos.control.texto}»')
        if salida:
            texto, terminada = salida
            publicador.publish(PalabraEnCurso(texto=texto, terminada=terminada))
        if ver and vistas:
            for nombre, imagen in vistas.items():
                linea = (f'{gestos.control.estado}  letra {gestos.letra}  cara {gestos.cara}'
                         f'  palabra {gestos.control.texto or "-"}')
                vista = imagen.copy()
                cv2.putText(vista, linea, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 0), 2)
                cv2.imshow(f'nodo_gestos: {nombre}', vista)
            cv2.waitKey(1)

    # Cola de 1: si el reconocimiento va más lento que la cámara, se usa siempre la última imagen
    nodo.create_subscription(Image, topic_mano, recibir_mano, 1)
    nodo.create_subscription(Image, topic_cara, recibir_cara, 1)
    nodo.create_timer(1.0 / frecuencia, tic)
    log.info(f'Método {metodo}: mano {topic_mano}, cara {topic_cara} -> {TOPIC_PALABRA}. '
             'Guiño para empezar, inclinar la cabeza para borrar, cerrar los ojos para terminar')
    try:
        rclpy.spin(nodo)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
