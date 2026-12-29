"""
Nodo falso de gestos: publica en /signos/palabra una palabra escrita por teclado.

Sustituye a signos_gestos en simulación. Como el de verdad, publica la palabra entera cada vez que
se valida una letra ("B", "BO", "BOL"...) y, al final, la misma palabra con terminada = true (la
persona baja los brazos).

    ros2 run signos_bringup gestos_falsos                              # por teclado
    ros2 run signos_bringup gestos_falsos --ros-args -p palabra:=BOLA  # sola, una letra cada 2 s

Por teclado, cada letra escrita (y pulsar Intro) es una letra validada; se pueden escribir varias
de golpe. Intro sin nada termina la palabra, y lo que se escriba después empieza otra. Con
`palabra` el nodo la manda solo: es lo que usa simulacion.launch.py, porque un launch no puede
leer el teclado. El último mensaje se repite, como hace el nodo de verdad: si el robot aún no
estaba escuchando, la palabra no se pierde.
"""

from itertools import chain, repeat

TOPIC = '/signos/palabra'
PERIODO_S = 2.0  # con `palabra`, segundos entre una letra y la siguiente


class Deletreo:
    """La palabra que se va formando con lo que se escribe."""

    def __init__(self):
        self.texto = ''

    def escribir(self, linea):
        """Devuelve los mensajes (texto, terminada) que produce una línea escrita."""
        if not linea.strip():  # Intro sin letras: la persona baja los brazos
            if not self.texto:
                return []
            mensajes, self.texto = [(self.texto, True)], ''
            return mensajes
        mensajes = []
        for letra in linea.upper():
            if letra.isalpha():
                self.texto += letra
                mensajes.append((self.texto, False))
        return mensajes


def mensajes_de_palabra(palabra):
    """Devuelve los mensajes de una palabra deletreada de una vez, con el de terminada."""
    deletreo = Deletreo()
    return deletreo.escribir(palabra) + deletreo.escribir('')


def con_repeticion(mensajes):
    """Devuelve los mensajes uno a uno y, cuando se acaban, el último sin parar."""
    return chain(mensajes, repeat(mensajes[-1]))


def main():
    """Publica la palabra de `palabra` o, si no hay, la que se escriba por teclado."""
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from signos_interfaces.msg import PalabraEnCurso

    rclpy.init()
    nodo = rclpy.create_node('gestos_falsos')
    palabra = nodo.declare_parameter('palabra', '').value
    publicador = nodo.create_publisher(PalabraEnCurso, TOPIC, 10)

    dicho = None

    def publicar(texto, terminada):
        nonlocal dicho
        publicador.publish(PalabraEnCurso(texto=texto, terminada=terminada))
        if (texto, terminada) != dicho:  # las repeticiones no llenan el log
            nodo.get_logger().info(texto + (' (terminada)' if terminada else ''))
        dicho = (texto, terminada)

    try:
        if palabra:
            mensajes = con_repeticion(mensajes_de_palabra(palabra))
            nodo.create_timer(PERIODO_S, lambda: publicar(*next(mensajes)))
            rclpy.spin(nodo)
        else:
            # Solo publica: no hace falta spin, se lee el teclado hasta Ctrl+C o Ctrl+D
            deletreo = Deletreo()
            print('Escribe letras y pulsa Intro. Intro sin nada termina la palabra. '
                  'Ctrl+C para salir.', flush=True)
            while True:
                try:
                    linea = input()
                except EOFError:
                    break
                for texto, terminada in deletreo.escribir(linea):
                    publicar(texto, terminada)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
