"""Nodo orquestador (R1): une la visión con el robot · Responsable: Keltse.

Escucha /signos/palabra y /signos/fichas, se lo cuenta al Orquestador (orquestador.py, la máquina
de estados) y mueve el robot con CogerDejar (coger_dejar.py, C2) según el estado:

    IR_HOME    → ir_home()          COGER → coger(ficha)          DEJAR → dejar(hueco)
    SIN_FICHA  → esperar X s y volver a mirar
    ESPERA_PALABRA / ESPERA_FICHAS → nada: avanzan cuando llegan los mensajes
    FIN / ERROR → el robot se queda quieto y el nodo termina

    ros2 run signos_robot orquestador                                    # simulación
    ros2 run signos_robot orquestador --ros-args -p simulacion:=false    # robot real
    ros2 run signos_robot orquestador --ros-args -p config:=/ruta/a/mesa.yaml

En simulación la escena lleva las fichas de ejemplo de mesa.yaml (las mismas que publica el nodo
falso de fichas) y no se comprueba el agarre; con el robot real, al revés.

Hilos: ControlRobot atiende los callbacks en un hilo propio. Los callbacks de los topics SOLO
actualizan el Orquestador (con un lock); los movimientos, que tardan, van en el hilo principal
(bucle()). bucle() no sabe nada de ROS: se prueba con un robot falso
(test/test_nodo_orquestador.py).
"""
import os
import threading
import time

from signos_robot.esperas import Averia, RECORDAR_S
from signos_robot.orquestador import Estado, Orquestador

# Valores acordados en docs/REPARTO_ROBOTICA.md (Equipo 4). La sección `orquestador:` de mesa.yaml
# la añade R2; mientras no esté, se usan estos.
POR_DEFECTO = {'n_huecos': 5, 'max_intentos': 3, 'espera_reintento': 5.0, 'n_detecciones': 5}
ESPERA_S = 0.05   # en ESPERA_PALABRA / ESPERA_FICHAS, cada cuánto se vuelve a mirar el estado


def config_orquestador(config):
    """Sección `orquestador:` de mesa.yaml, completada con POR_DEFECTO."""
    return {**POR_DEFECTO, **(config.get('orquestador') or {})}


def fichas_de_mensaje(mensaje):
    """Pasa un FichaArray a dicts {letra, x, y, theta, confianza}, lo que usa el Orquestador."""
    return [{'letra': f.letra, 'x': f.x, 'y': f.y, 'theta': f.theta, 'confianza': f.confianza}
            for f in mensaje.fichas]


# Lo que tiene que hacer la persona si el robot ve la letra pero no puede coger ninguna
MOTIVOS = {'lejos': 'está demasiado lejos y no llego: acercadla al robot',
           'apretada': 'tiene otra ficha al lado y no caben los dedos: separadlas',
           'vetada': 'no la cojo (no he podido, o está donde había otra que ya he cogido): '
                     'movedla un poco o poned otra'}


def describir(o):
    """Una línea para el log cuando cambia el estado."""
    letra = o.letra_pendiente()
    sin_ficha = (f'La {letra} que veo {MOTIVOS[o.motivos[0]]}' if o.motivos
                 else f'No hay ninguna {letra} libre en la bandeja: lo vuelvo a mirar')
    textos = {
        Estado.IR_HOME: 'Voy a home',
        Estado.ESPERA_PALABRA: 'Espero a que la palabra esté terminada',
        Estado.ESPERA_FICHAS: f'Busco una {letra} para el hueco {o.hueco}: espero una detección',
        Estado.SIN_FICHA: sin_ficha,
        Estado.COGER: f'Cojo la {letra} (intento {o.intentos + 1} de {o.max_intentos})',
        Estado.DEJAR: f'Dejo la {letra} en el hueco {o.hueco}',
        Estado.FIN: f'Palabra «{o.texto[:o.n_colocadas]}» colocada',
        Estado.ERROR: 'ERROR: el robot se para. Revisad la pinza y la zona antes de seguir',
    }
    return textos[o.estado]


def aviso_fichas(o, t):
    """Lo que se dice cada RECORDAR_S si en ESPERA_FICHAS no llega ninguna detección que valga."""
    ultima = ('todavía no ha llegado ninguna' if o.ultimo_stamp is None
              else f'la última es de hace {t - o.ultimo_stamp:.0f} s')
    return (f'No llegan detecciones por /signos/fichas ({ultima}): ¿está lanzada la cámara de la '
            'bandeja y se ven los ArUco?')


def bucle(orq, robot, lock, ahora, esperar, espera_reintento, log):
    """Hace lo que pide el estado del Orquestador hasta FIN o ERROR. Devuelve el estado final.

    robot: algo con ir_home(), coger(ficha) y dejar(hueco) que devuelven True/False (CogerDejar) o
           lanzan Averia si falla algo que no se arregla repitiendo.
    ahora(): instante actual en segundos, en el mismo reloj que el stamp de las FichaArray.
    esperar(s): dormir s segundos (mientras, los callbacks pueden cambiar el estado).
    log(texto): para avisar de cada cambio de estado.
    """
    anterior, avisado = None, 0.0
    while True:
        with lock:
            estado = orq.estado
            if estado != anterior:
                log(describir(orq))
                anterior, avisado = estado, ahora()
            ficha, hueco = orq.ficha, orq.hueco
        if estado in (Estado.FIN, Estado.ERROR):
            return estado
        try:
            if estado == Estado.IR_HOME:
                ok = robot.ir_home()
                with lock:
                    orq.en_home(ok, ahora())
            elif estado == Estado.COGER:
                ok = robot.coger(ficha)
                with lock:
                    orq.cogida(ok)
                if not ok:
                    log('No la he cogido: vuelvo a mirar la bandeja')
            elif estado == Estado.DEJAR:
                ok = robot.dejar(hueco)
                with lock:
                    orq.dejada(ok)
            elif estado == Estado.SIN_FICHA:
                esperar(espera_reintento)
                with lock:
                    orq.reintentar(ahora())
            else:                      # ESPERA_PALABRA o ESPERA_FICHAS: esperan a los mensajes
                esperar(ESPERA_S)
                if estado == Estado.ESPERA_FICHAS and ahora() - avisado > RECORDAR_S:
                    log(aviso_fichas(orq, ahora()))
                    avisado = ahora()
        except Averia as averia:
            log(str(averia))
            with lock:
                orq.averia()


def main():
    """Nodo ROS: lee mesa.yaml, escucha los topics, espera al robot y ejecuta bucle()."""
    import rclpy
    import yaml
    from ament_index_python.packages import get_package_share_directory
    from rclpy.signals import SignalHandlerOptions
    from rclpy.time import Time
    from signos_interfaces.msg import FichaArray, PalabraEnCurso

    from signos_robot.coger_dejar import CogerDejar
    from signos_robot.control_robot import ControlRobot

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # Ctrl+C: ver ControlRobot.cerrar
    control = ControlRobot()            # atiende los callbacks en su hilo
    log = control.get_logger()
    defecto = os.path.join(get_package_share_directory('signos_bringup'), 'config', 'mesa.yaml')
    ruta = control.declare_parameter('config', defecto).value
    simulacion = control.declare_parameter('simulacion', True).value
    with open(ruta, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    ajustes = config_orquestador(config)
    orq = Orquestador(ajustes['n_huecos'], ajustes['max_intentos'], ajustes['n_detecciones'],
                      config['robot']['alcance'])
    lock = threading.Lock()
    anterior = None                     # último mensaje de /signos/palabra

    def ahora():
        return control.get_clock().now().nanoseconds / 1e9

    def al_recibir_palabra(mensaje):
        nonlocal anterior
        with lock:
            if (mensaje.texto, mensaje.terminada) == anterior:
                return                  # el nodo de gestos repite el último mensaje cada segundo
            anterior = (mensaje.texto, mensaje.terminada)
            if not orq.terminada:
                log.info(f'Palabra: «{mensaje.texto}» ' + (
                    '(terminada)' if mensaje.terminada else '(el robot espera a que termine)'))
            orq.palabra(mensaje.texto, mensaje.terminada)
            if orq.letras_sobrantes:
                log.warning(f'Solo hay {orq.n_huecos} huecos: '
                            f'«{orq.letras_sobrantes}» no se coloca', once=True)

    def al_recibir_fichas(mensaje):
        stamp = Time.from_msg(mensaje.header.stamp).nanoseconds / 1e9
        with lock:
            orq.fichas(fichas_de_mensaje(mensaje), stamp)

    # Antes de esperar a nada: el robot real tarda en estar listo, y si la palabra se termina
    # mientras tanto no se puede perder
    control.create_subscription(PalabraEnCurso, '/signos/palabra', al_recibir_palabra, 10)
    control.create_subscription(FichaArray, '/signos/fichas', al_recibir_fichas, 10)

    try:
        control.esperar_al_sistema()
        robot = CogerDejar(control, config, comprobar_agarre=not simulacion)
        robot.poner_escena(con_fichas=simulacion)   # las fichas de ejemplo, solo en simulación
        modo = 'simulación' if simulacion else 'robot real'
        log.info(f'Orquestador listo ({modo}, {ruta})')
        bucle(orq, robot, lock, ahora, time.sleep, ajustes['espera_reintento'], log.info)
    except Averia as averia:
        log.error(f'{averia}. No se mueve nada')
    except KeyboardInterrupt:
        pass
    finally:
        control.cerrar()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
