"""Tests de control_robot.py sin MoveIt ni robot: qué hace si un movimiento se corta o el brazo deja de contestar.

Necesitan los mensajes de ROS (dentro del contenedor), pero ningún nodo en marcha.
"""

import subprocess
import sys
import threading
import time
from math import cos, sin
from types import SimpleNamespace

import pytest

pytest.importorskip("moveit_msgs")

from controller_manager_msgs.msg import ControllerState  # noqa: E402
from controller_manager_msgs.srv import ListControllers  # noqa: E402
from geometry_msgs.msg import Pose, TransformStamped, Vector3  # noqa: E402
from moveit_msgs.action import ExecuteTrajectory, MoveGroup  # noqa: E402
from moveit_msgs.msg import MoveItErrorCodes  # noqa: E402
from moveit_msgs.srv import GetCartesianPath  # noqa: E402
from rclpy.clock import Clock, ClockType  # noqa: E402
from rclpy.duration import Duration  # noqa: E402
from tf2_ros import Buffer  # noqa: E402
from trajectory_msgs.msg import JointTrajectoryPoint  # noqa: E402

from signos_robot import control_robot  # noqa: E402
from signos_robot.control_robot import ARTICULACIONES, ControlRobot  # noqa: E402
from signos_robot.esperas import Averia, CONTROLADOR  # noqa: E402


class Moveit:
    """Cliente de una acción de MoveIt: contesta enseguida lo que diga `responder`, o nunca si es None."""

    def __init__(self, responder):
        self.responder, self.veces = responder, 0

    def server_is_ready(self):
        return True

    def send_goal_async(self, goal):
        self.veces += 1
        respuesta = self.responder(self.veces)
        final = SimpleNamespace(result=respuesta)
        resultado = SimpleNamespace(done=lambda: respuesta is not None, result=lambda: final)
        aceptado = SimpleNamespace(accepted=True, get_result_async=lambda: resultado)
        return SimpleNamespace(done=lambda: True, result=lambda: aceptado)


def plan(_):
    resultado = MoveGroup.Result()
    resultado.error_code.val = MoveItErrorCodes.SUCCESS
    resultado.planned_trajectory.joint_trajectory.points = [
        JointTrajectoryPoint(positions=[p] * 6) for p in (0.0, 0.1)]
    return resultado


def ejecucion(*codigos):
    """Cómo acaba cada ejecución; la última se repite."""
    def responder(vez):
        resultado = ExecuteTrajectory.Result()
        resultado.error_code.val = codigos[min(vez, len(codigos)) - 1]
        return resultado
    return responder


@pytest.fixture
def crear(monkeypatch):
    """Un ControlRobot sin nodo de ROS: MoveIt siempre encuentra camino y las ejecuciones acaban como se diga."""
    monkeypatch.setattr(control_robot, "PAUSA_S", 0.0)

    def _crear(ejecutar, brazo_listo=True):
        control = ControlRobot.__new__(ControlRobot)
        control.articulaciones, control.group_name, control.efector_final = ARTICULACIONES, "robot", "wrist_3_link"
        control.velocidad, control.log = 0.1, []
        control.move_group_client, control.execute_client = Moveit(plan), Moveit(ejecutar)
        control.cartesian_client = None
        linea = GetCartesianPath.Response(fraction=1.0, solution=plan(1).planned_trajectory)
        control.llamar = lambda cliente, peticion: linea
        control.get_node_names = lambda: ["move_group"]
        reloj = Clock(clock_type=ClockType.ROS_TIME)
        control.get_clock, control.tf_buffer = lambda: reloj, Buffer()
        control.brazo_listo = lambda: brazo_listo
        control.get_logger = lambda: SimpleNamespace(**{n: control.log.append for n in ("info", "warning", "error")})
        control._ControlRobot__visto, control._ControlRobot__en_curso = time.monotonic(), None
        control.paradas = []
        control._ControlRobot__stop = SimpleNamespace(publish=lambda mensaje: control.paradas.append(mensaje.data))
        return control

    return _crear


def test_si_un_movimiento_se_corta_sigue_desde_donde_esta(crear):
    """Un parón del ordenador corta el movimiento, pero el robot sigue bien: no hay que acabar en ERROR."""
    for mover in (lambda c: c.mover_articulaciones([0.1] * 6), lambda c: c.mover_trayectoria([Pose()])):
        control = crear(ejecucion(MoveItErrorCodes.CONTROL_FAILED, MoveItErrorCodes.SUCCESS))
        assert mover(control)
        assert control.execute_client.veces == 2


def test_si_se_corta_siempre_no_insiste_para_siempre(crear):
    for mover in (lambda c: c.mover_articulaciones([0.1] * 6), lambda c: c.mover_trayectoria([Pose()])):
        control = crear(ejecucion(MoveItErrorCodes.CONTROL_FAILED))
        assert not mover(control)
        assert control.execute_client.veces == control_robot.INTENTOS


def test_con_una_parada_de_seguridad_no_sigue_solo(crear):
    """Aunque se quite la parada enseguida: antes tiene que mirarlo una persona."""
    for mover in (lambda c: c.mover_articulaciones([0.1] * 6), lambda c: c.mover_trayectoria([Pose()])):
        control = crear(ejecucion(MoveItErrorCodes.CONTROL_FAILED), brazo_listo=False)
        with pytest.raises(Averia, match="parada de seguridad"):
            mover(control)
        assert control.execute_client.veces == 1


def test_ctrl_c_a_medio_movimiento_para_el_brazo(crear, monkeypatch):
    """Si no se le dice nada, MoveIt no se entera de que este programa ha acabado y el brazo sigue hasta el final."""
    def ctrl_c(_):
        raise KeyboardInterrupt

    control = crear(lambda vez: None)  # El movimiento no ha acabado
    monkeypatch.setattr(control_robot.time, "sleep", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        control.mover_articulaciones([0.1] * 6)
    monkeypatch.undo()
    monkeypatch.setattr(control_robot, "respuesta", lambda *_, **__: None)  # Ya se ha parado
    control.parar()
    assert control.paradas == ["stop"]


def test_sin_nada_a_medias_no_hay_que_parar_nada(crear):
    control = crear(ejecucion(MoveItErrorCodes.SUCCESS))
    assert control.mover_articulaciones([0.1] * 6)
    control.parar()
    assert control.paradas == []


def test_si_la_pinza_ya_no_esta_no_se_la_espera_al_cerrar(crear, monkeypatch):
    monkeypatch.setattr(control_robot, "LIMITE_PINZA_S", 0.05)
    control = crear(ejecucion(MoveItErrorCodes.SUCCESS))
    control.gripper_action_client = Moveit(lambda vez: None)  # No contesta nunca
    with pytest.raises(Averia, match="pinza"):
        control.mover_pinza(40.0, 20.0)
    control.log.clear()
    control.parar()
    assert control.log == [] and control.paradas == []


def test_si_el_brazo_deja_de_decir_donde_esta_no_se_queda_esperando(crear):
    """Si se para el nodo que mueve el brazo, MoveIt no contesta nunca."""
    control = crear(lambda vez: None)
    control._ControlRobot__visto = time.monotonic() - 60
    with pytest.raises(Averia, match="robot"):
        control.mover_articulaciones([0.1] * 6)


@pytest.mark.parametrize("al_principio", ["se pierde la respuesta", "no está"])
def test_al_arrancar_vuelve_a_preguntar_si_el_robot_no_contesta(crear, al_principio):
    """Recién arrancado, ROS puede perder la primera respuesta (visto en simulación): no es ninguna avería."""
    control, preguntas = crear(ejecucion(MoveItErrorCodes.SUCCESS)), []
    del control.brazo_listo  # Aquí hace falta el de verdad
    activo = ListControllers.Response(controller=[ControllerState(name=CONTROLADOR, state="active")])

    def preguntar(_):
        preguntas.append(1)
        contesta = len(preguntas) > 1
        return SimpleNamespace(done=lambda: contesta, result=lambda: activo)

    listo = SimpleNamespace(service_is_ready=lambda: True)
    control.cartesian_client = control.ik_client = control.scene_client = listo
    control.gripper_action_client = control.move_group_client
    control._ControlRobot__estado_articulaciones = dict.fromkeys(ARTICULACIONES, 0.0)
    control._ControlRobot__controladores = SimpleNamespace(
        call_async=preguntar,
        service_is_ready=lambda: al_principio != "no está" or len(preguntas) != 1)
    control.esperar_al_sistema()
    assert len(preguntas) == 2


def test_si_al_arrancar_hay_otro_sistema_abierto_lo_dice(crear, monkeypatch):
    """Con dos lanzados puede faltar cualquier cosa (la posición del brazo...): hay que decir el motivo de verdad."""
    control = crear(ejecucion(MoveItErrorCodes.SUCCESS))
    control.cartesian_client = control.ik_client = control.scene_client = SimpleNamespace(service_is_ready=lambda: True)
    control._ControlRobot__estado_articulaciones = {}  # No llega nunca
    nodos = ["move_group"]
    control.get_node_names = lambda: nodos

    def sleep(_):  # Mientras espera, aparece el move_group del otro
        assert len(nodos) < 3, "sigue esperando"
        nodos.append("move_group")

    monkeypatch.setattr(control_robot.time, "sleep", sleep)
    with pytest.raises(Averia, match="otro sistema"):
        control.esperar_al_sistema()


def poner(control, padre, hijo, hace, giro=0.0, **posicion):
    """Llega por tf dónde está `hijo` en `padre` (girado `giro` en Z), medido hace `hace` segundos."""
    t = TransformStamped(child_frame_id=hijo)
    t.header.frame_id, t.header.stamp = padre, (control.get_clock().now() - Duration(seconds=hace)).to_msg()
    t.transform.translation = Vector3(**posicion)
    t.transform.rotation.z, t.transform.rotation.w = sin(giro / 2), cos(giro / 2)
    control.tf_buffer.set_transform(t, "test")


def test_la_direccion_de_cierre_vale_aunque_la_pinza_lleve_un_rato_parada(crear):
    """rg2_driver se para con un fallo de red y se vuelve a lanzar: mientras, los dedos no dicen dónde están."""
    control = crear(ejecucion(MoveItErrorCodes.SUCCESS))
    poner(control, control.efector_final, "left_inner_finger", hace=8.0, x=-0.02, z=0.2)
    poner(control, control.efector_final, "right_inner_finger", hace=8.0, x=0.02, z=0.2)
    poner(control, "world", control.efector_final, hace=8.0)
    threading.Timer(0.1, lambda: poner(control, "world", control.efector_final, hace=0.0, giro=0.7)).start()
    assert control.direccion_cierre() == pytest.approx(0.7)  # La de ahora, no la de hace 8 s


@pytest.mark.parametrize("hay_una_vieja", [True, False])
def test_la_posicion_es_la_de_ahora_y_no_la_ultima_que_llego(crear, hay_una_vieja):
    """Con el ordenador cargado, la última puede ser de mitad de un movimiento que ya ha acabado.

    Y recién arrancado puede que no haya llegado ninguna: hay que esperarla.
    """
    control = crear(ejecucion(MoveItErrorCodes.SUCCESS))

    def llega(hace, x):
        poner(control, "world", control.efector_final, hace, x=x)

    if hay_una_vieja:
        llega(0.3, 0.0)
    threading.Timer(0.2, lambda: llega(0.0, 0.5)).start()
    assert control.pose_actual().position.x == pytest.approx(0.5)


def test_al_acabar_el_programa_sale_bien():
    """Con el hilo de los mensajes todavía en marcha, Python aborta al salir (código 250 en el launch)."""
    programa = ("import rclpy, time; from signos_robot.control_robot import ControlRobot; rclpy.init(); "
                "c = ControlRobot(); time.sleep(0.5); c.cerrar(); rclpy.try_shutdown()")
    assert subprocess.run([sys.executable, "-c", programa], timeout=30).returncode == 0
