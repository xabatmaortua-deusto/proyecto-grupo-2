"""Tests de coger_dejar.py con un robot que no se mueve y una pinza falsa que puede fallar.

Necesitan los mensajes de ROS (dentro del contenedor), pero no MoveIt ni ningún nodo en marcha.
"""

import os
import threading
import time
from math import asin, atan2, pi
from types import SimpleNamespace

import pytest

pytest.importorskip("moveit_msgs")

import yaml  # noqa: E402
from geometry_msgs.msg import Pose  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402

from signos_robot import coger_dejar  # noqa: E402
from signos_robot.coger_dejar import CogerDejar  # noqa: E402
from signos_robot.esperas import Averia  # noqa: E402

MESA = os.path.join(os.path.dirname(__file__), "..", "..", "signos_bringup", "config", "mesa.yaml")
B = {"letra": "B", "x": -0.12, "y": 0.32, "theta": 0.0}


class RobotQuieto:
    """Lo que CogerDejar usa de ControlRobot. Los movimientos salen bien; la pinza hace lo que diga `dedos`.

    dedos(pedida, anterior): anchura (mm) a la que acaba la pinza. Tarda `retraso` s en moverse, como la real.
    """

    efector_final = "wrist_3_link"
    velocidad = 0.0
    ruido = 0.0
    acepta_escena = True

    def __init__(self, dedos, retraso=0.0):
        self.dedos, self.retraso, self.anchura, self.ordenes, self.escenas, self.log = dedos, retraso, 15.0, [], [], []
        self.pose, self.vivo, self.fallan = Pose(), True, set()
        self.articulaciones = [0.0, -1.57, -1.57, -1.57, 1.57, 0.0]
        self.pose.position.z = 0.4
        self.scene_client = "escena"

    # --- pinza: publica su anchura todo el rato, como rg2_driver
    def create_subscription(self, tipo, topic, leer, cola):
        def publicar():
            while self.vivo:
                self.ruido *= -1
                angulo = 0.855211333 - asin((7.720897365417915 + self.anchura + self.ruido) / 110.6835961023352)
                leer(JointState(name=["finger_joint"], position=[angulo]))
                time.sleep(0.005)
        threading.Thread(target=publicar, daemon=True).start()

    def mover_pinza(self, anchura, fuerza):
        self.ordenes.append(f"pinza {anchura:.0f}")
        final = self.dedos(anchura, self.anchura)
        if self.retraso:  # El driver da la orden por acabada antes de que los dedos se muevan
            threading.Timer(self.retraso, lambda: setattr(self, "anchura", final)).start()
        else:
            self.anchura = final

    # --- brazo y MoveIt: todo sale bien salvo lo que haya en `fallan`
    def _mover(self, que, pose=None):
        self.ordenes.append(que)
        if que in self.fallan:
            return False
        if pose is not None:
            self.pose = pose
        return True

    def articulaciones_actuales(self):
        return self.articulaciones

    def pose_actual(self):
        return self.pose

    def direccion_cierre(self):
        return 0.0

    def mover_a_pose(self, pose, postura):
        return self._mover("encima", pose)

    def mover_trayectoria(self, poses):
        z = poses[-1].position.z
        return self._mover("baja" if z < self.pose.position.z else "sube", poses[-1])

    def mover_articulaciones(self, articulaciones):
        return self._mover("articulaciones")

    def create_client(self, tipo, nombre):
        return nombre

    def llamar(self, cliente, peticion):
        if cliente == "escena":
            self.escenas.append(peticion.scene)
        return SimpleNamespace(success=self.acepta_escena,
                               scene=SimpleNamespace(world=SimpleNamespace(collision_objects=[])))

    def get_logger(self):
        return SimpleNamespace(**{n: self.log.append for n in ("info", "warning", "error")})


def con_ficha(pedida, anterior):
    """Hay una ficha entre los dedos: al cerrar se para en ella."""
    return max(pedida, 17.5)


@pytest.fixture
def crear(monkeypatch):
    monkeypatch.setattr(coger_dejar, "ESPERA_PINZA_S", 0.2)
    robots = []

    def _crear(dedos=con_ficha, **kw):
        with open(MESA, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        robots.append(RobotQuieto(dedos, **kw))
        return robots[-1], CogerDejar(robots[-1], config)

    yield _crear
    for robot in robots:
        robot.vivo = False


def test_coge_y_deja(crear):
    robot, cd = crear()
    assert cd.coger(B) and cd.dejar(0)
    assert robot.ordenes == ["pinza 40", "encima", "baja", "pinza 15", "sube",
                             "sube", "articulaciones", "baja", "baja", "pinza 32", "sube"]


def test_sin_ficha_entre_los_dedos_no_la_da_por_cogida(crear):
    robot, cd = crear(lambda pedida, anterior: pedida)
    assert not cd.coger(B)
    assert robot.ordenes[-1] == "pinza 40"  # La deja abierta
    assert any("15.0 mm" in t for t in robot.log)


def test_si_la_pinza_no_se_cierra_no_la_da_por_cogida(crear):
    """Con los dedos abiertos la pinza también está «por encima de anchura_cerrada»: eso no es llevar una ficha."""
    _, cd = crear(lambda pedida, anterior: anterior if pedida < anterior and pedida == 15.0 else pedida)
    assert not cd.coger(B)


def test_no_se_fia_de_la_pinza_mientras_se_esta_moviendo(crear):
    """El driver a veces da la orden por acabada antes de que los dedos se muevan."""
    _, cd = crear(lambda pedida, anterior: pedida, retraso=0.03)
    assert not cd.coger(B)
    _, cd = crear(con_ficha, retraso=0.03)
    assert cd.coger(B)


def test_una_medida_con_ruido_no_para_el_robot(crear):
    """La anchura de la pinza real puede bailar un poco sin que los dedos se muevan."""
    robot, cd = crear()
    robot.ruido = 0.4
    assert cd.coger(B) and cd.dejar(0)


def test_no_baja_a_por_la_ficha_con_los_dedos_cerrados(crear):
    robot, cd = crear(lambda pedida, anterior: 15.0)  # Atascada
    with pytest.raises(Averia, match="15 mm"):
        cd.coger(B)
    assert "baja" not in robot.ordenes and "encima" not in robot.ordenes


def test_si_se_escurre_al_subir_no_la_da_por_cogida(crear):
    robot, cd = crear()
    subir = robot.mover_trayectoria

    def se_escurre(poses):
        ok = subir(poses)
        if robot.ordenes[-1] == "sube":
            robot.anchura = 15.0
        return ok

    robot.mover_trayectoria = se_escurre
    assert not cd.coger(B)


def test_si_se_cae_por_el_camino_no_la_da_por_colocada(crear):
    robot, cd = crear()
    assert cd.coger(B)
    robot.anchura = 15.0
    assert not cd.dejar(0)
    assert "pinza 32" not in robot.ordenes and any("caído" in t for t in robot.log)


def test_si_no_la_suelta_no_sube_ni_la_da_por_colocada(crear):
    robot, cd = crear()
    assert cd.coger(B)
    robot.dedos = lambda pedida, anterior: 17.5
    with pytest.raises(Averia, match="17 mm|18 mm"):
        cd.dejar(0)
    assert robot.ordenes[-1].startswith("pinza")  # Se queda abajo, sin arrastrar la ficha


def test_al_fallar_quita_de_moveit_la_ficha_que_no_ha_cogido(crear):
    """Si se queda en la escena, es un obstáculo que no existe justo donde hay que volver a bajar."""
    robot, cd = crear(lambda pedida, anterior: pedida)
    assert not cd.coger(B)
    ultima = robot.escenas[-1]
    pegada = robot.escenas[0].robot_state.attached_collision_objects[0].object
    assert [o.id for o in ultima.world.collision_objects] == [pegada.id]
    assert ultima.world.collision_objects[0].operation == ultima.world.collision_objects[0].REMOVE


def test_la_deja_derecha_aunque_la_posicion_del_brazo_llegue_tarde(crear):
    """Con el ordenador cargado, al acabar un movimiento la posición leída puede ser de antes de girar la muñeca."""
    robot, cd = crear()
    assert cd.coger(B)
    orientacion = robot.pose.orientation  # RobotQuieto no la cambia al ir a la palabra: es la lectura vieja
    antes = 2 * atan2(orientacion.z, orientacion.w)
    assert cd.dejar(0)
    ahora = 2 * atan2(robot.pose.orientation.z, robot.pose.orientation.w)
    # La pinza tiene que girar lo mismo que la letra: de theta a la de la zona de la palabra
    assert abs((ahora - antes - (cd.config["palabra"]["theta"] - B["theta"]) + pi) % (2 * pi) - pi) < 0.01


def test_la_escena_empieza_sin_las_fichas_de_la_palabra_anterior(crear):
    """Si solo se vuelve a lanzar el orquestador, MoveIt se acuerda de ellas y son obstáculos que ya no existen."""
    robot, cd = crear()
    cd.poner_escena(con_fichas=False)
    vacia, nueva = robot.escenas
    for objetos in ([a.object for a in vacia.robot_state.attached_collision_objects], vacia.world.collision_objects):
        assert [(o.id, o.operation) for o in objetos] == [("", o.REMOVE) for o in objetos] and objetos  # Todas
    assert "mesa" in [o.id for o in nueva.world.collision_objects]


def test_sin_la_mesa_en_moveit_no_se_mueve(crear):
    robot, cd = crear()
    robot.acepta_escena = False
    with pytest.raises(Averia, match="mesa"):
        cd.poner_escena(con_fichas=False)


def test_en_simulacion_no_se_comprueba_el_agarre(crear):
    robot, cd = crear(lambda pedida, anterior: pedida)  # La pinza simulada se cierra del todo aunque haya ficha
    cd.comprobar_agarre = False
    assert cd.coger(B) and cd.dejar(0)


def test_ir_home_dice_por_que_no_puede(crear):
    robot, cd = crear()
    robot.fallan.add("articulaciones")
    assert not cd.ir_home()
    assert any("teach pendant" in t for t in robot.log)


def test_ir_home_no_da_una_vuelta_a_la_base(crear):
    robot, cd = crear()
    robot.articulaciones[0] = 5.2  # 300 grados
    assert not cd.ir_home()
    assert robot.ordenes == []
