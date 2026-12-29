"""Coger una ficha de la bandeja y dejarla derecha en un hueco de la palabra (C2).

ir_home(), coger(ficha) y dejar(hueco) devuelven True o False; el orquestador decide qué hacer. Si falla algo que no se
arregla repitiendo (la pinza no se abre, MoveIt se ha parado...), lanzan Averia.

De la pinza no se cree lo que contesta el driver, sino la anchura medida: hay que verla abierta antes de bajar y al
soltar, y con la ficha dentro al cerrar, al subir y antes de bajar al hueco.

    ros2 run signos_robot probar_coger_dejar                                  # B al hueco 0
    ros2 run signos_robot probar_coger_dejar --ros-args -p letra:=A -p hueco:=1
    ros2 run signos_robot probar_coger_dejar --ros-args -p simulacion:=false # robot real
"""

import os
import time
from collections import deque
from math import sin
from statistics import median

from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene, PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

from signos_robot.escena import cajas_escena, escena_moveit, HUECO_FICHA_M
from signos_robot.esperas import Averia
from signos_robot.geometria import (alturas, cierre_coger, cierre_dejar, girar_z, muneca, muy_girado, normalizar,
                                    objeto_cercano, posicion_hueco, postura_encima)

ESLABONES_PINZA = ["onrobot_rg2_base_link", "left_outer_knuckle", "left_inner_knuckle", "left_inner_finger",
                   "right_outer_knuckle", "right_inner_knuckle", "right_inner_finger"]
LECTURAS_QUIETA = 3  # La anchura llega a 10 Hz: con 3 seguidas iguales, la pinza ha dejado de moverse
MARGEN_ANCHURA_MM = 5.0  # Lo que puede diferir la anchura medida de la que se espera
ESPERA_PINZA_S = 2.0  # Lo que se espera a que la pinza llegue a su sitio antes de darla por atascada


class CogerDejar:
    """Mueve el robot (un ControlRobot ya creado) para coger y dejar fichas."""

    def __init__(self, control, config: dict, comprobar_agarre: bool = True) -> None:
        self.control, self.config, self.comprobar_agarre = control, config, comprobar_agarre
        self.robot, self.pinza = config["robot"], config["pinza"]
        self.z_coger, self.z_dejar = alturas(config)
        self.cliente_escena = control.create_client(GetPlanningScene, "get_planning_scene")
        self.anchuras = deque(maxlen=LECTURAS_QUIETA)  # Las últimas medidas (mm)
        control.create_subscription(JointState, "/joint_states", self._leer_anchura, 10)
        self.cogida = None   # (theta, cierre de los dedos, id en MoveIt, pose de la muñeca) de la ficha que lleva
        self.n_cogidas = 0

    def poner_escena(self, con_fichas: bool) -> None:
        """Mesa y bandeja en MoveIt, y la pinza vacía. Hay que llamarlo antes de mover nada.

        Primero lo quita todo: si solo se vuelve a lanzar el orquestador, MoveIt se acuerda de las fichas de la palabra
        anterior, y son obstáculos que ya no están.
        """
        todo = CollisionObject(operation=CollisionObject.REMOVE)  # Sin id
        self._aplicar(AttachedCollisionObject(link_name=self.control.efector_final, object=todo), [todo])
        escena = escena_moveit(cajas_escena(self.config, con_fichas))
        if not self.control.llamar(self.control.scene_client, ApplyPlanningScene.Request(scene=escena)).success:
            raise Averia("MoveIt no ha aceptado la mesa y la bandeja, y sin ellas podría chocar")

    # ------------------------------------------------------------------ lo que usa el orquestador
    def ir_home(self) -> bool:
        try:
            if muy_girado(self.control.articulaciones_actuales(), self.robot["home"]):
                raise RuntimeError("El brazo está muy girado respecto a home y tendría que dar casi una vuelta")
            self._separarse_de_la_mesa()
            self.control.velocidad = self.robot["velocidad_general"]
            if not self.control.mover_articulaciones(self.robot["home"]):
                raise RuntimeError("No se ha podido ir a home en línea directa")
            return True
        except RuntimeError as error:
            self.control.get_logger().error(f"{error}. Acércalo a home con el teach pendant y vuelve a lanzar")
            return False

    def coger(self, ficha: dict) -> bool:
        """Coge la ficha {letra, x, y, theta} y sube con ella. False si no la ha cogido."""
        log = self.control.get_logger()
        id_ficha = None
        try:
            self._separarse_de_la_mesa()
            cierre = cierre_coger(ficha["theta"], self.config["palabra"]["theta"], self.robot["palabra"][0])
            giro = normalizar(cierre - self.control.direccion_cierre())
            encima = self._pose(self.control.pose_actual(), giro, ficha["x"], ficha["y"],
                                self.z_coger + self.robot["altura_aproximacion"])
            abajo = self._pose(encima, 0.0, ficha["x"], ficha["y"], self.z_coger)
            log.info(f"Cogiendo la {ficha['letra']} en x={ficha['x']:.3f} y={ficha['y']:.3f}")

            self.control.velocidad = self.robot["velocidad_general"]
            self._abrir(self.pinza["anchura_abierta"])
            postura = postura_encima(ficha["x"], ficha["y"], cierre, self.robot["home"])
            if not self.control.mover_a_pose(encima, postura):
                raise RuntimeError("No se ha podido ir encima de la ficha (¿fuera de alcance o choca con algo?)")
            self.control.velocidad = self.robot["velocidad_aproximacion"]
            self._mover(abajo, "bajar a la ficha")
            id_ficha = self._sujetar(ficha)
            self.control.mover_pinza(self.pinza["anchura_cerrada"], self.pinza["fuerza"])
            self._comprobar_ficha("La pinza no ha cogido la ficha")
            self._mover(encima, "subir con la ficha")
            self._comprobar_ficha("La ficha se ha escurrido al subir")
            self.control.velocidad = self.robot["velocidad_general"]
            self.cogida = (ficha["theta"], cierre, id_ficha, encima)
            return True
        except RuntimeError as error:
            log.error(str(error))
            if id_ficha is not None:  # Si no, la ficha sigue pegada en MoveIt y no se puede planificar nada
                self._abrir(self.pinza["anchura_abierta"])
                self._soltar(id_ficha, cogida=False)
            return False

    def dejar(self, hueco: int) -> bool:
        """Deja la ficha en el hueco con la letra derecha. False si algo falla."""
        log = self.control.get_logger()
        theta, cierre_al_coger, id_ficha, encima_ficha = self.cogida
        x, y = posicion_hueco(self.config, hueco)
        try:
            log.info(f"Dejándola en el hueco {hueco}: x={x:.3f} y={y:.3f}")
            # Subir para no rozar la bandeja
            p = encima_ficha.position
            self._mover(self._pose(encima_ficha, 0.0, p.x, p.y, self.z_coger + self.robot["altura_transporte"]),
                        "subir la ficha")
            # Ir encima de la palabra con la muñeca ya girada; desde ahí, solo líneas rectas sin girar
            articulaciones = list(self.robot["palabra"])
            cierre = cierre_dejar(theta, cierre_al_coger, self.config["palabra"]["theta"])
            articulaciones[5] = muneca(cierre, articulaciones[0])
            if not self.control.mover_articulaciones(articulaciones):
                raise RuntimeError("No se ha podido ir a la zona de la palabra")
            # La orientación se calcula con la que tenía al cogerla. Si se mide aquí, recién parado, con el ordenador
            # cargado puede ser la de mitad del movimiento, y la ficha quedaría torcida
            encima = self._pose(encima_ficha, normalizar(cierre - cierre_al_coger), x, y,
                                self.z_coger + self.robot["altura_aproximacion"])
            abajo = self._pose(encima, 0.0, x, y, self.z_dejar)
            self._mover(encima, "ir encima del hueco")
            self._comprobar_ficha("La ficha se ha caído por el camino")
            self.control.velocidad = self.robot["velocidad_aproximacion"]
            self._mover(abajo, "bajar al hueco")
            self._abrir(self.pinza["anchura_soltar"])
            self._soltar(id_ficha)
            self.cogida = None
            self._mover(encima, "subir")
            self.control.velocidad = self.robot["velocidad_general"]
            return True
        except RuntimeError as error:
            log.error(str(error))
            return False

    # ------------------------------------------------------------------ movimiento
    def _separarse_de_la_mesa(self) -> None:
        """Si la pinza se ha quedado baja (p. ej. al fallar cogiendo), sube recto antes de ir hacia ningún lado."""
        p = self.control.pose_actual()
        z = self.z_coger + self.robot["altura_aproximacion"]
        if p.position.z < z - 0.005:
            self.control.velocidad = self.robot["velocidad_aproximacion"]
            self._mover(self._pose(p, 0.0, p.position.x, p.position.y, z), "subir para separarse de la mesa")

    def _mover(self, pose, que: str) -> None:
        """En línea recta."""
        if not self.control.mover_trayectoria([pose]):
            raise RuntimeError(f"No se ha podido {que} (¿fuera de alcance o choca con algo?)")

    @staticmethod
    def _pose(base, giro: float, x: float, y: float, z: float):
        """Pose en (x, y, z) con la orientación de `base` girada `giro` en Z."""
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = float(x), float(y), float(z)
        q = base.orientation
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = girar_z(
            (q.x, q.y, q.z, q.w), giro)
        return pose

    # ------------------------------------------------------------------ pinza
    def _leer_anchura(self, msg: JointState) -> None:
        if "finger_joint" in msg.name:
            angulo = msg.position[msg.name.index("finger_joint")]
            # Inversa de anchura_a_rad() de rg2_driver
            self.anchuras.append(110.6835961023352 * sin(0.855211333 - angulo) - 7.720897365417915)

    def _anchura(self, llega) -> float:
        """Anchura medida (mm) cuando `llega(anchura)` y los dedos ya no se mueven, o donde se hayan quedado.

        No basta con que la orden haya acabado: el driver a veces la acaba antes de que los dedos se muevan.
        """
        self.anchuras.clear()
        inicio = time.monotonic()
        while time.monotonic() - inicio < 10.0:
            medidas = list(self.anchuras)
            if len(medidas) == LECTURAS_QUIETA:
                quieta = max(medidas) - min(medidas) < 0.5
                if quieta and llega(medidas[-1]) or time.monotonic() - inicio > ESPERA_PINZA_S:
                    return median(medidas)
            time.sleep(0.02)
        raise Averia("No llega la anchura de la pinza: ¿se ha parado rg2_driver?")

    def _abrir(self, anchura: float) -> None:
        """Pone la pinza a `anchura` y lo comprueba: con los dedos cerrados no se puede ni bajar ni soltar."""
        def abierta(medida):
            return abs(medida - anchura) < MARGEN_ANCHURA_MM

        self.control.mover_pinza(anchura, self.pinza["fuerza"])
        medida = self._anchura(abierta)
        if not abierta(medida):
            raise Averia(f"La pinza está a {medida:.0f} mm y tendría que haberse abierto a {anchura:.0f} mm")

    def _comprobar_ficha(self, si_no: str) -> None:
        """Con la ficha dentro, la pinza se para en el ancho de la ficha: ni cerrada del todo ni sin cerrar."""
        if not self.comprobar_agarre:
            return
        ancho = self.config["fichas"]["tamano"][0] * 1000
        medida = self._anchura(lambda mm: mm < ancho + MARGEN_ANCHURA_MM)
        if not self.pinza["anchura_cerrada"] + self.pinza["margen_agarre"] < medida < ancho + MARGEN_ANCHURA_MM:
            raise RuntimeError(f"{si_no} (la pinza está a {medida:.1f} mm)")

    # ------------------------------------------------------------------ escena de MoveIt
    def _sujetar(self, ficha: dict) -> str:
        """Pega la ficha a la pinza en MoveIt (la de la escena o, si no hay, una caja nueva). Devuelve su id."""
        id_ficha = objeto_cercano(self._fichas_en_escena(), ficha["x"], ficha["y"])
        adjunto = AttachedCollisionObject(link_name=self.control.efector_final, touch_links=ESLABONES_PINZA)
        adjunto.object.operation = CollisionObject.ADD
        if id_ficha is None:
            self.n_cogidas += 1
            id_ficha = self._id_nueva()
            ancho, largo, alto = self.config["fichas"]["tamano"]
            # Con HUECO_FICHA_M, como en escena.py: apoyada en la bandeja, MoveIt no deja levantarla
            z = self.config["mesa"]["z"] + self.config["bandeja"]["grosor_base"] + HUECO_FICHA_M + alto / 2
            pose = self._pose(Pose(), ficha["theta"], ficha["x"], ficha["y"], z)
            adjunto.object.header.frame_id = "world"
            adjunto.object.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[largo, ancho, alto]))
            adjunto.object.primitive_poses.append(pose)
        adjunto.object.id = id_ficha
        self._aplicar(adjunto)
        return id_ficha

    def _soltar(self, id_ficha: str, cogida: bool = True) -> None:
        """Despega la ficha de la pinza y se queda donde está. Si no se había cogido, la caja nueva se quita."""
        adjunto = AttachedCollisionObject(link_name=self.control.efector_final)
        adjunto.object.id, adjunto.object.operation = id_ficha, CollisionObject.REMOVE
        sobra = [] if cogida or id_ficha != self._id_nueva() else [
            CollisionObject(id=id_ficha, operation=CollisionObject.REMOVE)]
        self._aplicar(adjunto, sobra)

    def _aplicar(self, adjunto: AttachedCollisionObject, objetos: list = ()) -> None:
        escena = PlanningScene(is_diff=True)
        escena.robot_state.is_diff = True
        escena.robot_state.attached_collision_objects.append(adjunto)
        escena.world.collision_objects.extend(objetos)
        self.control.llamar(self.control.scene_client, ApplyPlanningScene.Request(scene=escena))

    def _id_nueva(self) -> str:
        """Id de la última ficha que no estaba en la escena (con el robot real, todas)."""
        return f"ficha_cogida_{self.n_cogidas}"

    def _fichas_en_escena(self) -> dict:
        """{id: (x, y)} de las fichas de la escena."""
        peticion = GetPlanningScene.Request()
        peticion.components.components = (PlanningSceneComponents.WORLD_OBJECT_NAMES
                                          | PlanningSceneComponents.WORLD_OBJECT_GEOMETRY)
        escena = self.control.llamar(self.cliente_escena, peticion).scene
        return {o.id: (o.pose.position.x + o.primitive_poses[0].position.x,
                       o.pose.position.y + o.primitive_poses[0].position.y)
                for o in escena.world.collision_objects if o.id.startswith("ficha") and o.primitive_poses}


def main() -> None:
    """Prueba: coge la ficha `letra` de mesa.yaml y la deja en `hueco`."""
    import rclpy
    import yaml
    from ament_index_python.packages import get_package_share_directory
    from rclpy.signals import SignalHandlerOptions

    from signos_robot.control_robot import ControlRobot

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl+C: ver ControlRobot.cerrar
    control = ControlRobot()
    try:
        control.esperar_al_sistema()
        defecto = os.path.join(get_package_share_directory("signos_bringup"), "config", "mesa.yaml")
        with open(control.declare_parameter("config", defecto).value) as f:
            config = yaml.safe_load(f)
        letra = control.declare_parameter("letra", "B").value
        hueco = control.declare_parameter("hueco", 0).value
        simulacion = control.declare_parameter("simulacion", True).value

        robot = CogerDejar(control, config, comprobar_agarre=not simulacion)
        robot.poner_escena(con_fichas=True)
        ficha = next(f for f in config["fichas"]["simulacion"] if f["letra"] == letra)
        if robot.ir_home() and robot.coger(ficha) and robot.dejar(hueco) and robot.ir_home():
            control.get_logger().info("Prueba completada")
        else:
            control.get_logger().error("La prueba no se ha completado")
    except KeyboardInterrupt:
        pass
    finally:
        control.cerrar()
        rclpy.try_shutdown()
