"""Control del robot con MoveIt 2 (move_group), a partir de ejemplos/control_robot.py de la asignatura.

Cambios: la velocidad es un atributo (`velocidad`) en vez de una global, y no añade un suelo propio: la mesa
la pone la escena (escena.py). Además, primero se planifica, se comprueba que el brazo no da ningún rodeo
(geometria.py) y solo entonces se ejecuta: MoveIt puede devolver un plan válido que dé una vuelta entera a la base.
"""

import threading
import time
from math import atan2, degrees, inf
from typing import List

import rclpy
from control_msgs.action import GripperCommand
from controller_manager_msgs.srv import ListControllers
from geometry_msgs.msg import Point, Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    CollisionObject,
    Constraints,
    JointConstraint,
    MoveItErrorCodes,
    PlanningScene,
    RobotState,
)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetPositionIK
from rclpy.action import ActionClient
from rclpy.clock import ClockType
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from signos_robot.esperas import Averia, controlador_activo, esperar_a, LIMITE_S, respuesta
from signos_robot.geometria import (DESVIO_MAX, desvio, GIRO_MAX_RECTA, giro_maximo, mas_cercana, misma_postura,
                                    rotar)

SISTEMA_REFERENCIA = "world"  # En ROS 2 el sistema de referencia raíz del robot es "world"
GRUPO = "robot"
EFECTOR_FINAL = "wrist_3_link"
ARTICULACIONES = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                  "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
INTENTOS = 5  # MoveIt planifica al azar: si un plan no vale, se pide otro. Y si un movimiento se corta, también
PAUSA_S = 0.5  # Para que el brazo esté quieto antes de planificar otra vez desde donde se ha cortado
SIN_BRAZO_S = 5.0  # Sin saber nada del brazo durante este tiempo, se da por parado su nodo
LIMITE_TF_S = 5.0  # Lo que se espera a saber dónde está el brazo
SALTO_MAX = 0.2  # rad entre dos puntos de una línea recta (cada 1 cm); más es que el brazo cambia de postura
INTENTOS_PINZA = 3
LIMITE_PINZA_S = 15.0  # rg2_driver da la orden por perdida a los 10 s


class ControlRobot(Node):
    """Control del robot con MoveIt 2 a través de sus acciones y servicios (move_group)."""

    def __init__(self, id_robot: str = "") -> None:
        """id_robot: "" para un robot individual, o "203", "204"... en las escenas con dos robots."""
        super().__init__("control_robot")
        if id_robot:
            self.group_name = f"robot_{id_robot}"
            self.efector_final = f"{id_robot}_{EFECTOR_FINAL}"
            self.articulaciones = [f"{id_robot}_{j}" for j in ARTICULACIONES]
            accion_pinza = f"robot_{id_robot}/rg2_action_server"
        else:
            self.group_name = GRUPO
            self.efector_final = EFECTOR_FINAL
            self.articulaciones = list(ARTICULACIONES)
            accion_pinza = "rg2_action_server"
        self.__estado_articulaciones = {}
        self.__visto = 0.0  # Cuándo dijo el brazo por última vez dónde está
        self.__en_curso = None  # Resultado, todavía sin llegar, de lo último que se ha mandado hacer
        self.velocidad = 0.1  # Velocidad y aceleración máximas (fracción de las máximas del robot)

        self.create_subscription(JointState, "/joint_states", self.__cb_joint_states, 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.move_group_client = ActionClient(self, MoveGroup, "move_action")
        self.execute_client = ActionClient(self, ExecuteTrajectory, "execute_trajectory")
        self.cartesian_client = self.create_client(GetCartesianPath, "compute_cartesian_path")
        self.ik_client = self.create_client(GetPositionIK, "compute_ik")
        self.scene_client = self.create_client(ApplyPlanningScene, "apply_planning_scene")
        self.gripper_action_client = ActionClient(self, GripperCommand, accion_pinza)
        self.__controladores = self.create_client(ListControllers, "/controller_manager/list_controllers")
        self.__stop = self.create_publisher(String, "/trajectory_execution_event", 10)

        # Se atienden los callbacks (joint_states, tf, ...) en un hilo aparte. Con MultiThreadedExecutor, solo escuchar
        # al brazo (500 mensajes por segundo) ocupa un núcleo entero del ordenador que también mueve el robot
        self.ejecutor = SingleThreadedExecutor()
        self.ejecutor.add_node(self)
        self.__hilo = threading.Thread(target=self.ejecutor.spin, daemon=True)
        self.__hilo.start()

    def parar(self) -> None:
        """Corta el movimiento que haya a medias. Si no se le dice, MoveIt lo sigue aunque este programa acabe.

        Como el botón Stop de RViz: si se cancela la acción, MoveIt no lo mira hasta que acaba el movimiento.
        """
        if self.__en_curso is not None:
            self.__stop.publish(String(data="stop"))
            try:
                respuesta(self.__en_curso, lambda: True, "MoveIt", limite=2.0)
            except Averia as averia:
                self.get_logger().error(str(averia))

    def cerrar(self) -> None:
        """Para acabar, también con Ctrl+C. Hay que haber llamado a rclpy.init con SignalHandlerOptions.NO.

        Si no, con Ctrl+C ROS se cierra antes de llegar aquí y ya no se puede parar el brazo.
        """
        self.parar()
        self.ejecutor.shutdown()
        # Si el hilo sigue en marcha al salir, Python aborta y parece que algo ha fallado
        self.__hilo.join(timeout=5.0)
        self.destroy_node()

    def esperar_al_sistema(self) -> None:
        """Espera a MoveIt, al brazo y a la pinza. Hay que llamarlo antes de mover nada."""
        def esperar(listo, que: str) -> None:
            def solo_y_listo() -> bool:
                self.__comprobar_que_no_hay_otro()
                return listo()
            esperar_a(solo_y_listo, que, self.get_logger())

        def acepta_movimientos() -> bool:
            try:
                return self.brazo_listo(limite=2.0)
            except Averia:
                return False  # Recién arrancado, ROS puede perder la respuesta: se vuelve a preguntar

        moveit = [self.move_group_client.server_is_ready, self.execute_client.server_is_ready,
                  self.cartesian_client.service_is_ready, self.ik_client.service_is_ready,
                  self.scene_client.service_is_ready]
        esperar(lambda: all(listo() for listo in moveit), "MoveIt (move_group)")
        esperar(lambda: all(j in self.__estado_articulaciones for j in self.articulaciones),
                "la posición del brazo (/joint_states)")
        esperar(self.gripper_action_client.server_is_ready, "la pinza (rg2_driver)")
        esperar(self.__controladores.service_is_ready, "controller_manager")
        # MoveIt contesta antes de que el robot active su controlador: si se mueve antes, falla nada más arrancar
        esperar(acepta_movimientos, "que el robot acepte movimientos (el real, con External Control en marcha en el "
                "teach pendant)")

    def __comprobar_que_no_hay_otro(self) -> None:
        if self.get_node_names().count("move_group") > 1:
            raise Averia("Hay otro sistema lanzado a la vez (dos move_group) y los dos moverían el robot: cierra el "
                         "otro (Ctrl+C en su terminal, o reinicia el contenedor) y vuelve a lanzar")

    def brazo_listo(self, limite: float = LIMITE_S) -> bool:
        """Di si el robot acepta movimientos: con una parada de seguridad o sin External Control, no."""
        lista = self.__controladores.call_async(ListControllers.Request())
        return controlador_activo(
            respuesta(lista, self.__controladores.service_is_ready, "El robot", limite).controller)

    def __cb_joint_states(self, msg: JointState) -> None:
        for nombre, posicion in zip(msg.name, msg.position):
            self.__estado_articulaciones[nombre] = posicion
        if self.articulaciones[0] in msg.name:  # La pinza publica en el mismo topic
            self.__visto = time.monotonic()

    def __accion(self, cliente, goal, quien: str, limite: float = LIMITE_S, sigue_vivo=lambda: True):
        """Manda `goal` y espera su resultado; None si no lo acepta. Averia si quien lo atiende deja de responder."""
        def vivo():
            return cliente.server_is_ready() and sigue_vivo()

        goal_handle = respuesta(cliente.send_goal_async(goal), vivo, quien)
        if not goal_handle.accepted:
            return None
        self.__en_curso = goal_handle.get_result_async()
        resultado = respuesta(self.__en_curso, vivo, quien, limite).result
        self.__en_curso = None
        return resultado

    @staticmethod
    def llamar(cliente, peticion):
        """Llama a un servicio de MoveIt y devuelve su respuesta."""
        return respuesta(cliente.call_async(peticion), cliente.service_is_ready, "MoveIt")

    def articulaciones_actuales(self) -> list:
        return [self.__estado_articulaciones[j] for j in self.articulaciones]

    def __ejecutar(self, trayectoria) -> bool:
        # Sin límite de tiempo: si se baja la velocidad en el teach pendant, puede tardar mucho. Pero si se para el
        # nodo del brazo, MoveIt lo esperaría para siempre
        resultado = self.__accion(self.execute_client, ExecuteTrajectory.Goal(trajectory=trayectoria),
                                  "El robot (o MoveIt)", inf, lambda: time.monotonic() - self.__visto < SIN_BRAZO_S)
        if resultado is not None and resultado.error_code.val == MoveItErrorCodes.SUCCESS:
            return True
        time.sleep(PAUSA_S)
        if not self.brazo_listo():
            raise Averia("El robot se ha parado a medio movimiento: ¿parada de seguridad, o External Control parado en "
                         "el teach pendant?")
        self.get_logger().warning("Se ha cortado un movimiento (¿el ordenador va muy cargado?). Sigo desde aquí")
        return False

    @staticmethod
    def __posturas(trayectoria) -> list:
        return [punto.positions for punto in trayectoria.joint_trajectory.points]

    def mover_articulaciones(self, joint_goal: List[float]) -> bool:
        """Va a esa postura. Si ningún plan va directo, no se mueve y devuelve False.

        Si el movimiento se corta por un parón del ordenador, sigue desde donde está. Con una parada de seguridad no: la
        tiene que mirar una persona, y lanza Averia.
        """
        self.__comprobar_que_no_hay_otro()
        restricciones = Constraints()
        for nombre, valor in zip(self.articulaciones, joint_goal):
            restricciones.joint_constraints.append(JointConstraint(
                joint_name=nombre, position=float(valor),
                tolerance_above=0.001, tolerance_below=0.001, weight=1.0))

        goal = MoveGroup.Goal()
        goal.request.group_name = self.group_name
        goal.request.num_planning_attempts = 10
        goal.request.allowed_planning_time = 5.0
        goal.request.max_velocity_scaling_factor = self.velocidad
        goal.request.max_acceleration_scaling_factor = self.velocidad
        goal.request.goal_constraints.append(restricciones)
        goal.request.start_state.is_diff = True
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        goal.planning_options.plan_only = True

        for _ in range(INTENTOS):
            resultado = self.__accion(self.move_group_client, goal, "MoveIt")
            if resultado is None or resultado.error_code.val != MoveItErrorCodes.SUCCESS:
                continue
            posturas = self.__posturas(resultado.planned_trajectory)
            if not posturas:  # Ya está en esa postura
                return True
            if desvio(posturas) > DESVIO_MAX:
                self.get_logger().warning(f"Plan descartado: da un rodeo de {degrees(desvio(posturas)):.0f}°")
            elif self.__ejecutar(resultado.planned_trajectory):
                return True
        return False

    def __transformacion(self, padre: str, marco: str, desde: Time):
        """Dónde está `marco` en `padre`, medido después de `desde`."""
        limite = time.monotonic() + LIMITE_TF_S
        while time.monotonic() < limite:
            try:
                medida = self.tf_buffer.lookup_transform(padre, marco, Time())
                if Time.from_msg(medida.header.stamp) >= desde:
                    return medida.transform
            except TransformException:
                pass  # Recién arrancado, todavía no ha llegado ninguna
            time.sleep(0.01)
        raise Averia(f"No llega la posición de {marco} (tf): ¿se ha parado robot_state_publisher?")

    def pose_actual(self) -> Pose:
        """Dónde está la muñeca ahora: la última posición que ha llegado puede ser de antes de moverse."""
        t = self.__transformacion(SISTEMA_REFERENCIA, self.efector_final, self.get_clock().now())
        return Pose(position=Point(x=t.translation.x, y=t.translation.y, z=t.translation.z), orientation=t.rotation)

    def direccion_cierre(self) -> float:
        """Dirección (rad, en XY) en la que se cierran los dedos.

        Los dedos se miran respecto a la muñeca, que siempre es igual: así da lo mismo que su última posición sea de
        hace un rato (rg2_driver se para con un fallo de red y se vuelve a lanzar).
        """
        a, b = (self.__transformacion(self.efector_final, dedo, Time(clock_type=ClockType.ROS_TIME)).translation
                for dedo in ("left_inner_finger", "right_inner_finger"))
        q = self.pose_actual().orientation
        x, y, _ = rotar((q.x, q.y, q.z, q.w), (b.x - a.x, b.y - a.y, b.z - a.z))
        return atan2(y, x)

    def pose_a_stamped(self, pose: Pose) -> PoseStamped:
        pose_stamped = PoseStamped()
        pose_stamped.header.frame_id = SISTEMA_REFERENCIA
        pose_stamped.pose = pose
        return pose_stamped

    def articulaciones_para(self, pose: Pose, postura: List[float]):
        """Articulaciones que llevan la muñeca a `pose` con el brazo colocado como en `postura`, o None."""
        peticion = GetPositionIK.Request()
        peticion.ik_request.group_name = self.group_name
        peticion.ik_request.ik_link_name = self.efector_final
        peticion.ik_request.robot_state.is_diff = True
        peticion.ik_request.robot_state.joint_state.name = self.articulaciones
        peticion.ik_request.robot_state.joint_state.position = [float(a) for a in postura]
        peticion.ik_request.avoid_collisions = True
        peticion.ik_request.pose_stamped = self.pose_a_stamped(pose)
        peticion.ik_request.timeout = rclpy.duration.Duration(seconds=0.1).to_msg()
        for _ in range(INTENTOS):  # Si no converge desde `postura`, prueba desde otra al azar: por eso se comprueba
            ik = self.llamar(self.ik_client, peticion)
            if ik.error_code.val != MoveItErrorCodes.SUCCESS:
                continue
            estado = dict(zip(ik.solution.joint_state.name, ik.solution.joint_state.position))
            solucion = [mas_cercana(estado[j], p) for j, p in zip(self.articulaciones, postura)]
            if misma_postura(solucion, postura):
                return solucion
        return None

    def mover_a_pose(self, pose: Pose, postura: List[float]) -> bool:
        """Lleva la muñeca a `pose` con el brazo colocado como en `postura`.

        A MoveIt se le pide la postura final y no solo la pose: con la pose elige él entre todas las maneras de llegar,
        y a veces da la vuelta al codo o una vuelta entera a la base (medido en simulación, 23-12).
        """
        articulaciones = self.articulaciones_para(pose, postura)
        return articulaciones is not None and self.mover_articulaciones(articulaciones)

    def añadir_caja_a_escena_de_planificacion(self, pose_caja: Pose, name: str,
                                              tamaño: tuple = (.1, .1, .1)) -> None:
        caja = CollisionObject()
        caja.id = name
        caja.header.frame_id = SISTEMA_REFERENCIA
        caja.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(tamaño)))
        caja.primitive_poses.append(pose_caja)
        caja.operation = CollisionObject.ADD

        peticion = ApplyPlanningScene.Request()
        peticion.scene = PlanningScene()
        peticion.scene.is_diff = True
        peticion.scene.robot_state = RobotState(is_diff=True)
        peticion.scene.world.collision_objects.append(caja)
        self.llamar(self.scene_client, peticion)

    def mover_trayectoria(self, poses: List[Pose]) -> bool:
        """Va por las poses en línea recta. Si el brazo tuviera que cambiar de postura, no se mueve: False."""
        peticion = GetCartesianPath.Request()
        peticion.header.frame_id = SISTEMA_REFERENCIA
        peticion.start_state.is_diff = True
        peticion.group_name = self.group_name
        peticion.link_name = self.efector_final
        peticion.waypoints = poses
        peticion.max_step = 0.01
        peticion.revolute_jump_threshold = SALTO_MAX
        peticion.avoid_collisions = True
        peticion.max_velocity_scaling_factor = self.velocidad
        peticion.max_acceleration_scaling_factor = self.velocidad
        for _ in range(INTENTOS):
            linea = self.llamar(self.cartesian_client, peticion)
            if linea.fraction != 1.0:
                continue
            giro = giro_maximo(self.__posturas(linea.solution))
            if giro > GIRO_MAX_RECTA:
                self.get_logger().warning(f"Línea recta descartada: una articulación gira {degrees(giro):.0f}°")
            elif self.__ejecutar(linea.solution):
                return True
        return False

    def mover_pinza(self, anchura_dedos: float, fuerza: float) -> None:
        """Da la orden y espera a que la pinza acabe. Cómo ha quedado se mira en la anchura medida, no aquí.

        rg2_driver se para con un fallo de red y el launch lo vuelve a lanzar: se le espera y se repite la orden.
        """
        goal = GripperCommand.Goal()
        goal.command.position = anchura_dedos
        goal.command.max_effort = fuerza
        for intento in range(1, INTENTOS_PINZA + 1):
            try:
                esperar_a(self.gripper_action_client.server_is_ready, "la pinza (rg2_driver)",
                          self.get_logger(), limite=LIMITE_PINZA_S)
                self.__accion(self.gripper_action_client, goal, "La pinza (rg2_driver)", LIMITE_PINZA_S)
                return
            except Averia as averia:
                self.__en_curso = None  # Ya no va a contestar: parar() no tiene que esperarla
                if intento == INTENTOS_PINZA:
                    raise
                self.get_logger().warning(f"{averia} → repito la orden")
