"""Control del robot con MoveIt 2 (move_group), a partir de ejemplos/control_robot.py de la asignatura.

Cambios: la velocidad es un atributo (`velocidad`) en vez de una global, y no añade un suelo propio: la mesa
la pone la escena (escena.py). Además, primero se planifica, se comprueba que el brazo no da ningún rodeo
(geometria.py) y solo entonces se ejecuta: MoveIt puede devolver un plan válido que dé una vuelta entera a la base.
"""

import threading
import time
from math import degrees
from typing import List

import rclpy
from control_msgs.action import GripperCommand
from geometry_msgs.msg import Pose, PoseStamped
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
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from tf2_ros import Buffer, TransformListener

from signos_robot.geometria import DESVIO_MAX, desvio, GIRO_MAX_RECTA, giro_maximo, mas_cercana, misma_postura

SISTEMA_REFERENCIA = "world"  # En ROS 2 el sistema de referencia raíz del robot es "world"
GRUPO = "robot"
EFECTOR_FINAL = "wrist_3_link"
ARTICULACIONES = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                  "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
INTENTOS = 5  # MoveIt planifica al azar: si un plan no vale, se pide otro
SALTO_MAX = 0.2  # rad entre dos puntos de una línea recta (cada 1 cm); más es que el brazo cambia de postura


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

        # Se atienden los callbacks (joint_states, tf, ...) en un hilo aparte
        self.ejecutor = MultiThreadedExecutor()
        self.ejecutor.add_node(self)
        threading.Thread(target=self.ejecutor.spin, daemon=True).start()

        self.get_logger().info("Esperando a MoveIt (move_group)...")
        self.move_group_client.wait_for_server()
        self.execute_client.wait_for_server()
        self.cartesian_client.wait_for_service()
        self.ik_client.wait_for_service()
        self.scene_client.wait_for_service()
        while not all(j in self.__estado_articulaciones for j in self.articulaciones):
            time.sleep(0.05)

    def __cb_joint_states(self, msg: JointState) -> None:
        for nombre, posicion in zip(msg.name, msg.position):
            self.__estado_articulaciones[nombre] = posicion

    @staticmethod
    def __esperar(future):
        while not future.done():
            time.sleep(0.01)
        return future.result()

    def articulaciones_actuales(self) -> list:
        return [self.__estado_articulaciones[j] for j in self.articulaciones]

    def __ejecutar(self, trayectoria) -> bool:
        goal_handle = self.__esperar(self.execute_client.send_goal_async(
            ExecuteTrajectory.Goal(trajectory=trayectoria)))
        if not goal_handle.accepted:
            return False
        resultado = self.__esperar(goal_handle.get_result_async()).result
        return resultado.error_code.val == MoveItErrorCodes.SUCCESS

    @staticmethod
    def __posturas(trayectoria) -> list:
        return [punto.positions for punto in trayectoria.joint_trajectory.points]

    def mover_articulaciones(self, joint_goal: List[float]) -> bool:
        """Va a esa postura. Si ningún plan va directo, no se mueve y devuelve False."""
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
            goal_handle = self.__esperar(self.move_group_client.send_goal_async(goal))
            if not goal_handle.accepted:
                continue
            resultado = self.__esperar(goal_handle.get_result_async()).result
            if resultado.error_code.val != MoveItErrorCodes.SUCCESS:
                continue
            posturas = self.__posturas(resultado.planned_trajectory)
            if not posturas:  # Ya está en esa postura
                return True
            if desvio(posturas) <= DESVIO_MAX:
                return self.__ejecutar(resultado.planned_trajectory)
            self.get_logger().warning(f"Plan descartado: da un rodeo de {degrees(desvio(posturas)):.0f}°")
        return False

    def pose_actual(self) -> Pose:
        transformacion = self.tf_buffer.lookup_transform(
            SISTEMA_REFERENCIA, self.efector_final, rclpy.time.Time(),
            timeout=rclpy.duration.Duration(seconds=5.0))
        pose = Pose()
        pose.position.x = transformacion.transform.translation.x
        pose.position.y = transformacion.transform.translation.y
        pose.position.z = transformacion.transform.translation.z
        pose.orientation = transformacion.transform.rotation
        return pose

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
            respuesta = self.__esperar(self.ik_client.call_async(peticion))
            if respuesta.error_code.val != MoveItErrorCodes.SUCCESS:
                continue
            estado = dict(zip(respuesta.solution.joint_state.name, respuesta.solution.joint_state.position))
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
        self.__esperar(self.scene_client.call_async(peticion))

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
            respuesta = self.__esperar(self.cartesian_client.call_async(peticion))
            if respuesta.fraction != 1.0:
                continue
            giro = giro_maximo(self.__posturas(respuesta.solution))
            if giro <= GIRO_MAX_RECTA:
                return self.__ejecutar(respuesta.solution)
            self.get_logger().warning(f"Línea recta descartada: una articulación gira {degrees(giro):.0f}°")
        return False

    def mover_pinza(self, anchura_dedos: float, fuerza: float) -> bool:
        self.gripper_action_client.wait_for_server()
        goal = GripperCommand.Goal()
        goal.command.position = anchura_dedos
        goal.command.max_effort = fuerza
        goal_handle = self.__esperar(self.gripper_action_client.send_goal_async(goal))
        if not goal_handle.accepted:
            return False
        result = self.__esperar(goal_handle.get_result_async()).result
        return result.reached_goal

