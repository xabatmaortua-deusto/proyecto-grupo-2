#!/usr/bin/python3
"""Lee la postura actual del robot y la escribe lista para pegarla en mesa.yaml (robot.home o robot.palabra).

Sirve para elegir `home` en el laboratorio: se lleva el robot a mano (teach pendant, modo libre) a una postura con la
pinza hacia abajo y FUERA del campo de la cámara de la bandeja, se comprueba en la imagen de la cámara que no se ve
el brazo y se ejecuta esto. No mueve el robot: solo escucha /joint_states.

Uso (con el robot o la simulación ya lanzados, en otra terminal):
    cd /home/laboratorio/ros_workspace && source install/setup.bash
    python3 pruebas/leer_home.py
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

ARTICULACIONES = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                  "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


def main() -> None:
    rclpy.init()
    nodo = Node("leer_home")
    posiciones = {}

    def cb_articulaciones(msg: JointState) -> None:
        for nombre, posicion in zip(msg.name, msg.position):
            if nombre in ARTICULACIONES:
                posiciones[nombre] = posicion

    nodo.create_subscription(JointState, "/joint_states", cb_articulaciones, 10)
    nodo.get_logger().info("Esperando a /joint_states...")
    while rclpy.ok() and not all(j in posiciones for j in ARTICULACIONES):
        rclpy.spin_once(nodo, timeout_sec=0.1)

    valores = ", ".join(f"{posiciones[j]:.4f}" for j in ARTICULACIONES)
    print(f"\n  home: [{valores}]\n")
    print("Copia la línea en la sección robot: de signos_bringup/config/mesa.yaml y vuelve a compilar.")
    nodo.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
