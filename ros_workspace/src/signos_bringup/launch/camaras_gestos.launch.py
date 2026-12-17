"""
Cámaras de gestos: la de la mano y la de la cara (usb_cam) y, si se pide, el nodo de gestos.

    ros2 launch signos_bringup camaras_gestos.launch.py                       # solo las cámaras
    ros2 launch signos_bringup camaras_gestos.launch.py nodo:=true            # y el nodo (clásico)
    ros2 launch signos_bringup camaras_gestos.launch.py nodo:=true metodo:=dl ver:=true
    ros2 launch signos_bringup camaras_gestos.launch.py mano:=/dev/video2 cara:=/dev/video0

Publica /camara_mano/image_raw y /camara_cara/image_raw, los topics que lee por defecto
signos_gestos/nodo_gestos. Igual que camara_bandeja.launch.py del Equipo 9: un usb_cam por cámara,
cada uno en su espacio de nombres.

- Cada cámara USB suele crear dos dispositivos (/dev/video0 y /dev/video1, el segundo sin imagen),
  así que con dos cámaras lo normal es /dev/video0 y /dev/video2. Para saber cuál es cuál:
  v4l2-ctl --list-devices
- 1280 x 720: la resolución con la que se graba el dataset (signos_gestos/docs/CAMARA.md).
- La exposición y el balance de blancos de la cámara de la mano se fijan antes con v4l2-ctl
  (CAMARA.md): si van en automático, cambia el color de la piel y la vía clásica falla.
- Con el sistema completo (sistema.launch.py gestos:=clasico|dl) el nodo ya lo lanza ese launch:
  entonces este se usa con nodo:=false (por defecto), solo para las cámaras.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def camara(nombre, dispositivo):
    """Nodo usb_cam de una cámara, en el espacio de nombres `nombre`."""
    return Node(
        package='usb_cam', executable='usb_cam_node_exe', name='usb_cam',
        namespace=nombre, output='screen',
        parameters=[{
            'video_device': LaunchConfiguration(dispositivo),
            'pixel_format': LaunchConfiguration('formato_pixel'),
            'image_width': LaunchConfiguration('ancho'),
            'image_height': LaunchConfiguration('alto'),
            'framerate': LaunchConfiguration('fps'),
            'io_method': 'mmap',
            'camera_name': nombre,
            'camera_frame_id': nombre,
        }],
    )


def generate_launch_description():
    argumentos = [
        DeclareLaunchArgument('mano', default_value='/dev/video0',
                              description='Dispositivo de la cámara de la mano'),
        DeclareLaunchArgument('cara', default_value='/dev/video2',
                              description='Dispositivo de la cámara de la cara'),
        # MJPEG llega comprimido: con la cámara pasada a WSL por usbipd, yuyv no cabe en el
        # ancho de banda (igual que en camara_bandeja.launch.py)
        DeclareLaunchArgument('formato_pixel', default_value='mjpeg2rgb',
                              description='Formato de las cámaras: mjpeg2rgb, yuyv...'),
        DeclareLaunchArgument('ancho', default_value='1280', description='Ancho [px]'),
        DeclareLaunchArgument('alto', default_value='720', description='Alto [px]'),
        DeclareLaunchArgument('fps', default_value='30.0', description='Imágenes por segundo'),
        DeclareLaunchArgument('nodo', default_value='false',
                              description="'true' para lanzar también signos_gestos/nodo_gestos"),
        DeclareLaunchArgument('metodo', default_value='clasico',
                              description='Con nodo:=true, vía del nodo: clasico o dl'),
        DeclareLaunchArgument('ver', default_value='false',
                              description="Con nodo:=true, 'true' para ver las dos cámaras "
                                          'con la letra, la cara y la palabra'),
    ]
    nodo = Node(
        package='signos_gestos', executable='nodo_gestos', output='screen',
        parameters=[{'metodo': LaunchConfiguration('metodo'),
                     'ver': LaunchConfiguration('ver')}],
        condition=IfCondition(LaunchConfiguration('nodo')),
    )
    return LaunchDescription(argumentos + [camara('camara_mano', 'mano'),
                                           camara('camara_cara', 'cara'), nodo])
