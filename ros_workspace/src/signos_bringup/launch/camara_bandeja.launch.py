"""
Cámara cenital de la bandeja: usb_cam y, si se pide, rqt_image_view (como en la práctica 2).

    ros2 launch signos_bringup camara_bandeja.launch.py
    ros2 launch signos_bringup camara_bandeja.launch.py dispositivo:=/dev/video2 visor:=false

Publica /camara_bandeja/image_raw y, si ya está calibrada, /camara_bandeja/camera_info con
config/camara_bandeja.yaml (lo escribe ros2 run signos_fichas calibrar_camara). La calibración
vale para una resolución: si se cambian ancho y alto, hay que volver a calibrar.
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Se lee del código fuente (montado en el contenedor): después de calibrar no hace falta compilar
CALIBRACION = os.path.expanduser('~/ros_workspace/src/signos_bringup/config/camara_bandeja.yaml')


def generate_launch_description():
    argumentos = [
        DeclareLaunchArgument('dispositivo', default_value='/dev/video0',
                              description='Dispositivo de vídeo de la cámara'),
        # MJPEG llega comprimido: con la cámara pasada a WSL por usbipd, yuyv no cabe en el
        # ancho de banda y las imágenes llegan incompletas
        DeclareLaunchArgument('formato_pixel', default_value='mjpeg2rgb',
                              description='Formato de la cámara: mjpeg2rgb, yuyv...'),
        DeclareLaunchArgument('ancho', default_value='1920', description='Ancho [px]'),
        DeclareLaunchArgument('alto', default_value='1080', description='Alto [px]'),
        DeclareLaunchArgument('fps', default_value='30.0', description='Imágenes por segundo'),
        DeclareLaunchArgument('visor', default_value='true',
                              description="'false' para no abrir rqt_image_view"),
    ]
    camara = Node(
        package='usb_cam', executable='usb_cam_node_exe', name='usb_cam',
        namespace='camara_bandeja', output='screen',
        # Se para si la cámara deja de responder unos segundos (cable, usbipd...): se relanza
        respawn=True, respawn_delay=2.0,
        parameters=[{
            'video_device': LaunchConfiguration('dispositivo'),
            'pixel_format': LaunchConfiguration('formato_pixel'),
            'image_width': LaunchConfiguration('ancho'),
            'image_height': LaunchConfiguration('alto'),
            'framerate': LaunchConfiguration('fps'),
            'io_method': 'mmap',
            'camera_name': 'camara_bandeja',
            'camera_frame_id': 'camara_bandeja',
            'camera_info_url': f'file://{CALIBRACION}',
        }],
    )
    visor = Node(
        package='rqt_image_view', executable='rqt_image_view', name='visor_bandeja',
        output='screen', arguments=['/camara_bandeja/image_raw'],
        condition=IfCondition(LaunchConfiguration('visor')),
    )
    return LaunchDescription(argumentos + [camara, visor])
