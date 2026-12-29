"""
Sistema completo (R2): robot 205 (simulado o real), nodos de gestos y fichas, y orquestador.

    ros2 launch signos_bringup sistema.launch.py palabra:=BOLA        # la palabra llega sola
    ros2 launch signos_bringup sistema.launch.py                      # y en otra terminal:
    ros2 run signos_bringup gestos_falsos                             # deletrear por teclado
    ros2 launch signos_bringup sistema.launch.py gestos:=clasico      # gestos reales
    ros2 launch signos_bringup sistema.launch.py palabra:=BOLA launch_rviz:=false
    ros2 launch signos_bringup sistema.launch.py simulacion:=false palabra:=BO  # robot real

- simulacion:=false lanza el robot real (robot_205, desde la red del laboratorio) en lugar del
  simulado, y el orquestador comprueba el agarre y no pone fichas falsas en la escena. Antes de
  moverlo, la lista de seguridad de docs/ROBOT_REAL.md.
- gestos:=falso|clasico|dl y fichas:=falso|clasico|dl eligen cada nodo de visión. Con falso se
  lanzan los nodos falsos de este paquete; con clasico o dl, el nodo real con metodo:=clasico|dl.
- palabra solo se usa con gestos:=falso.
- Con fichas:=clasico|dl, la cámara de la bandeja se lanza antes, en otra terminal:
  ros2 launch signos_bringup camara_bandeja.launch.py fps:=10.0 visor:=false

Parte de simulacion.launch.py (robot y nodos falsos) y añade el orquestador, que crea la escena
de MoveIt, espera a la palabra terminada y la coloca ficha a ficha. Todos leen el mismo mesa.yaml.
"""

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            LogInfo, RegisterEventHandler, TimerAction)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (AndSubstitution, EqualsSubstitution, LaunchConfiguration,
                                  NotEqualsSubstitution, PathJoinSubstitution)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

METODOS = ['falso', 'clasico', 'dl']


def al_pararse(evento, contexto):
    """
    Avisa de que un nodo se ha parado solo. A la pinza, además, la vuelve a lanzar.

    rg2_driver se para con cualquier fallo de red y sin él no se puede ni coger ni soltar. El
    orquestador lo espera y repite la orden que estaba a medias.
    """
    if contexto.is_shutdown or evento.returncode == 0:
        return None
    nombre = evento.process_name
    acciones = [LogInfo(msg=f'¡ATENCIÓN! Se ha parado {nombre} (código {evento.returncode}): '
                            'el motivo está justo encima')]
    if 'rg2_control_node' in nombre:
        acciones.append(TimerAction(period=2.0, actions=[
            LogInfo(msg='Vuelvo a lanzar la pinza'),
            ExecuteProcess(cmd=evento.cmd, output='screen')]))
    return acciones


def generate_launch_description():
    palabra = LaunchConfiguration('palabra')
    simulacion = LaunchConfiguration('simulacion')
    gestos = LaunchConfiguration('gestos')
    fichas = LaunchConfiguration('fichas')
    config = PathJoinSubstitution([FindPackageShare('signos_bringup'), 'config', 'mesa.yaml'])

    def robot(fichero, condicion):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare('launcher_robots_lab_robotica'), 'launch', fichero])),
            launch_arguments={'launch_rviz': LaunchConfiguration('launch_rviz')}.items(),
            condition=condicion,
        )

    robot_simulado = robot('sim_205.launch.py', IfCondition(simulacion))
    robot_real = robot('robot_205.launch.py', UnlessCondition(simulacion))
    fichas_falsas = Node(
        package='signos_bringup', executable='fichas_falsas', output='screen',
        parameters=[{'config': config}],
        condition=IfCondition(EqualsSubstitution(fichas, 'falso')),
    )
    fichas_reales = Node(
        package='signos_fichas', executable='nodo_fichas', output='screen',
        parameters=[{'metodo': fichas}],
        condition=IfCondition(NotEqualsSubstitution(fichas, 'falso')),
    )
    gestos_falsos = Node(
        package='signos_bringup', executable='gestos_falsos', output='screen',
        parameters=[{'palabra': palabra}],
        condition=IfCondition(AndSubstitution(EqualsSubstitution(gestos, 'falso'),
                                              NotEqualsSubstitution(palabra, ''))),
    )
    gestos_reales = Node(
        package='signos_gestos', executable='nodo_gestos', output='screen',
        parameters=[{'metodo': gestos}],
        condition=IfCondition(NotEqualsSubstitution(gestos, 'falso')),
    )
    orquestador = Node(
        package='signos_robot', executable='orquestador', output='screen',
        parameters=[{'config': config,
                     'simulacion': ParameterValue(simulacion, value_type=bool)}],
    )
    return LaunchDescription([
        DeclareLaunchArgument('simulacion', default_value='true', choices=['true', 'false'],
                              description='true: robot simulado; false: robot 205 real'),
        DeclareLaunchArgument('gestos', default_value='falso', choices=METODOS,
                              description='Nodo de gestos: falso, clasico o dl'),
        DeclareLaunchArgument('fichas', default_value='falso', choices=METODOS,
                              description='Nodo de fichas: falso, clasico o dl'),
        DeclareLaunchArgument('palabra', default_value='',
                              description='Con gestos:=falso, palabra que llega sola, una letra '
                                          'cada 2 s. Vacía: deletrear con ros2 run '
                                          'signos_bringup gestos_falsos'),
        DeclareLaunchArgument('launch_rviz', default_value='true', description='¿Lanzar RViz?'),
        RegisterEventHandler(OnProcessExit(on_exit=al_pararse)),
        robot_simulado, robot_real,
        fichas_falsas, fichas_reales, gestos_falsos, gestos_reales,
        orquestador,
    ])
