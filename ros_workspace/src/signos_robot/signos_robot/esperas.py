"""Esperar a otro nodo sin quedarse colgado para siempre. Sin ROS, para probarlo con pytest.

Si la pinza o MoveIt dejan de funcionar a medias, su respuesta no llega nunca: hay que darse cuenta y decirlo.
"""

from math import inf
import time

RECORDAR_S = 10.0  # Cada cuánto se repite lo que falta
LIMITE_S = 30.0  # MoveIt planifica en 5 s como mucho y lo demás es inmediato
CONTROLADOR = "scaled_joint_trajectory_controller"  # El que usa MoveIt para mover el brazo


class Averia(Exception):
    """Algo no funciona (la pinza, MoveIt...) y reintentarlo no lo arregla: el robot se para y lo mira una persona."""


def esperar_a(listo, que: str, log, limite: float = inf, cada: float = 0.2, recordar: float = RECORDAR_S) -> None:
    """Espera a que listo() sea verdad y va diciendo en `log` qué falta. Pasados `limite` segundos, lanza Averia."""
    inicio = aviso = time.monotonic()
    while not listo():
        ahora = time.monotonic()
        if ahora - inicio > limite:
            raise Averia(f"No aparece {que}")
        if ahora >= aviso:
            log.info(f"Esperando a {que}...")
            aviso = ahora + recordar
        time.sleep(cada)


def controlador_activo(controladores, nombre: str = CONTROLADOR) -> bool:
    """Di si `nombre` está activo en la lista que devuelve /controller_manager/list_controllers.

    El robot lo activa un rato después de que conteste move_group, y lo desactiva con una parada de seguridad.
    """
    return any(c.name == nombre and c.state == "active" for c in controladores)


def respuesta(futuro, sigue_vivo, quien: str, limite: float = LIMITE_S):
    """Espera el resultado de `futuro`. Si quien tiene que darlo ya no está, o tarda demasiado, lanza Averia."""
    fin = time.monotonic() + limite
    while not futuro.done():
        if not sigue_vivo() or time.monotonic() > fin:
            raise Averia(f"{quien} no responde: ¿se ha parado su nodo?")
        time.sleep(0.01)
    return futuro.result()
