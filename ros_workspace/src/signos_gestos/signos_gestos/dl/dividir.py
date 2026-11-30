"""Selecciona los conjuntos de entrenamiento y validación sin mezclar grabaciones."""
from collections import Counter


def separar_por_persona(grabaciones, persona):
    """Separa todas las grabaciones de `persona` como validación."""
    personas = {grabacion[1] for grabacion in grabaciones}
    if persona not in personas:
        disponibles = ", ".join(sorted(personas))
        raise ValueError(
            f"No hay grabaciones de {persona!r}. Personas disponibles: {disponibles}"
        )
    validacion = [grabacion for grabacion in grabaciones if grabacion[1] == persona]
    entrenamiento = [grabacion for grabacion in grabaciones if grabacion[1] != persona]
    return validacion, entrenamiento


def separar_por_grabacion(grabaciones):
    """Deja una grabación completa por letra como validación."""
    por_letra = Counter(grabacion[0] for grabacion in grabaciones)
    ultima = {
        letra: grabacion[2]
        for grabacion in grabaciones
        if por_letra[grabacion[0]] >= 2
        for letra in [grabacion[0]]
    }
    validacion = [
        grabacion
        for grabacion in grabaciones
        if ultima.get(grabacion[0]) == grabacion[2]
    ]
    entrenamiento = [
        grabacion
        for grabacion in grabaciones
        if ultima.get(grabacion[0]) != grabacion[2]
    ]
    return validacion, entrenamiento


def separar_validacion(grabaciones, persona=None):
    """Devuelve validación, entrenamiento y una descripción del criterio usado."""
    if persona:
        validacion, entrenamiento = separar_por_persona(grabaciones, persona)
        comprobar_sin_fugas(validacion, entrenamiento)
        comprobar_personas_distintas(validacion, entrenamiento)
        return validacion, entrenamiento, f"persona {persona}"
    validacion, entrenamiento = separar_por_grabacion(grabaciones)
    comprobar_sin_fugas(validacion, entrenamiento)
    return validacion, entrenamiento, "una grabación de cada letra"


def comprobar_sin_fugas(validacion, entrenamiento):
    """Comprueba que ninguna grabación aparezca en los dos conjuntos."""
    rutas_validacion = {grabacion[2] for grabacion in validacion}
    rutas_entrenamiento = {grabacion[2] for grabacion in entrenamiento}
    repetidas = rutas_validacion & rutas_entrenamiento
    if repetidas:
        rutas = ", ".join(sorted(repetidas))
        raise ValueError(f"La misma grabación aparece en ambos conjuntos: {rutas}")
    return True


def comprobar_personas_distintas(validacion, entrenamiento):
    """Comprueba que ninguna persona aparezca en los dos conjuntos."""
    personas_validacion = {grabacion[1] for grabacion in validacion}
    personas_entrenamiento = {grabacion[1] for grabacion in entrenamiento}
    comunes = personas_validacion & personas_entrenamiento
    if comunes:
        personas = ", ".join(sorted(comunes))
        raise ValueError(f"La misma persona aparece en ambos conjuntos: {personas}")
    return True
