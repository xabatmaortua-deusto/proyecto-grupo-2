"""Pruebas de la división train/validación del Random Forest."""

import pytest
import numpy as np

from signos_gestos.dl.dividir import (separar_por_grabacion,
                                      separar_por_persona,
                                      separar_validacion,
                                      comprobar_sin_fugas,
                                      comprobar_personas_distintas)
from signos_gestos.dl.modelo_rf import juntar_grabaciones, nuevo_modelo


def grabacion(letra, persona, ruta):
    return (letra, persona, ruta, None)


def test_separa_todas_las_grabaciones_de_una_persona():
    grabaciones = [
        grabacion("A", "ainhoa", "A/ainhoa_1.npz"),
        grabacion("B", "ainhoa", "B/ainhoa_1.npz"),
        grabacion("A", "ane", "A/ane_1.npz"),
    ]

    validacion, entrenamiento = separar_por_persona(grabaciones, "ainhoa")

    assert [g[2] for g in validacion] == [
        "A/ainhoa_1.npz",
        "B/ainhoa_1.npz",
    ]
    assert [g[2] for g in entrenamiento] == ["A/ane_1.npz"]


def test_persona_inexistente_da_un_error_claro():
    with pytest.raises(ValueError, match="Personas disponibles"):
        separar_por_persona(
            [grabacion("A", "ane", "A/ane_1.npz")],
            "ainhoa",
        )


def test_deja_una_grabacion_de_cada_letra_en_validacion():
    grabaciones = [
        grabacion("A", "ane", "A/ane_1.npz"),
        grabacion("A", "ane", "A/ane_2.npz"),
        grabacion("B", "ainhoa", "B/ainhoa_1.npz"),
        grabacion("B", "ainhoa", "B/ainhoa_2.npz"),
    ]

    validacion, entrenamiento = separar_por_grabacion(grabaciones)

    assert {g[2] for g in validacion} == {
        "A/ane_2.npz",
        "B/ainhoa_2.npz",
    }
    assert {g[2] for g in entrenamiento} == {
        "A/ane_1.npz",
        "B/ainhoa_1.npz",
    }


def test_letra_con_una_grabacion_no_entra_en_validacion():
    grabaciones = [
        grabacion("A", "ane", "A/ane_1.npz"),
        grabacion("B", "ane", "B/ane_1.npz"),
        grabacion("B", "ainhoa", "B/ainhoa_1.npz"),
    ]

    validacion, entrenamiento = separar_por_grabacion(grabaciones)

    assert validacion == [grabaciones[2]]
    assert entrenamiento == [grabaciones[0], grabaciones[1]]


def test_informa_la_forma_de_validacion():
    grabaciones = [grabacion("A", "ane", "A/ane_1.npz")]

    _, _, descripcion = separar_validacion(grabaciones, "ane")

    assert descripcion == "persona ane"


def test_comprobacion_no_acepta_grabacion_repetida():
    repetida = grabacion("A", "ane", "A/ane_1.npz")

    with pytest.raises(ValueError, match="misma grabación"):
        comprobar_sin_fugas([repetida], [repetida])


def test_comprobacion_no_acepta_persona_repetida():
    validacion = [grabacion("A", "ane", "A/ane_1.npz")]
    entrenamiento = [grabacion("B", "ane", "B/ane_1.npz")]

    with pytest.raises(ValueError, match="misma persona"):
        comprobar_personas_distintas(validacion, entrenamiento)


def test_separacion_por_persona_no_tiene_fugas():
    grabaciones = [
        grabacion("A", "ane", "A/ane_1.npz"),
        grabacion("B", "ane", "B/ane_1.npz"),
        grabacion("A", "ainhoa", "A/ainhoa_1.npz"),
        grabacion("B", "ainhoa", "B/ainhoa_1.npz"),
    ]

    validacion, entrenamiento = separar_por_persona(grabaciones, "ane")

    assert comprobar_sin_fugas(validacion, entrenamiento)


def test_juntar_grabaciones_asigna_todas_las_ventanas():
    grabaciones = [
        grabacion("A", "ane", "A/ane_1.npz"),
        grabacion("B", "ainhoa", "B/ainhoa_1.npz"),
    ]
    grabaciones[0] = (*grabaciones[0][:3], np.zeros((2, 4), dtype=np.float32))
    grabaciones[1] = (*grabaciones[1][:3], np.ones((3, 4), dtype=np.float32))

    caracteristicas, etiquetas = juntar_grabaciones(grabaciones)

    assert caracteristicas.shape == (5, 4)
    assert set(etiquetas) == {"A", "B"}
    assert list(etiquetas).count("A") == 2
    assert list(etiquetas).count("B") == 3


def test_modelo_rf_entrena_y_clasifica_datos_sinteticos():
    grabaciones = [
        ("A", "ane", "A/ane_1.npz", np.full((20, 4), -1.0)),
        ("B", "ane", "B/ane_1.npz", np.full((20, 4), 1.0)),
    ]
    caracteristicas, etiquetas = juntar_grabaciones(grabaciones)
    modelo = nuevo_modelo().fit(caracteristicas, etiquetas)

    predicciones = modelo.predict([
        np.full(4, -1.0),
        np.full(4, 1.0),
    ])

    assert predicciones.tolist() == ["A", "B"]


def test_juntar_grabaciones_rechaza_lista_vacia():
    with pytest.raises(ValueError, match="No hay grabaciones"):
        juntar_grabaciones([])
