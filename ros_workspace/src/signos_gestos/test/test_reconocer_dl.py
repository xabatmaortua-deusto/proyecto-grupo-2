"""Tests de signos_gestos/dl/reconocer.py · Responsable: Keltse.

No necesitan el modelo entrenado (no va a git): se guarda uno con pesos al azar en una carpeta
temporal, con el mismo formato que entrenar.ipynb. El test con una imagen necesita además el
modelo de MediaPipe (hand_landmarker.task); si no está, se salta.

Se ejecuta desde la carpeta signos_gestos/ con:  python -m pytest test/test_reconocer_dl.py
"""
import os

import numpy as np
import pytest
import torch
import torch.nn as nn
from torchvision import models

from signos_gestos.dl.reconocer import RAIZ, ReconocedorDL, cargar_red, decidir

CLASES = ['A', 'B', 'L', 'O', 'V', 'W', 'nada']


def test_decidir_da_la_clase_mas_probable():
    p = torch.tensor([0.05, 0.05, 0.7, 0.05, 0.05, 0.05, 0.05])
    assert decidir(p, CLASES, umbral=0.6) == 'L'


def test_decidir_da_interrogacion_si_no_esta_segura():
    p = torch.tensor([0.05, 0.05, 0.5, 0.25, 0.05, 0.05, 0.05])
    assert decidir(p, CLASES, umbral=0.6) == '?'


def test_decidir_nada_es_interrogacion():
    p = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    assert decidir(p, CLASES, umbral=0.6) == '?'


@pytest.fixture
def modelo_falso(tmp_path):
    """Un modelo con el formato de entrenar.ipynb, pero con pesos al azar."""
    red = models.resnet18(weights=None)
    red.fc = nn.Linear(red.fc.in_features, len(CLASES))
    ruta = tmp_path / 'modelo_resnet.pt'
    torch.save({'pesos': red.state_dict(), 'clases': CLASES, 'umbral': 0.6,
                'media': [0.485, 0.456, 0.406], 'desv': [0.229, 0.224, 0.225],
                'tam_recorte': 224, 'margen_recorte': 0.25}, ruta)
    return str(ruta)


def test_cargar_red_recupera_clases_y_umbral(modelo_falso):
    red, datos = cargar_red(modelo_falso)
    assert red.fc.out_features == len(CLASES)
    assert datos['clases'] == CLASES and datos['umbral'] == 0.6


def test_sin_modelo_avisa_de_donde_sacarlo(tmp_path):
    with pytest.raises(FileNotFoundError, match='entrenar.ipynb'):
        cargar_red(str(tmp_path / 'no_existe.pt'))


@pytest.mark.skipif(not os.path.exists(os.path.join(RAIZ, 'hand_landmarker.task')),
                    reason='falta el modelo de MediaPipe (hand_landmarker.task)')
def test_imagen_sin_mano_da_interrogacion(modelo_falso):
    rec = ReconocedorDL(modelo_falso)
    try:
        assert rec.reconocer(np.full((480, 640, 3), 255, dtype=np.uint8)) == '?'
        assert rec.reconocer(None) == '?'
    finally:
        rec.cerrar()
