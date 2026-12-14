"""herramientas/puntos_videos.py: el .npz se llama como el vídeo y tiene los campos de siempre."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip('mediapipe')     # letras_comun lo importa
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'herramientas'))
from puntos_videos import CARPETA_DATOS, VENTANA, guardar_npz, ruta_npz  # noqa: E402


def test_ruta_npz_mismo_nombre_que_el_video():
    ruta = ruta_npz(os.path.join('datos', 'videos', 'A', 'ane_20261214-160000.mp4'))
    assert ruta == os.path.join(CARPETA_DATOS, 'A', 'ane_20261214-160000.npz')


def test_guardar_npz_con_mano_y_sin_mano(tmp_path):
    video = str(tmp_path / 'videos' / 'nada' / 'ane_20261214-160000.mp4')
    mano = np.zeros((21, 3), np.float32)
    poca = [mano] * (VENTANA - 1)
    assert not guardar_npz(str(tmp_path / 'poca.npz'), video, poca, ['Right'], 30)

    ruta = str(tmp_path / 'bien.npz')
    assert guardar_npz(ruta, video, [mano] * VENTANA + [None], ['Right', 'Left', 'Right'], 30)
    d = np.load(ruta)
    assert d['puntos'].shape == (VENTANA + 1, 21, 3) and np.isnan(d['puntos'][-1]).all()
    assert str(d['letra']) == 'nada' and str(d['persona']) == 'ane' and str(d['lado']) == 'Right'
