"""Tests de calibracion.py con fotos sintéticas de la hoja de 4 ArUco y una cámara conocida."""

import json
import os

import cv2
import numpy as np
import pytest
from signos_fichas.calibracion import (a_camera_info, calibracion_vale,
                                       CalibracionCamara, calibrar, CENTROS_HOJA_M,
                                       contorno_en_imagen, ERROR_MAX_PX, error_reproyeccion,
                                       es_nueva, esquinas_hoja, esta_quieta, LADO_HOJA_M,
                                       listo_para_calibrar, parametros_vista, progreso,
                                       puntos_de_imagen)
import yaml

TAMANO = (640, 480)
# La HD USB Camera a 640 x 480, calibrada con camera_calibration en la práctica 2
K_REAL = np.array([[618.6, 0.0, 324.6], [0.0, 618.9, 231.4], [0.0, 0.0, 1.0]])
D_REAL = np.array([-0.46, 0.26, 0.0, 0.0, 0.0])
PX_MM = 4  # resolución de la hoja dibujada
HOJA_JSON = os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'herramientas',
                         'aruco', 'arucos_calibracion_A4.json')


def hoja_a4():
    """Dibuja la hoja A4 de calibración (blanca, con los 4 ArUco) a PX_MM píxeles por mm."""
    hoja = np.full((297 * PX_MM, 210 * PX_MM), 255, np.uint8)
    diccionario = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    lado = round(LADO_HOJA_M * 1000 * PX_MM)
    for id_aruco, (cx, cy) in CENTROS_HOJA_M.items():
        x0, y0 = round((cx * 1000 - 40) * PX_MM), round((cy * 1000 - 40) * PX_MM)
        marcador = cv2.aruco.generateImageMarker(diccionario, id_aruco, lado)
        hoja[y0:y0 + lado, x0:x0 + lado] = marcador
    return hoja


def foto(hoja, rvec, tvec, k=K_REAL, d=D_REAL):
    """Foto de la hoja con la cámara (k, d) y la hoja en la pose (rvec, tvec), en metros."""
    ancho, alto = TAMANO
    pixeles = np.stack(np.meshgrid(np.arange(ancho), np.arange(alto)), -1).reshape(-1, 1, 2)
    criterio = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 50, 1e-9)
    normal = cv2.undistortPointsIter(pixeles.astype(np.float32), k, d, None, None, criterio)
    rayos = np.hstack([normal.reshape(-1, 2), np.ones((ancho * alto, 1))])
    giro, _ = cv2.Rodrigues(rvec)
    tvec = np.ravel(tvec)
    distancia = (giro[:, 2] @ tvec) / (rayos @ giro[:, 2])  # corte de cada rayo con la hoja
    en_hoja = (rayos * distancia[:, None] - tvec) @ giro  # en m, en el plano de la hoja
    mapa = (en_hoja[:, :2] * 1000 * PX_MM).astype(np.float32).reshape(alto, ancho, 2)
    imagen = cv2.remap(hoja, mapa[..., 0], mapa[..., 1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=90)
    return cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR)


def fotos_variadas(n=18, semilla=0):
    """Fotos de la hoja en posiciones, giros y distancias variadas, por toda la imagen."""
    rng = np.random.default_rng(semilla)
    hoja = hoja_a4()
    fotos = []
    while len(fotos) < n:
        rvec = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5),
                         rng.uniform(-np.pi, np.pi)])
        z = rng.uniform(0.40, 0.65)
        # El centro de la hoja va a un punto al azar de la imagen, también cerca de las esquinas
        u, v = rng.uniform(0.15, 0.85) * TAMANO[0], rng.uniform(0.15, 0.85) * TAMANO[1]
        centro = np.array([(u - K_REAL[0, 2]) / K_REAL[0, 0] * z,
                           (v - K_REAL[1, 2]) / K_REAL[1, 1] * z, z])
        giro, _ = cv2.Rodrigues(rvec)
        tvec = centro - giro @ np.array([0.105, 0.1485, 0.0])
        imagen = foto(hoja, rvec, tvec)
        if puntos_de_imagen(imagen) is not None:
            fotos.append(imagen)
    return fotos


@pytest.fixture(scope='module')
def vistas():
    return [puntos_de_imagen(f) for f in fotos_variadas()]


def test_esquinas_hoja_como_el_json_de_la_hoja():
    if not os.path.exists(HOJA_JSON):
        pytest.skip('herramientas/aruco no está (en el contenedor solo se monta ros_workspace)')
    with open(HOJA_JSON, encoding='utf-8') as f:
        hoja = json.load(f)
    assert hoja['marker_size_m'] == LADO_HOJA_M
    for id_aruco, marcador in hoja['markers'].items():
        esperado = np.array(marcador['corners_m'])
        assert np.allclose(esquinas_hoja(int(id_aruco))[:, :2], esperado)
        assert np.allclose(esquinas_hoja(int(id_aruco))[:, 2], 0.0)


def test_puntos_de_imagen_de_una_foto():
    imagen = foto(hoja_a4(), np.array([0.2, -0.1, 0.3]), np.array([-0.10, -0.15, 0.5]))
    hoja, imagen_px = puntos_de_imagen(imagen)
    assert hoja.shape == (16, 3) and imagen_px.shape == (16, 2)
    # Cada esquina de la hoja, proyectada con la cámara real, cae donde se ha detectado
    proyectadas, _ = cv2.projectPoints(hoja, np.array([0.2, -0.1, 0.3]),
                                       np.array([-0.10, -0.15, 0.5]), K_REAL, D_REAL)
    assert np.abs(proyectadas.reshape(-1, 2) - imagen_px).max() < 1.0


def test_sin_suficientes_aruco_no_vale():
    imagen = foto(hoja_a4(), np.array([0.2, -0.1, 0.3]), np.array([-0.10, -0.15, 0.5]))
    tapada = imagen.copy()
    tapada[:, :420] = 90  # se tapan los ArUco de la mitad izquierda de la foto
    assert puntos_de_imagen(imagen, minimo=4) is not None
    assert puntos_de_imagen(tapada) is None


def test_otro_aruco_con_el_mismo_numero_invalida_la_foto():
    # El 30-11 un ArUco 1 suelto en la mesa estropeó la calibración: esas fotos no se usan
    imagen = foto(hoja_a4(), np.array([0.1, 0.1, 0.2]), np.array([-0.08, -0.10, 0.55]))
    marcador = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_4X4_50), 1, 60)
    imagen[10:90, 10:90] = 255
    imagen[20:80, 20:80] = marcador[:, :, None]
    assert puntos_de_imagen(imagen) is None


def test_calibrar_recupera_la_camara(vistas):
    calibracion = calibrar(vistas, TAMANO)
    k = calibracion['matriz']
    assert abs(k[0, 0] - K_REAL[0, 0]) / K_REAL[0, 0] < 0.02
    assert abs(k[1, 1] - K_REAL[1, 1]) / K_REAL[1, 1] < 0.02
    assert abs(k[0, 2] - K_REAL[0, 2]) < 8 and abs(k[1, 2] - K_REAL[1, 2]) < 8
    assert abs(calibracion['distorsion'][0] - D_REAL[0]) < 0.05
    assert calibracion['distorsion'][4] == 0.0  # k3 fijo a 0, como camera_calibration
    assert calibracion['error_px'] < 0.5
    assert len(calibracion['errores_px']) + len(calibracion['descartadas']) == len(vistas)


def test_calibrar_quita_la_foto_mala(vistas):
    # Una foto con las esquinas mal (por ejemplo, movida) se quita y no estropea la calibración
    mala = (vistas[0][0], vistas[0][1] + np.random.default_rng(1).normal(0, 6, vistas[0][1].shape)
            .astype(np.float32))
    calibracion = calibrar(vistas + [mala], TAMANO)
    assert len(vistas) in calibracion['descartadas']
    assert abs(calibracion['matriz'][0, 0] - K_REAL[0, 0]) / K_REAL[0, 0] < 0.02


def test_calibrar_quita_las_peores_hasta_bajar_de_1_px(vistas):
    # Tres fotos con las esquinas algo imprecisas suben el error por encima del límite: se quitan
    rng = np.random.default_rng(2)
    malas = [(h, (p + rng.normal(0, 2.5, p.shape)).astype(np.float32)) for h, p in vistas[:3]]
    todas = vistas + malas
    assert calibrar(todas[:len(vistas)] + malas, TAMANO)['error_px'] < ERROR_MAX_PX
    resultado = calibrar(todas, TAMANO)
    assert set(range(len(vistas), len(todas))) <= set(resultado['descartadas'])


def test_calibrar_no_quita_fotos_si_se_vacia_una_barra(vistas):
    # Si cada foto es la única de su barra, quitarla vaciaría la barra: no se quita ninguna
    rng = np.random.default_rng(2)
    ruidosas = [(h, (p + rng.normal(0, 2.5, p.shape)).astype(np.float32)) for h, p in vistas]
    parametros = [(i / (len(vistas) - 1), i / (len(vistas) - 1), 0.4 * i / (len(vistas) - 1),
                   0.5 * i / (len(vistas) - 1)) for i in range(len(vistas))]
    resultado = calibrar(ruidosas, TAMANO, parametros)
    assert resultado['error_px'] >= ERROR_MAX_PX
    assert listo_para_calibrar([p for i, p in enumerate(parametros)
                                if i not in resultado['descartadas']])


def test_calibrar_pide_suficientes_fotos(vistas):
    with pytest.raises(ValueError):
        calibrar(vistas[:3], TAMANO)


def test_yaml_como_camera_calibration_y_corregir(vistas, tmp_path):
    calibracion = calibrar(vistas, TAMANO)
    ruta = tmp_path / 'camara_bandeja.yaml'
    with open(ruta, 'w', encoding='utf-8') as f:
        yaml.safe_dump(a_camera_info(calibracion['matriz'], calibracion['distorsion'], TAMANO,
                                     'camara_bandeja'), f, sort_keys=False)
    with open(ruta, encoding='utf-8') as f:
        datos = yaml.safe_load(f)
    # Los mismos campos que el ost.yaml de camera_calibration, que lee usb_cam
    assert list(datos) == ['image_width', 'image_height', 'camera_name', 'camera_matrix',
                           'distortion_model', 'distortion_coefficients',
                           'rectification_matrix', 'projection_matrix']
    assert datos['distortion_model'] == 'plumb_bob'
    corrector = CalibracionCamara.desde_yaml(ruta)
    assert np.allclose(corrector.matriz_camara, calibracion['matriz'])
    # Corregida, una línea recta de la hoja vuelve a salir recta: los puntos de un lado de la hoja,
    # que en la foto salen curvados, quedan alineados en la imagen corregida
    rvec, tvec = np.array([0.0, 0.0, 0.0]), np.array([-0.105, -0.1485, 0.30])
    lado = np.array([[x, 0.0, 0.0] for x in np.linspace(0.0, 0.21, 9)])  # borde de arriba
    curvados, _ = cv2.projectPoints(lado, rvec, tvec, K_REAL, D_REAL)
    rectos = cv2.undistortPoints(curvados, corrector.matriz_camara,
                                 corrector.coeficientes_distorsion,
                                 P=corrector.matriz_corregida).reshape(-1, 2)
    assert np.ptp(curvados.reshape(-1, 2)[:, 1]) > 5  # en la foto se curva más de 5 px
    assert np.ptp(rectos[:, 1]) < 1.0
    assert corrector.corregir(np.zeros((TAMANO[1], TAMANO[0], 3), np.uint8)).shape == (480, 640, 3)
    with pytest.raises(ValueError):
        corrector.corregir(np.zeros((1080, 1920, 3), np.uint8))


def test_parametros_de_una_foto_de_frente_y_otra_inclinada():
    hoja = hoja_a4()
    # De frente y centrada: en el centro de la imagen y sin inclinación
    frente = puntos_de_imagen(foto(hoja, np.zeros(3), np.array([-0.105, -0.15, 0.55])))
    x, y, tamano, inclinacion = parametros_vista(contorno_en_imagen(*frente), TAMANO)
    assert abs(x - 0.5) < 0.1 and abs(y - 0.5) < 0.1
    assert 0.2 < tamano < 0.8 and inclinacion < 0.1
    # Inclinada 35°: la esquina ya no es recta
    giro = np.array([0.0, np.radians(35), 0.0])
    inclinada = puntos_de_imagen(foto(hoja, giro, np.array([-0.09, -0.15, 0.55])))
    assert parametros_vista(contorno_en_imagen(*inclinada), TAMANO)[3] > 0.2


def test_es_nueva():
    assert es_nueva((0.5, 0.5, 0.5, 0.0), [])
    assert not es_nueva((0.52, 0.5, 0.5, 0.0), [(0.5, 0.5, 0.5, 0.0)])  # casi la misma foto
    assert es_nueva((0.9, 0.5, 0.5, 0.0), [(0.5, 0.5, 0.5, 0.0)])


def test_barras_llenas_solo_con_fotos_variadas():
    # La hoja casi quieta en el centro, como en la primera calibración del 30-11: no vale
    quieta = [(0.5 + 0.01 * i, 0.5, 0.6, 0.05) for i in range(30)]
    assert max(progreso(quieta)) < 0.5 and not listo_para_calibrar(quieta)
    # Por toda la imagen, cerca y lejos e inclinada: las 4 barras llenas
    variadas = [(x, y, t, s) for x in (0.1, 0.9) for y in (0.1, 0.9) for t in (0.3, 0.75)
                for s in (0.0, 0.6)]
    assert progreso(variadas) == (1.0, 1.0, 1.0, 1.0) and listo_para_calibrar(variadas)
    assert not listo_para_calibrar(variadas[:5])  # pocas fotos


def test_esta_quieta():
    contorno = np.array([[100, 100], [400, 100], [400, 500], [100, 500]], np.float32)
    assert not esta_quieta(contorno, None)  # la primera imagen no se sabe
    assert esta_quieta(contorno + 0.8, contorno)  # el pulso al sujetar la hoja
    assert not esta_quieta(contorno + 10, contorno)  # moviéndola


def test_comprobar_la_calibracion_guardada_con_la_misma_camara(vistas):
    # La cámara no ha cambiado: el error con la calibración guardada es como al calibrar
    errores = [error_reproyeccion(v, K_REAL, D_REAL) for v in vistas[:6]]
    assert max(errores) < 0.6
    assert calibracion_vale(errores)


def test_comprobar_la_calibracion_si_la_lente_ha_cambiado(vistas):
    # Otra lente u otro enfoque: la distorsión guardada ya no corresponde a la de la cámara.
    # Se nota sobre todo con la hoja cerca de los bordes, por eso se piden varias posiciones
    errores = [error_reproyeccion(v, K_REAL, np.zeros(5)) for v in vistas[:6]]
    assert max(errores) > ERROR_MAX_PX
    assert not calibracion_vale(errores)


def test_comprobar_la_calibracion_sin_fotos():
    assert not calibracion_vale([])
