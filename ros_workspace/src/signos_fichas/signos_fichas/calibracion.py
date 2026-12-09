"""
Calibración de la cámara de la bandeja con la hoja de 4 ArUco, en vez de un tablero de ajedrez.

Se basa en la práctica 2 (camera_calibration con un tablero), pero el patrón es la hoja
herramientas/aruco/arucos_calibracion_A4.pdf: 4 ArUco de 80 mm (DICT_4X4_50, ids 0-3) en
posiciones conocidas. camera_calibration solo reconoce tableros (ajedrez, círculos o ChArUco),
así que aquí se hace lo mismo que hace por dentro: de cada foto salen las esquinas de los ArUco
(en px) y su posición real en la hoja (en m, en el plano z = 0), y cv2.calibrateCamera calcula la
matriz K y la distorsión D, con k3 fijo a 0 como camera_calibration por defecto. El resultado se
guarda en el mismo YAML que camera_calibration (ost.yaml), así que usb_cam lo publica en
camera_info y CalibracionCamara lo usa para corregir las imágenes.
"""

import cv2
import numpy as np
import yaml

LADO_HOJA_M = 0.08  # lado de cada ArUco, borde negro incluido
CENTROS_HOJA_M = {0: (0.055, 0.075), 1: (0.155, 0.075), 2: (0.055, 0.225), 3: (0.155, 0.225)}
MIN_ARUCO = 3  # ArUco de la hoja que tienen que verse en una foto para usarla
MIN_FOTOS = 10  # fotos válidas mínimas para calibrar
VECES_MEDIANA = 3.0  # una foto con un error de más de 3 veces la mediana se quita...
ERROR_VISTA_MIN_PX = 1.0  # ...salvo que su error no llegue a 1 px
ALPHA_SIN_BORDES = 0.0  # 0: la imagen corregida se recorta sin bordes negros; 1: se conserva toda

# Barras de progreso, como camera_calibration: cada foto es (X, Y, tamaño, inclinación), de 0 a 1
CONTORNO_HOJA_M = np.array([[0.015, 0.035], [0.195, 0.035], [0.195, 0.265], [0.015, 0.265]],
                           np.float32)  # borde exterior de los 4 ArUco en la hoja
RANGOS_PROGRESO = (0.7, 0.7, 0.4, 0.5)  # lo que tiene que variar cada valor para llenar su barra
DIFERENCIA_MIN = 0.2  # una foto se guarda si sus 4 valores se diferencian esto de cada otra
# Error de reproyección máximo para dar la calibración por buena. Con las esquinas de los ArUco y
# la lente de la ELP: 1,5 px a 1080p son ~0,5 mm en la bandeja (~2,7 px/mm), de sobra para el robot
ERROR_MAX_PX = 1.5
QUIETA_PX = 2.0  # una foto solo vale si la hoja se ha movido menos que esto desde la anterior

# Con la OpenCV 4.6 de apt, DetectorParameters() revienta el proceso (segmentation fault)
if not hasattr(cv2.aruco, 'ArucoDetector'):
    raise ImportError(f'Hace falta OpenCV 4.7 o más y hay la {cv2.__version__}: '
                      'pip install --break-system-packages -r requirements.txt')
_parametros = cv2.aruco.DetectorParameters()
_parametros.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
DETECTOR = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                   _parametros)


def esquinas_hoja(id_aruco):
    """Devuelve las 4 esquinas de un ArUco en la hoja (m, z = 0), en el orden de OpenCV."""
    cx, cy = CENTROS_HOJA_M[id_aruco]
    m = LADO_HOJA_M / 2
    return np.array([[cx - m, cy - m, 0], [cx + m, cy - m, 0],
                     [cx + m, cy + m, 0], [cx - m, cy + m, 0]], np.float32)


def puntos_de_imagen(imagen, minimo=MIN_ARUCO):
    """
    Devuelve (puntos de la hoja (N, 3), puntos en la imagen (N, 2)), o None si la foto no vale.

    No vale si se ven menos de `minimo` ArUco de la hoja o si un número sale dos veces (otro ArUco
    con el mismo número a la vista): no se sabría cuál es el de la hoja.
    """
    esquinas, ids, _ = DETECTOR.detectMarkers(cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None
    de_la_hoja = [(int(i), e.reshape(4, 2)) for i, e in zip(ids.flatten(), esquinas)
                  if int(i) in CENTROS_HOJA_M]
    vistos = dict(de_la_hoja)
    if len(vistos) != len(de_la_hoja) or len(vistos) < minimo:
        return None
    orden = sorted(vistos)
    return (np.concatenate([esquinas_hoja(i) for i in orden]),
            np.concatenate([vistos[i] for i in orden]).astype(np.float32))


def calibrar(vistas, tamano, parametros=None):
    """
    Calibra la cámara con las vistas [(puntos de la hoja, puntos en la imagen)].

    tamano es (ancho, alto) de las fotos. Devuelve {matriz (3, 3), distorsion (k1, k2, p1, p2, k3),
    error_px (error de reproyección RMS), errores_px (el de cada vista usada), descartadas (índices
    de las vistas quitadas)}.

    Primero se quitan las vistas con un error muy por encima del resto (fotos movidas o ArUco mal
    detectados). Después, mientras el error pase de ERROR_MAX_PX, se quita la peor y se recalcula,
    pero solo si sin ella quedan MIN_FOTOS y, si se dan los parametros (x, y, tamaño, inclinación)
    de cada vista, las 4 barras siguen llenas: si no, el error bajaría a base de quedarse con las
    fotos fáciles del centro y la calibración fallaría en los bordes.
    """
    if len(vistas) < MIN_FOTOS:
        raise ValueError(f'Hacen falta al menos {MIN_FOTOS} fotos válidas y hay {len(vistas)}')
    usadas = list(range(len(vistas)))
    resultado = _calibrar(vistas, tamano)
    limite = max(ERROR_VISTA_MIN_PX, VECES_MEDIANA * float(np.median(resultado['errores_px'])))
    buenas = [i for i, e in zip(usadas, resultado['errores_px']) if e <= limite]
    if len(buenas) < len(usadas) and _se_puede_usar(buenas, parametros):
        usadas = buenas
        resultado = _calibrar([vistas[i] for i in usadas], tamano)
    while resultado['error_px'] >= ERROR_MAX_PX:
        peor = usadas[int(np.argmax(resultado['errores_px']))]
        sin_la_peor = [i for i in usadas if i != peor]
        if not _se_puede_usar(sin_la_peor, parametros):
            break
        usadas = sin_la_peor
        resultado = _calibrar([vistas[i] for i in usadas], tamano)
    resultado['descartadas'] = [i for i in range(len(vistas)) if i not in usadas]
    return resultado


def _se_puede_usar(indices, parametros):
    """Dice si con esas vistas aún se puede calibrar (MIN_FOTOS y, con parametros, las barras)."""
    if len(indices) < MIN_FOTOS:
        return False
    return parametros is None or listo_para_calibrar([parametros[i] for i in indices])


def _calibrar(vistas, tamano):
    """Calibra con todas las vistas, sin quitar ninguna."""
    hoja = [v[0] for v in vistas]
    imagen = [v[1].reshape(-1, 1, 2) for v in vistas]
    error, matriz, distorsion, rvecs, tvecs = cv2.calibrateCamera(
        hoja, imagen, tamano, None, None, flags=cv2.CALIB_FIX_K3)
    errores = []
    for puntos, px, rvec, tvec in zip(hoja, imagen, rvecs, tvecs):
        proyectados, _ = cv2.projectPoints(puntos, rvec, tvec, matriz, distorsion)
        errores.append(float(np.sqrt(np.mean(np.sum((proyectados - px) ** 2, axis=2)))))
    return {'matriz': matriz, 'distorsion': distorsion.ravel()[:5], 'error_px': float(error),
            'errores_px': errores, 'descartadas': []}


def error_reproyeccion(vista, matriz, distorsion):
    """
    Devuelve el error (px, RMS) de una foto de la hoja con una calibración ya hecha.

    Con K y D fijas, solvePnP busca dónde está la hoja y se vuelven a proyectar sus esquinas: si
    la calibración sigue valiendo, caen donde se han detectado, como al calibrar.
    """
    hoja, imagen = vista
    _, rvec, tvec = cv2.solvePnP(hoja, imagen, matriz, distorsion)
    proyectados, _ = cv2.projectPoints(hoja, rvec, tvec, matriz, distorsion)
    return float(np.sqrt(np.mean(np.sum((proyectados.reshape(-1, 2) - imagen) ** 2, axis=1))))


def calibracion_vale(errores):
    """Dice si la calibración sigue valiendo: el error RMS de las fotos, bajo ERROR_MAX_PX."""
    return bool(errores) and float(np.sqrt(np.mean(np.square(errores)))) < ERROR_MAX_PX


def a_camera_info(matriz, distorsion, tamano, nombre):
    """Devuelve la calibración como el ost.yaml de camera_calibration (lo que lee usb_cam)."""
    ancho, alto = tamano
    corregida, _ = cv2.getOptimalNewCameraMatrix(matriz, distorsion, tamano, ALPHA_SIN_BORDES)

    def tabla(datos, filas, columnas):
        return {'rows': filas, 'cols': columnas,
                'data': [round(float(v), 6) for v in np.ravel(datos)]}

    return {'image_width': int(ancho), 'image_height': int(alto), 'camera_name': nombre,
            'camera_matrix': tabla(matriz, 3, 3),
            'distortion_model': 'plumb_bob',
            'distortion_coefficients': tabla(np.ravel(distorsion)[:5], 1, 5),
            'rectification_matrix': tabla(np.eye(3), 3, 3),
            'projection_matrix': tabla(np.hstack([corregida, np.zeros((3, 1))]), 3, 4)}


def contorno_en_imagen(puntos_hoja, puntos_imagen):
    """Devuelve las 4 esquinas (px) del contorno de los ArUco de la hoja en la foto."""
    homografia, _ = cv2.findHomography(puntos_hoja[:, :2], puntos_imagen)
    return cv2.perspectiveTransform(CONTORNO_HOJA_M.reshape(-1, 1, 2), homografia).reshape(4, 2)


def parametros_vista(contorno, tamano):
    """
    Devuelve (x, y, tamaño, inclinación) de una foto, de 0 a 1, como camera_calibration.

    x e y: dónde está la hoja en la imagen; tamaño: raíz de la parte de la imagen que ocupa;
    inclinación: cuánto se aleja de 90° el ángulo de la esquina de arriba a la derecha.
    """
    ancho, alto = tamano
    area = abs(cv2.contourArea(contorno.astype(np.float32)))
    borde = np.sqrt(area)
    x = float(np.clip((contorno[:, 0].mean() - borde / 2) / (ancho - borde), 0, 1))
    y = float(np.clip((contorno[:, 1].mean() - borde / 2) / (alto - borde), 0, 1))
    a, b = contorno[0] - contorno[1], contorno[2] - contorno[1]
    angulo = np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))
    inclinacion = float(min(1.0, 2 * abs(np.pi / 2 - angulo)))
    return (x, y, float(np.sqrt(area / (ancho * alto))), inclinacion)


def es_nueva(parametros, guardados, minimo=DIFERENCIA_MIN):
    """Dice si una foto es distinta de las guardadas (suma de diferencias de sus 4 valores)."""
    return all(sum(abs(p - g) for p, g in zip(parametros, guardado)) > minimo
               for guardado in guardados)


def progreso(guardados):
    """Devuelve lo llena (0 a 1) que está cada barra: X, Y, tamaño e inclinación."""
    if not guardados:
        return (0.0, 0.0, 0.0, 0.0)
    valores = np.array(guardados)
    return tuple(float(min((valores[:, i].max() - valores[:, i].min()) / rango, 1.0))
                 for i, rango in enumerate(RANGOS_PROGRESO))


def esta_quieta(contorno, anterior, maximo=QUIETA_PX):
    """Dice si la hoja está quieta: sus esquinas se han movido de media menos de `maximo` px."""
    if anterior is None:
        return False
    return float(np.linalg.norm(contorno - anterior, axis=1).mean()) < maximo


def listo_para_calibrar(guardados):
    """Dice si ya se puede calibrar: las 4 barras llenas y al menos MIN_FOTOS fotos."""
    return len(guardados) >= MIN_FOTOS and all(p >= 1.0 for p in progreso(guardados))


class CalibracionCamara:
    """
    Parámetros de la cámara y corrección de su distorsión (la clase de la práctica 2).

    Lee el YAML de camera_calibration (o el de a_camera_info) y prepara los mapas de OpenCV.
    matriz_corregida es la matriz de la imagen ya corregida, la que hay que usar para cualquier
    cálculo sobre ella.
    """

    def __init__(self, tamano_imagen, matriz_camara, coeficientes_distorsion,
                 alpha=ALPHA_SIN_BORDES):
        self.tamano_imagen = tamano_imagen
        self.matriz_camara = matriz_camara
        self.coeficientes_distorsion = coeficientes_distorsion
        self.matriz_corregida, _ = cv2.getOptimalNewCameraMatrix(
            matriz_camara, coeficientes_distorsion, tamano_imagen, alpha, tamano_imagen)
        # Se calculan una vez: después cada imagen solo pasa por cv2.remap, que es rápido
        self._mapa_x, self._mapa_y = cv2.initUndistortRectifyMap(
            matriz_camara, coeficientes_distorsion, None, self.matriz_corregida, tamano_imagen,
            cv2.CV_32FC1)

    @classmethod
    def desde_yaml(cls, ruta, alpha=ALPHA_SIN_BORDES):
        """Crea la calibración a partir del YAML guardado (FileNotFoundError si no existe)."""
        with open(ruta, encoding='utf-8') as f:
            datos = yaml.safe_load(f)

        def matriz(d):
            return np.array(d['data'], np.float64).reshape(d['rows'], d['cols'])

        return cls((int(datos['image_width']), int(datos['image_height'])),
                   matriz(datos['camera_matrix']), matriz(datos['distortion_coefficients']), alpha)

    def corregir(self, imagen):
        """Quita la distorsión de una imagen; ValueError si no es de la resolución calibrada."""
        alto, ancho = imagen.shape[:2]
        if (ancho, alto) != self.tamano_imagen:
            raise ValueError(f'La imagen es de {ancho}x{alto} y la calibración de '
                             f'{self.tamano_imagen[0]}x{self.tamano_imagen[1]}')
        return cv2.remap(imagen, self._mapa_x, self._mapa_y, cv2.INTER_LINEAR)
