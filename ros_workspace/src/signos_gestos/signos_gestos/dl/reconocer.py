"""Reconocimiento de letras con la ResNet18 (vía deep learning). Tarea F4.2 · Responsable: Keltse.

Qué hace
--------
Ofrece la función común a las dos vías:

    reconocer(frame_bgr) -> str      'A', 'B', 'L', 'O', 'V', 'W' o '?'

Por dentro, en cada fotograma:
    1. MediaPipe encuentra la mano (21 puntos). Sin mano → '?'.
    2. Se recorta la mano con letras_comun.recorte_mano(), con el mismo tamaño y margen con los
       que se entrenó (van guardados en el modelo): la red tiene que ver lo mismo que en el
       entrenamiento.
    3. La ResNet18 entrenada en herramientas/entrenar.ipynb da una probabilidad por clase.
    4. Si la más alta no llega al umbral (también guardado en el modelo), o la clase es «nada»,
       devuelve '?': para el robot es mejor no decir nada que coger una ficha equivocada.

El modelo (modelo_resnet.pt) no va a git: se baja del Drive a la carpeta signos_gestos/.

Uso
---
    from signos_gestos.dl.reconocer import reconocer        # un reconocedor compartido
    letra = reconocer(frame_bgr)

    from signos_gestos.dl.reconocer import ReconocedorDL    # uno nuevo (p. ej. uno por vídeo)
    rec = ReconocedorDL('ruta/al/modelo_resnet.pt')
    letra = rec.reconocer(frame_bgr)

Pruebas: test/test_reconocer_dl.py.
"""
import os
import sys
import time

import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELO = os.path.join(RAIZ, 'modelo_resnet.pt')
NADA = '?'
CLASE_NADA = 'nada'      # clase «mano sin letra» del entrenamiento, si se grabó


def _mano():
    """Detector de MediaPipe y recorte de la mano, de letras_comun.py.

    PROVISIONAL: letras_comun.py sigue en la raíz de signos_gestos/. Cuando se mueva a
    signos_gestos/dl/mano.py (F5.5) se importa del paquete y esta función sobra.
    No se copia aquí a propósito: el recorte tiene que ser EL MISMO que en el entrenamiento.
    """
    if RAIZ not in sys.path:
        sys.path.insert(0, RAIZ)
    import letras_comun
    return letras_comun


def decidir(probabilidades, clases, umbral):
    """Letra a partir de las probabilidades de la red: '?' si no está segura o si es «nada»."""
    k = int(probabilidades.argmax())
    if float(probabilidades[k]) < umbral or clases[k] == CLASE_NADA:
        return NADA
    return clases[k]


def cargar_red(ruta):
    """ResNet18 con la cabeza de nuestras clases y los datos guardados por entrenar.ipynb."""
    if not os.path.exists(ruta):
        raise FileNotFoundError(f'No existe {ruta}: bájalo del Drive o entrena con '
                                'herramientas/entrenar.ipynb')
    datos = torch.load(ruta, map_location='cpu')
    red = models.resnet18(weights=None)      # los pesos vienen del fichero: no se baja nada
    red.fc = nn.Linear(red.fc.in_features, len(datos['clases']))
    red.load_state_dict(datos['pesos'])
    return red.eval(), datos


class ReconocedorDL:
    """Guarda la red y el detector de MediaPipe (en modo vídeo sigue la mano entre fotogramas)."""

    def __init__(self, ruta_modelo=MODELO, umbral=None):
        self.red, datos = cargar_red(ruta_modelo)
        self.clases = datos['clases']
        self.umbral = datos['umbral'] if umbral is None else umbral
        self.tam, self.margen = datos['tam_recorte'], datos['margen_recorte']
        # igual que tf_eval de entrenar.ipynb
        self.transformar = transforms.Compose([
            transforms.Resize((self.tam, self.tam)), transforms.ToTensor(),
            transforms.Normalize(datos['media'], datos['desv'])])
        self.mano = _mano()
        self.detector = self.mano.crear_detector()
        self.t_ultimo = -1
        self.confianza = 0.0     # del último fotograma, para diagnóstico

    def reconocer(self, frame_bgr):
        """Recibe un fotograma BGR de OpenCV y devuelve la letra o '?'."""
        self.confianza = 0.0
        if frame_bgr is None or frame_bgr.size == 0:
            return NADA
        frame = self.mano.reducir(frame_bgr)       # como los vídeos del dataset: <= 720 px de alto
        # MediaPipe en modo vídeo exige tiempos crecientes
        t_ms = max(int(time.monotonic() * 1000), self.t_ultimo + 1)
        self.t_ultimo = t_ms
        puntos, _, _ = self.mano.detectar(self.detector, frame, t_ms)
        if puntos is None:
            return NADA
        recorte = self.mano.recorte_mano(frame, puntos, self.tam, self.margen)
        x = self.transformar(Image.fromarray(cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)))
        with torch.no_grad():
            probabilidades = torch.softmax(self.red(x.unsqueeze(0)), 1)[0]
        self.confianza = float(probabilidades.max())
        return decidir(probabilidades, self.clases, self.umbral)

    def cerrar(self):
        self.detector.close()


_compartido = None


def reconocer(frame_bgr):
    """La función común: usa un único ReconocedorDL, que se crea la primera vez."""
    global _compartido
    if _compartido is None:
        _compartido = ReconocedorDL()
    return _compartido.reconocer(frame_bgr)
