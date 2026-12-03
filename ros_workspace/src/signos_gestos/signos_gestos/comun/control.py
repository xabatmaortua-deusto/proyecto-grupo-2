"""Control con gestos de cara: cuándo se escucha a la mano, borrar la última letra y terminar.

Qué hace
--------
Recibe en cada fotograma lo que ve la cámara de la cara y la letra que ve la cámara de la mano, y
decide qué hacer con ellos. Es común a las dos vías: el estado de la cara puede venir de
clasico/cara.py o de la vía DL, y la letra de cualquier reconocer(frame_bgr).

    ESPERANDO ──guiño──► ESCUCHANDO ──ojos cerrados──► TERMINADA
                           │    ▲
                           └────┘ cabeza inclinada: borra la última letra

- ESPERANDO: se ignora la mano. Un guiño empieza la palabra.
- ESCUCHANDO: las letras de la mano pasan a Palabra (comun/palabra.py). Inclinar la cabeza borra la
  última letra; cerrar los dos ojos da la palabra por terminada.
- TERMINADA: ya no se escucha a la mano (una palabra por ejecución, CLAUDE.md).

Estados de la cara (lo que devuelve el detector de cara en cada fotograma)
-------------------------------------------------------------------------
    'normal', 'guino', 'ojos_cerrados', 'inclinada' y 'sin_cara'

Un gesto solo cuenta si se mantiene unos fotogramas seguidos (como las letras en Palabra), y
después hay que volver a la cara normal antes de hacer otro: así un guiño largo no cuenta dos
veces, y un parpadeo normal (0,1-0,3 s) no termina la palabra.

Uso
---
    control = Control()
    evento = control.actualizar(estado_cara, letra_mano)   # 'empezar', 'borrar', 'terminar' o None
    control.texto, control.terminada                        # lo que publica el nodo ROS

Pruebas: test/test_control.py.
"""
from signos_gestos.comun.palabra import Palabra

# Fotogramas seguidos que hay que mantener cada gesto (a 30 fps). Valores iniciales: se ajustan
# con los vídeos de gestos de cara de entrenamiento.
FOTOGRAMAS_GUINO = 12          # ≈ 0,4 s: más que un parpadeo, que además cierra los dos ojos
FOTOGRAMAS_CERRADOS = 30       # ≈ 1 s: un parpadeo normal dura 0,1-0,3 s
FOTOGRAMAS_INCLINADA = 12      # ≈ 0,4 s
FOTOGRAMAS_REARMAR = 5         # fotogramas de cara normal antes de aceptar otro gesto

ESPERANDO, ESCUCHANDO, TERMINADA = 'esperando', 'escuchando', 'terminada'

# Qué gesto hace qué, y en qué estado vale
GESTOS = {
    'guino': ('empezar', ESPERANDO, FOTOGRAMAS_GUINO),
    'inclinada': ('borrar', ESCUCHANDO, FOTOGRAMAS_INCLINADA),
    'ojos_cerrados': ('terminar', ESCUCHANDO, FOTOGRAMAS_CERRADOS),
}


class Control:
    """Máquina de estados de la palabra controlada con la cara."""

    def __init__(self, palabra=None):
        self.palabra = palabra or Palabra()
        self.estado = ESPERANDO
        self.gesto, self.cuenta = None, 0        # gesto de cara que se está manteniendo
        self.armado = True                       # False hasta volver a la cara normal
        self.normal = 0                          # fotogramas seguidos de cara normal

    @property
    def texto(self):
        """Palabra hasta ahora (con las letras borradas ya quitadas)."""
        return self.palabra.texto

    @property
    def terminada(self):
        """True cuando la persona ha cerrado los ojos para terminar."""
        return self.estado == TERMINADA

    def actualizar(self, estado_cara, letra_mano=None):
        """Un fotograma: devuelve el evento que ha ocurrido ('empezar', 'borrar', 'terminar')."""
        evento = self._gesto(estado_cara)
        if evento == 'empezar':
            self.estado = ESCUCHANDO
        elif evento == 'borrar':
            self.palabra.borrar()
        elif evento == 'terminar':
            self.estado = TERMINADA
        elif self.estado == ESCUCHANDO:
            self.palabra.actualizar(letra_mano)
        return evento

    def _gesto(self, estado_cara):
        """Cuenta los fotogramas del gesto de cara y devuelve su evento cuando se completa."""
        if estado_cara == 'normal':
            self.normal += 1
            if self.normal >= FOTOGRAMAS_REARMAR:
                self.armado = True
        else:
            self.normal = 0
        if estado_cara not in GESTOS:
            self.gesto, self.cuenta = None, 0
            return None
        if estado_cara == self.gesto:
            self.cuenta += 1
        else:
            self.gesto, self.cuenta = estado_cara, 1
        evento, estado_valido, necesarios = GESTOS[estado_cara]
        if self.armado and self.cuenta == necesarios and self.estado == estado_valido:
            self.armado = False
            return evento
        return None
