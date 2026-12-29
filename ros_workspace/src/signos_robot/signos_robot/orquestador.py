"""Lógica del orquestador del robot (C3), sin ROS · Responsable: Keltse.

Decide QUÉ hace el robot y en qué orden; el CÓMO (mover el brazo, coger y dejar una ficha) es de
C2 (coger(ficha) y dejar(hueco)) y lo hace el nodo. Así la máquina de estados se prueba con pytest,
sin robot ni simulación (test/test_orquestador.py).

Máquina de estados (CLAUDE.md, apartado «Robot»)
------------------------------------------------
    IR_HOME ──llega──► ¿letra pendiente? ──sí──► ESPERA_FICHAS ──ficha──► COGER ──ok──► DEJAR
       ▲                      │ no                    │ ninguna            │ falla       │ ok
       │                      ▼                       ▼                    │             │
       │              ESPERA_PALABRA ◄─┐         SIN_FICHA ──X s──►        │             │
       │               (o FIN si ya    │         ESPERA_FICHAS             │             │
       │                está colocada) └── palabra terminada              │             │
       │                                   ──► ESPERA_FICHAS               ▼             │
       └─────────────────────────────────────────────────────────────────────────────────┘

- El robot NO coloca nada mientras la palabra se está deletreando: la persona puede borrar la
  última letra (gesto de la cara), así que hasta `terminada = true` la palabra puede cambiar.
  Se queda con el `texto` del PRIMER mensaje con `terminada = true` y lo coloca entero, letra a
  letra; los mensajes de después se ignoran (una palabra por ejecución).
- Solo hay `n_huecos` huecos: lo que sobre no se coloca.
- Antes de CADA ficha el robot vuelve a home (fuera del campo de la cámara) y solo vale una
  detección con `stamp` posterior a su llegada: la de antes puede ser de cuando el brazo tapaba
  la bandeja o no tener en cuenta la ficha que acaba de coger.
- No se fía de una sola imagen: junta `n_detecciones` seguidas (combinar_detecciones) y se queda con
  la letra que más se repite y con la posición y el giro del medio.
- Las fichas a más de `alcance` metros de la base no se eligen: el brazo no llega bien. Tampoco las
  que tienen otra justo donde bajan los dedos (estorba).
- Si no consigue coger la ficha, vuelve a home y la mira otra vez antes de repetir: al cerrarse,
  los dedos pueden haberla movido, y con la posición de antes quedaría torcida o ni la encontraría.
- Las fichas ya colocadas no se vuelven a elegir aunque sigan apareciendo en la detección (el nodo
  falso de fichas las publica siempre); tampoco las que han fallado `max_intentos` veces en el
  mismo sitio.
- Si ve fichas de la letra pero no puede coger ninguna, en `motivos` está por qué, para decirle a
  la persona qué tiene que hacer.
- Si falla al dejar una ficha, la ficha puede estar en la pinza o caída: ERROR y se para. Lo
  resuelve una persona (seguridad: nadie mete la mano mientras el robot se mueve).
"""
from enum import Enum
from math import cos, hypot, pi, remainder, sin
from statistics import median

# Dos detecciones a menos de esto son la misma ficha. Las fichas miden 18 x 20 mm y se garantiza
# una separación mínima entre ellas, así que 1 cm no confunde dos fichas distintas.
TOLERANCIA_M = 0.01
# Los dedos bajan a los dos lados de la letra. Chocan con otra ficha si su centro está a menos de
# esto hacia los lados y hacia arriba o abajo (modelo de la pinza en MoveIt, 29-12: 39 y 15 mm)
DEDOS_LADO_M, DEDOS_ARRIBA_M = 0.042, 0.017


class Estado(Enum):
    IR_HOME = 'ir_home'                # el nodo lleva el robot a home
    ESPERA_PALABRA = 'espera_palabra'  # en home, esperando a que la palabra esté terminada
    ESPERA_FICHAS = 'espera_fichas'    # en home, esperando una detección posterior a t_minimo
    SIN_FICHA = 'sin_ficha'            # no hay ficha de la letra: el nodo reintenta cada X s
    COGER = 'coger'                    # el nodo coge self.ficha
    DEJAR = 'dejar'                    # el nodo deja la ficha en self.hueco
    FIN = 'fin'                        # palabra terminada y colocada
    ERROR = 'error'                    # algo ha fallado y necesita a una persona


def misma_ficha(a, b, tolerancia=TOLERANCIA_M):
    """Di si dos fichas (dicts con x, y en metros) están en el mismo sitio."""
    return hypot(a['x'] - b['x'], a['y'] - b['y']) < tolerancia


def estorba(ficha, otra):
    """Di si al bajar a por `ficha` los dedos chocarían con `otra`."""
    dx, dy = otra['x'] - ficha['x'], otra['y'] - ficha['y']
    c, s = cos(ficha['theta']), sin(ficha['theta'])
    arriba, lado = dx * c + dy * s, dy * c - dx * s       # respecto a la letra de `ficha`
    return abs(lado) < DEDOS_LADO_M and abs(arriba) < DEDOS_ARRIBA_M


def elegir_ficha(fichas, letra, excluidas=(), tolerancia=TOLERANCIA_M):
    """Ficha de esa letra para coger, o None si no hay ninguna.

    fichas: dicts {letra, x, y, theta, confianza} (los de FichaArray, en el marco world).
    Se descartan las que coinciden con alguna de `excluidas`. Entre las demás, la de más confianza
    y, a igual confianza, la más cercana a la base del robot (más fácil de alcanzar).
    """
    candidatas = [f for f in fichas if f['letra'].upper() == letra.upper()
                  and not any(misma_ficha(f, e, tolerancia) for e in excluidas)]
    return max(candidatas, key=lambda f: (f['confianza'], -hypot(f['x'], f['y'])), default=None)


def combinar_detecciones(detecciones, tolerancia=TOLERANCIA_M):
    """Junta varias detecciones seguidas (listas de fichas) en una sola lista de fichas.

    Las lecturas que caen en el mismo sitio son la misma ficha. Su letra es la que sale en más de la
    mitad de las lecturas, y x, y y theta son los del medio entre las lecturas de esa letra: así una
    imagen mala (una sombra, un reflejo) no cambia el resultado. Una ficha que solo sale una vez
    entre varias imágenes no cuenta. confianza: la media, contando 0 en las imágenes sin esa letra.
    """
    grupos = []
    for f in (f for fichas in detecciones for f in fichas):
        grupo = next((g for g in grupos if misma_ficha(g[0], f, tolerancia)), None)
        if grupo is None:
            grupos.append([f])
        else:
            grupo.append(f)
    salida = []
    for grupo in grupos:
        letras = [f['letra'] for f in grupo]
        letra = max(letras, key=letras.count)
        lecturas = [f for f in grupo if f['letra'] == letra]
        if 2 * len(lecturas) <= len(grupo) or len(lecturas) < min(2, len(detecciones)):
            continue
        thetas = [f['theta'] for f in lecturas]
        # El giro más parecido a todos los demás. No vale la media: entre 179° y -179° daría 0°
        theta = min(thetas, key=lambda t: sum(abs(remainder(t - u, 2 * pi)) for u in thetas))
        salida.append({'letra': letra, 'x': median(f['x'] for f in lecturas),
                       'y': median(f['y'] for f in lecturas), 'theta': theta,
                       'confianza': sum(f['confianza'] for f in lecturas) / len(detecciones)})
    return salida


class Orquestador:
    """Estado del trabajo: qué palabra hay, cuántas letras se han colocado y qué toca hacer.

    El nodo llama a un método por cada cosa que pasa y luego hace lo que diga `estado`.
    """

    def __init__(self, n_huecos=6, max_intentos=3, n_detecciones=1, alcance=float('inf')):
        self.n_huecos, self.max_intentos = n_huecos, max_intentos
        self.n_detecciones, self.alcance = n_detecciones, alcance
        self.detecciones = []                 # las que lleva recibidas desde t_minimo
        self.motivos = []                     # por qué no se cogen las de la letra que toca que ve
        self.estado = Estado.IR_HOME          # lo primero, ir a home
        self.texto, self.terminada = '', False
        self.n_colocadas = 0
        self.colocadas = []                   # fichas ya colocadas (dónde estaban en la bandeja)
        self.fallidas = []                    # la ficha de cada intento de coger que ha fallado
        self.ficha = None                     # la que se está cogiendo o llevando
        self.intentos = 0                     # los que ya ha fallado con esa ficha
        self.t_minimo = None                  # solo vale una detección posterior a esto
        self.ultimo_stamp = None              # el de la última detección que llega, valga o no

    # ------------------------------------------------------------------ consultas
    def letra_pendiente(self):
        """La siguiente letra que hay que colocar, o None."""
        if self.n_colocadas < min(len(self.texto), self.n_huecos):
            return self.texto[self.n_colocadas]
        return None

    @property
    def hueco(self):
        """Hueco de la zona de la palabra donde va la ficha actual (0 .. n_huecos - 1)."""
        return self.n_colocadas

    @property
    def letras_sobrantes(self):
        """Letras de la palabra que no caben en los huecos (para avisar por log)."""
        return self.texto[self.n_huecos:]

    def _fallos_en(self, ficha):
        return sum(misma_ficha(ficha, f) for f in self.fallidas)

    def _motivo(self, ficha, vistas):
        """Por qué no se puede coger esa ficha, o None si se puede."""
        def ya_colocada(f):
            return any(misma_ficha(f, c) for c in self.colocadas)

        if ya_colocada(ficha) or self._fallos_en(ficha) >= self.max_intentos:
            return 'vetada'
        if hypot(ficha['x'], ficha['y']) > self.alcance:
            return 'lejos'
        if any(estorba(ficha, f) for f in vistas if f is not ficha and not ya_colocada(f)):
            return 'apretada'
        return None

    # ------------------------------------------------------------------ eventos
    def palabra(self, texto, terminada):
        """Llega un PalabraEnCurso por /signos/palabra.

        Solo cuenta el primero con terminada = true: los de antes son una palabra que aún puede
        cambiar y los de después, otra palabra (una por ejecución).
        """
        if not terminada or self.terminada:
            return self.estado
        self.texto, self.terminada = texto.upper(), True
        if self.estado == Estado.ESPERA_PALABRA:
            self._decidir_en_home()
        return self.estado

    def en_home(self, ok, t):
        """El robot ha llegado a home (ok) o no ha podido, en el instante t (segundos)."""
        if self.estado != Estado.IR_HOME:
            return self.estado
        if not ok:
            self.estado = Estado.ERROR
            return self.estado
        self.t_minimo, self.detecciones = t, []
        self._decidir_en_home()
        return self.estado

    def fichas(self, fichas, stamp):
        """Llega un FichaArray por /signos/fichas, con el instante de su imagen."""
        self.ultimo_stamp = stamp
        if self.estado != Estado.ESPERA_FICHAS or stamp <= self.t_minimo:
            return self.estado                # no toca, o es una imagen de antes de llegar
        self.detecciones.append(fichas)
        if len(self.detecciones) < self.n_detecciones:
            return self.estado
        vistas = combinar_detecciones(self.detecciones)
        letra = self.letra_pendiente()
        self.motivos = [self._motivo(f, vistas) for f in vistas
                        if elegir_ficha([f], letra) and self._motivo(f, vistas)]
        self.ficha = elegir_ficha([f for f in vistas if not self._motivo(f, vistas)], letra)
        self.intentos = self._fallos_en(self.ficha) if self.ficha else 0
        self.estado = Estado.COGER if self.ficha else Estado.SIN_FICHA
        return self.estado

    def reintentar(self, t):
        """Han pasado X s en SIN_FICHA: se vuelve a mirar con una detección nueva."""
        if self.estado == Estado.SIN_FICHA:
            self.t_minimo, self.detecciones = t, []
            self.estado = Estado.ESPERA_FICHAS
        return self.estado

    def cogida(self, ok):
        """Resultado de coger self.ficha: ok si la pinza ha detectado el agarre."""
        if self.estado != Estado.COGER:
            return self.estado
        if ok:
            self.estado = Estado.DEJAR
            return self.estado
        self.fallidas.append(self.ficha)
        self.ficha = None
        self.estado = Estado.IR_HOME              # a mirarla otra vez, o a buscar otra
        return self.estado

    def dejada(self, ok):
        """Resultado de dejar la ficha en self.hueco."""
        if self.estado != Estado.DEJAR:
            return self.estado
        if not ok:
            self.estado = Estado.ERROR
            return self.estado
        self.colocadas.append(self.ficha)
        self.n_colocadas += 1
        self.ficha = None
        self.estado = Estado.IR_HOME              # vuelve a home antes de la siguiente
        return self.estado

    def averia(self):
        """Algo ha dejado de funcionar (la pinza, MoveIt): el robot se para donde esté."""
        self.estado = Estado.ERROR
        return self.estado

    # ------------------------------------------------------------------ interno
    def _decidir_en_home(self):
        if self.letra_pendiente():
            self.estado = Estado.ESPERA_FICHAS
        elif self.terminada:
            self.estado = Estado.FIN
        else:
            self.estado = Estado.ESPERA_PALABRA
