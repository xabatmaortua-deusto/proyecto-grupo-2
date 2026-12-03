# Control con gestos de cara

Equipo 4 (gestos): Ainhoa, Ane, Keltse y Xabier.

Desde el 3/12 la palabra se controla con la cara: una segunda cámara mira a la cara y sus gestos dicen cuándo se
escucha a la mano, cuándo se borra la última letra y cuándo termina la palabra. Este documento recoge las decisiones,
la estructura de carpetas, qué está hecho y qué falta. Complementa a [METODOLOGIA_CLASICA.md](METODOLOGIA_CLASICA.md)
(la mano) y a [CAMARA.md](CAMARA.md).

Estado a 3/12/2026. Actualizad las marcas cada vez que se termine un paso: ✅ hecho y con tests · 🟡 hecho, falta
probarlo con datos reales · 🔲 pendiente.

---

## 1. Decisiones

| Decisión | Valor | Por qué |
|---|---|---|
| Gesto «empezar» | **Guiño**: un ojo cerrado unos 0,4 s | Un parpadeo cierra los dos ojos y dura menos |
| Gesto «borrar» | **Inclinar la cabeza** hacia un lado | Se mide con el ángulo de la línea entre los ojos, sin modelos |
| Gesto «terminar» | **Cerrar los dos ojos ~1 s** | Un parpadeo normal dura 0,1-0,3 s |
| Cámaras | **Dos**: una para la mano y otra para la cara | La cámara de la mano no puede ver la cara: la piel de la cara entra en la máscara de la vía clásica (CAMARA.md) |
| Robot | **Espera a que la palabra esté terminada** y escribe la palabra final | Borrar letras no le afecta. El mensaje `PalabraEnCurso` no cambia |
| Dos vías | La cara también se hace **clásica** (Haar en cascada) y **DL** (MediaPipe FaceLandmarker) | Como la mano: se elige con `metodo:=clasico\|dl`. Las dos técnicas son de la sesión 5 |
| Haar para los ojos | Lo pidió el profesor para los gestos con los ojos | Ver el apartado 1.1 |

### 1.1 Por qué Haar en cascada cuenta como vía clásica

La vía clásica se define como «solo OpenCV, sin modelos entrenados», y el clasificador Haar en cascada **sí está
entrenado**. Aun así lo ponemos en la vía clásica:

- **No es deep learning.** Es el método de Viola-Jones (2001): características rectangulares muy simples (diferencias
  de brillo entre zonas), elegidas con AdaBoost y aplicadas en cascada. No hay ninguna red neuronal.
- **Es una herramienta de OpenCV** (`cv2.CascadeClassifier`), con clasificadores ya entrenados que se usan tal cual.
  No entrenamos nada nosotros.
- **Se vio en clase** (sesión 5, Demo 7) y **lo recomendó el profesor** para los gestos con los ojos.
- La vía DL de la cara usa el FaceLandmarker de MediaPipe, que sí es una red neuronal, así que las dos vías siguen
  siendo claramente distintas.

Hay que explicarlo igual en la memoria.

**Pendiente de avisar al resto del grupo:** `CLAUDE.md` dice que el robot coloca `texto[n_colocadas:]` cada vez que
llega una letra y que la palabra termina al bajar los brazos. Con el control por cara, el robot espera a
`terminada = true`. Hay que cambiarlo en `CLAUDE.md` con un PR revisado por robótica, aunque el `.msg` sea el mismo.

---

## 2. Cómo funciona

```
cámara cara ──► estado_cara(frame) ─┐
                (clasico | dl)      ├─► Control ──► texto + terminada ──► nodo ROS ──► /signos/palabra
cámara mano ──► reconocer(frame) ───┘   (comun/control.py, usa Palabra)
                (clasico | dl)
```

Las dos vías de la cara ofrecen la misma función, igual que la mano:

```python
def estado_cara(frame_bgr) -> str:   # 'normal', 'guino', 'ojos_cerrados', 'inclinada' o 'sin_cara'
```

`Control` (común a las dos vías) convierte esos estados en eventos:

```
ESPERANDO ──guiño──► ESCUCHANDO ──ojos cerrados──► TERMINADA
                       │    ▲
                       └────┘ cabeza inclinada: borra la última letra
```

- Un gesto cuenta si se mantiene unos fotogramas seguidos (`FOTOGRAMAS_GUINO`, `FOTOGRAMAS_CERRADOS`,
  `FOTOGRAMAS_INCLINADA`) y después hay que volver a la cara normal (`FOTOGRAMAS_REARMAR`) antes de hacer otro.
  Así un gesto largo no cuenta dos veces.
- Solo en ESCUCHANDO las letras de la mano pasan a `Palabra`.
- `Palabra.borrar()` quita la última letra. Si la mano sigue haciendo esa letra, no se vuelve a añadir hasta que se
  suelte el gesto.

---

## 3. Estructura de carpetas

Lo nuevo va marcado con `+` y lo que cambia con `~`. El resto sigue como en [ESTRUCTURA.md](ESTRUCTURA.md).

```
signos_gestos/
├── signos_gestos/
│   ├── comun/
│   │   ├── palabra.py             ~ borrar(): quita la última letra
│   │   ├── control.py             + máquina de estados de la cara (esperando / escuchando / terminada)
│   │   ├── evaluar.py             ~ --fotos: evaluación con fotos sueltas y lista de fallos
│   │   └── evaluar_cara.py        + (pendiente) eventos detectados en los vídeos de gestos de cara
│   ├── clasico/
│   │   └── cara.py                + Haar: cara, ojos y giro → estado_cara(frame)
│   ├── dl/
│   │   └── cara.py                + (pendiente) FaceLandmarker de MediaPipe → estado_cara(frame)
│   └── nodo_gestos.py             ~ (pendiente) dos cámaras, Control y metodo:=clasico|dl para las dos
├── herramientas/
│   ├── descargar_modelos_cara.py  + descarga los .xml de Haar y face_landmarker.task en modelos/
│   └── probar_cara.py             + en directo: cara (+ mano), estado, control y grabación de vídeos de gestos
├── modelos/                       + fuera de git: lo crea descargar_modelos_cara.py
├── datos/cara/<GESTO>/<persona>_<fecha>.mp4   + fuera de git: vídeos de guino, inclinada, ojos_cerrados y nada
├── docs/CONTROL_CARA.md           + este documento
└── test/
    ├── test_control.py            + 7 tests de la máquina de estados
    ├── test_cara_clasico.py       + 10 tests de la decisión de la cara clásica
    ├── test_palabra.py            ~ + 2 tests de borrar()
    └── test_evaluar.py            ~ + 1 test de --fotos
```

---

## 4. Pasos

### Parte clásica (primero)

| # | Paso | Fichero | Estado |
|---|---|---|---|
| C1 | `Palabra.borrar()` | `comun/palabra.py` | ✅ |
| C2 | Máquina de estados del control | `comun/control.py` | ✅ |
| C3 | Estado de la cara con Haar: cara, ojos, giro de la imagen y línea de los ojos | `clasico/cara.py` | 🟡 la decisión tiene tests; los clasificadores no se han probado aún con caras reales |
| C4 | Descargar los modelos (OpenCV 5 no trae los .xml de Haar) | `herramientas/descargar_modelos_cara.py` | ✅ |
| C5 | Probar en directo con la cámara y ajustar los parámetros (`VECINOS_OJOS`, `UMBRAL_INCLINACION`, `ANGULO_GIRO`, fichero de ojos) | `herramientas/probar_cara.py` | 🔲 |
| C6 | Grabar el dataset de gestos de cara (apartado 5) | `datos/cara/` | 🔲 |
| C7 | Evaluar con vídeos: ¿salta cada gesto una vez?, ¿hay falsas activaciones en «nada»? Ajustar los `FOTOGRAMAS_*` con entrenamiento | `comun/evaluar_cara.py` | 🔲 |

### Parte DL

| # | Paso | Fichero | Estado |
|---|---|---|---|
| D1 | `estado_cara` con el FaceLandmarker de MediaPipe (sesión 5): apertura de cada ojo con los puntos de los párpados, inclinación con la línea entre los ojos | `dl/cara.py` | 🔲 |
| D2 | Misma evaluación que C7, con los mismos vídeos de test | `comun/evaluar_cara.py` | 🔲 |

### Integración

| # | Paso | Fichero | Estado |
|---|---|---|---|
| I1 | Nodo ROS con dos cámaras (`usb_cam` en dos espacios de nombres), `Control` y `metodo:=clasico\|dl`. Publica `texto` y `terminada` | `nodo_gestos.py` (rama `robotica/nodo_gestos`) | 🔲 |
| I2 | Quitar el fin de palabra por pausa de 3 s (rama `gestos/integrar-trabajovision`): ahora termina con los ojos cerrados | `comun/palabra.py` | 🔲 |
| I3 | Cambiar en `CLAUDE.md` el apartado del robot y del fin de palabra (PR revisado por robótica) | `CLAUDE.md` | 🔲 |
| I4 | Ventana de feedback: estado del control, letra actual y palabra | `nodo_gestos.py` | 🔲 |

---

## 5. Dataset de gestos de cara

Con `herramientas/probar_cara.py --cara <n> --persona <nombre>`: tecla `1`-`4` para elegir el gesto y `g` para
empezar y parar cada grabación. Por persona y luz:

| Gesto | Grabaciones | Qué hacer |
|---|---|---|
| `guino` | 5 | Cara normal 1 s, guiño ~0,5 s, cara normal 1 s. Unas con el ojo izquierdo y otras con el derecho |
| `inclinada` | 5 | Cara normal, inclinar la cabeza a un lado ~0,5 s, volver. Unas a cada lado |
| `ojos_cerrados` | 5 | Cara normal, ojos cerrados ~1,5 s, volver |
| `nada` | 5 | Hablar, mirar a los lados, parpadear normal, mover la cabeza un poco: **no debe saltar ningún gesto** |

Las mismas personas de test que la mano (persona de test fijada antes de grabar). La métrica más importante son las
**falsas activaciones** en `nada`: un parpadeo que termina la palabra estropea la demo.

---

## 6. Riesgos

- **El clasificador Haar de ojos a veces detecta un ojo cerrado, o pierde uno abierto** (gafas, reflejos, poca luz).
  Por eso los gestos piden varios fotogramas seguidos. Si falla mucho, probar `haarcascade_eye.xml` en vez del de
  gafas (`FICHERO_OJOS` en `clasico/cara.py`).
- **Cabeza inclinada:** el clasificador frontal deja de ver la cara a partir de unos 15-20°. Por eso se busca también
  en la imagen girada ±25°. Hay que comprobar con vídeos que no confunde «sin cara» con «inclinada».
- **Dos cámaras a 1280×720 en el mismo portátil:** comprobar que el USB aguanta las dos en MJPG.

---

## 7. Técnicas

| Técnica | Dónde | ¿Vista en clase? |
|---|---|---|
| Clasificadores Haar en cascada de caras y ojos (`cv2.CascadeClassifier`) | `clasico/cara.py` | Sí (sesión 5, Demo 7). Ya entrenados, sin redes neuronales (apartado 1.1) |
| `cv2.warpAffine` para girar la imagen | `clasico/cara.py` | Sí (Práctica 4) |
| Ángulo de la recta entre dos puntos | `clasico/cara.py` | Sí (sesión 5 y Práctica 5) |
| Máquina de estados con estabilidad temporal | `comun/control.py` | Sí (Práctica 5, contador de sentadillas) |
| FaceLandmarker de MediaPipe | `dl/cara.py` | Sí (sesión 5) |
