# Plan de captura del dataset

Equipo 4 (gestos): Ainhoa, Ane, Keltse y Xabier.

Qué tenemos que grabar, cómo y dónde se guarda, para que **una sola tanda de grabaciones sirva a las dos vías**
(clásica y deep learning) y a la evaluación común (`comun/evaluar.py`).

> Qué graba cada persona y con qué herramienta: **apartado 11** (sesiones guiadas, desde el 14/12).

---

## 1. Resumen

| Qué | Por persona | Total (4 personas) |
|---|---|---|
| Grabaciones de **letras** (A, B, L, O, V, W y `nada`), 5 s cada una | 7 clases × 3 grabaciones × 2 luces = **42** | 168 |
| Vídeos de **palabras** | 5 palabras × 2 luces = **10** | 40 |
| Tiempo | 2 sesiones de ~25 min (una por luz) | 8 sesiones |

Con esto salen, por letra, unas 24 grabaciones, unos **1 200 recortes** para la red (1 de cada 3 fotogramas) y unas
1 600 ventanas para el Random Forest. Los vídeos a 720 px ocupan en total unos 500 MB.

---

## 2. Antes de la primera sesión (una vez, todos juntos)

1. **Acordar cómo se hace cada letra en LSE** (A, B, L, O, V, W). Se hace una **foto de referencia** de cada una y se guarda
   en `docs/figuras/letras/`, para que los cuatro la hagamos igual. Nuestra O es la de la LSE (tres dedos arriba y círculo
   índice-pulgar), no la de la ASL.
2. **Decidir qué persona es el conjunto de test** (F1.1, todos). Propuesta: **una persona entera** (sus dos luces),
   y las otras tres para entrenar y validar. Se decide **antes** de grabar y no se cambia: sus vídeos no se miran para
   ajustar umbrales ni para elegir el modelo.
3. **La cámara.** Lo ideal es grabar con la **cámara ELP de la demo**. Si todavía no la tenemos, la webcam del portátil,
   pero al menos una sesión por persona tiene que ser con la ELP **en el laboratorio**, que es donde se hará la demo.

---

## 3. Condiciones de grabación

| | Cómo | Por qué |
|---|---|---|
| Mano | **Derecha**, siempre | Los vídeos de prueba son todos con la derecha. La vía clásica distingue letras por la orientación |
| Ropa | **Manga larga oscura**, sin anillos, pulsera ni reloj | La segmentación por color de piel confunde la ropa clara con la mano |
| Fondo | Liso y claro (pared blanca), sin objetos de color piel detrás | Igual que en el punto anterior |
| Encuadre | Cámara fija (trípode o apoyada). Mano a la altura del pecho y **siempre dentro del cuadro**, con algo de antebrazo | En IMG_2486 la mano sale del cuadro y la L se repite (LLOBO) |
| Distancia | Como en la demo: unos 50–80 cm de la cámara | — |
| Luz | Dos sesiones: **`dia`** (luz natural de ventana) y **`artificial`** (fluorescentes del aula o del laboratorio) | Robustez por iluminación (T3) |
| En el cuadro | Solo una persona. Puede salir la cara | Los vídeos solo van al Drive del grupo, nunca a git ni a sitios públicos |

---

## 4. Qué grabar en cada sesión

Cada sesión es **una persona con una luz**. Se apunta en el registro (apartado 7).

### 4.1 Letras (con `grabar_letras.py`)

Para cada clase (A, B, L, O, V, W y `nada`) se hacen **3 grabaciones de 5 s**, cada una distinta:

| Grabación | Qué hacer durante los 5 s |
|---|---|
| 1 | La letra de frente, a la distancia normal, moviendo la mano un poco |
| 2 | Más lejos y más cerca de la cámara |
| 3 | Girando la muñeca un poco (±20°) y cambiando la altura |

La clase **`nada`** es la mano que **no** hace ninguna letra: en reposo, bajando, subiendo o cambiando de una letra a
otra. Sirve para que el reconocedor diga `?` en vez de inventarse una letra.

### 4.2 Palabras (cámara de Windows o móvil, y después `importar_palabra.py`)

| Palabra | Para qué |
|---|---|
| LOBO, BOLA, OLA | Las acordadas en REPARTO_TAREAS.md |
| VALLA | **Letra doble** (LL): hay que soltar el gesto entre las dos L |
| BLOWAV | Las **6 letras** y la **longitud máxima** (6). No es una palabra, pero el robot acepta cualquier secuencia |

En cada vídeo:
1. Se empieza con los **brazos bajados** 1–2 s.
2. Se hace cada letra **durante 1 s** más o menos y se pasa a la siguiente de forma natural.
3. En una letra doble, se suelta el gesto (se abre la mano o se baja un poco) medio segundo y se repite.
4. Al acabar, se **bajan los brazos** y se esperan 2 s: así termina la palabra en el sistema (`terminada`).

---

## 5. Paso a paso de una sesión

Todo desde la carpeta `signos_gestos/` (la del `package.xml`):

```powershell
# 1. Letras: ESPACIO graba (cuenta atrás de 1 s), d/a cambia de letra, q sale. 3 grabaciones por letra.
python grabar_letras.py --persona ane --letras A B L O V W nada --segundos 5

# 2. Palabras: se graban con la cámara de Windows (o el móvil) y se meten en el dataset, una palabra cada vez
python herramientas/importar_palabra.py --palabra LOBO --persona ane WIN_20261127_10_00_00_Pro.mp4

# 3. Recortes para la red y revisión a ojo de resultados_recortes/muestra.jpg
python extraer_recortes.py --letras A B L O V W nada
```

4. **Revisar** que las letras están bien hechas (sobre todo la O y la V) y que la mano no sale del cuadro. Lo que esté
   mal se borra (el `.npz` y el `.mp4` con el mismo nombre) y se repite.
5. **Subir al Drive** (apartado 6) y **rellenar el registro** (apartado 7).

`--persona` lleva solo letras y números, en minúsculas y siempre igual (`ainhoa`, `ane`, `keltse`, `xabier`): de ahí se
saca la persona para separar train y test.

---

## 6. Dónde se guarda

En local, dentro de `signos_gestos/`. En el Drive del grupo, en `Trabajo_Vision/data/`, con **las mismas
subcarpetas** que `datos/` (`datos/fotos/` ↔ `data/fotos/`), así que basta con copiarlas:

```
dataset_letras/<LETRA>/<persona>_<fecha>.npz    puntos de MediaPipe            → Drive (¿o git? decisión pendiente)
datos/videos/<LETRA>/<persona>_<fecha>.mp4      vídeo limpio de cada letra     → Drive (Trabajo_Vision/data/videos/<LETRA>/)
datos/palabras/<PALABRA>/<persona>_<fecha>.mp4  vídeo de cada palabra          → Drive (Trabajo_Vision/data/palabras/<PALABRA>/)
datos/fotos/<LETRA>/<persona>_<fecha>.jpg       fotos sueltas de cada letra    → Drive (Trabajo_Vision/data/fotos/<LETRA>/)
datos/fotos/tramos.csv                          tanda y tramo de cada foto     → Drive (Trabajo_Vision/data/fotos/tramos.csv)
datos/sesiones/<persona>.csv                    luz y variación de cada fichero → Drive (Trabajo_Vision/data/sesiones/)
datos/recortes/<LETRA>/...jpg                   recortes de la mano (red)      → no se sube: se regenera
datos/recortes_fotos/<LETRA>/...jpg             recortes de las fotos (red)    → no se sube: herramientas/recortar_fotos.py
```

**Fotos del 26/11** (`datos/fotos/`): 7 personas × 6 letras = 42 fotos con la webcam, fondo blanco y mano
derecha, una foto por letra y persona. Las personas son `persona1` … `persona7` (sin nombres). Sirven sobre todo para
la vía clásica (ajustar la segmentación y las medidas) y como prueba extra de la red, porque son 7 personas distintas.

| Vía | Usa |
|---|---|
| Clásica | `datos/videos/` (fotograma entero) |
| MediaPipe + Random Forest | `dataset_letras/` |
| Deep learning (ResNet) | `datos/recortes/`, que sale de `datos/videos/` + `dataset_letras/` |
| Evaluación de letras (T1) | `datos/videos/` |
| Evaluación de palabras (T2) | `datos/palabras/` |

---

## 7. Registro de sesiones

Una fila por sesión. Con esto se sabe qué luz y qué cámara tiene cada grabación (por fecha) para la robustez (T3).

| Persona | Fecha | Hora (inicio–fin) | Luz | Cámara | Lugar | Letras (de 21) | Palabras (de 5) | En el Drive | Notas |
|---|---|---|---|---|---|---|---|---|---|
| keltse | 17/12 | 16:32–16:41 | dia | ELP USB (cámara 0 en su portátil), 1280×720 | portátil de Keltse, fondo de pared | 21/21 | 3/3 (BOLA, VALLA, BLOWAV) | Sí, `data/` y `data/sesiones/keltse.csv` | La cámara dio **~10 fps reales** (los vídeos dicen 30: se ven 3 veces más rápidos; poca luz). En 1 vídeo de la V (`keltse_20261217-163823`) la palma sale por abajo: mano en 21 de 52 fotogramas. MediaPipe no ve la mano en 4 fotos (L izquierda, O lejos, V cerca, W abajo) por lo mismo |

---

## 8. Vídeos de prueba que ya teníamos

Son los vídeos con los que se hicieron las primeras pruebas. Ya están en el formato del dataset, en `datos/palabras/`
(importados con `importar_palabra.py`). Como **no sabemos con seguridad quién sale**, la persona es `desconocido`:
así no entran nunca en el conjunto de test. Si alguien se reconoce, se renombran.

Las reglas de MediaPipe se ajustaron con los IMG, así que estos vídeos son **solo de desarrollo**: sirven para probar
que todo funciona, no para dar resultados en la memoria.

| Original | En el dataset | Palabra | Cámara | Reglas de MediaPipe (`evaluar.py`) |
|---|---|---|---|---|
| IMG_2485.MOV | `LOBO/desconocido_20261116-161409.mp4` | LOBO | móvil, vertical | LOBO ✔ |
| IMG_2486.MOV | `LOBO/desconocido_20261116-161415.mp4` | LOBO | móvil, vertical | LLOBO ✘ (la mano sale del cuadro) |
| IMG_2487.MOV | `LOBO/desconocido_20261116-161418.mp4` | LOBO | móvil, vertical | LOBO ✔ |
| WIN_20261123_18_37_31_Pro.mp4 | `LOBO/desconocido_20261123-183753.mp4` | LOBO | webcam | OLBO ✘ (O falsa al entrar la mano) |
| WIN_20261123_18_47_26_Pro.mp4 | `BOLO/desconocido_20261123-184741.mp4` | BOLO | webcam | BOLOWO ✘ |
| WIN_20261123_18_50_33_Pro.mp4 | `LOBO/desconocido_20261123-185046.mp4` | LOBO | webcam | LOBO ✔ |
| WIN_20261123_18_52_03_Pro.mp4 | `BOLA/desconocido_20261123-185220.mp4` | BOLA | webcam | BOLA ✔ |

Resultado: **4 de 7**. Ojo: el vídeo de BOLO, a su resolución original (1080p), daba BOLO; reducido a 720 px da
BOLOWO. La resolución cambia el resultado, así que conviene grabar el dataset con la misma cámara y resolución que la demo.

Están en el Drive, en `Trabajo_Vision/data/palabras/<PALABRA>/`.

---

## 9. Decisiones pendientes

- [ ] Cómo se hace cada letra en LSE: fotos de referencia en `docs/figuras/letras/` (todos).
- [ ] Qué personas son el conjunto de test y cuáles validación (F1.1, todos; ver §10.4).
- [ ] Si `dataset_letras/*.npz` va en git o en el Drive (todo el grupo, ver `ESTRUCTURA.md`).
- [ ] Si tenemos ya la cámara ELP y cuándo se puede grabar en el laboratorio.
- [ ] Quién sale en los vídeos de prueba del apartado 8.
- [ ] Las 4 personas de fuera del equipo de visión para el dataset final (§10.4).

---

## 10. Estado a 12/12 y cómo terminar el dataset final

### 10.1 Qué hay ahora

| Qué | Cuántos | Persona | Dónde |
|---|---|---|---|
| Fotos de móvil del 26/11 (4K) | 42 (7 personas × 6 letras) | `persona1` … `persona7` | Drive, `data/fotos/<LETRA>/` |
| Fotos de la cámara ELP del 30/11 | 107, **sin W** | `d1130` (tanda: no se apuntó quién sale) | `datos/fotos/<LETRA>/` y Drive, `data/fotos/<LETRA>/` |
| Fotos de la cámara ELP del 10/12, 18:38–18:54 | 182 | `d1210a` (tanda) | ídem |
| Fotos de la cámara ELP del 10/12, 18:56–18:59 | 89 | `d1210b` (tanda) | ídem |
| Vídeos de palabras del 10/12 (BOLA, OLA, LOBO; luz de día y artificial) | 6 | `ainhoa` | Drive, `data/videos/<PALABRA>/` |
| Vídeos de palabras de noviembre | 7 | `desconocido` (apartado 8) | Drive, `data/videos/<PALABRA>/` |
| Vídeos de letras sueltas (`grabar_letras.py`) | — | — | No hay (o no están en el Drive) |

Las fotos de la ELP se llamaban `camara_<fecha>.jpg`. Se renombraron por **tandas** (`d1130`, `d1210a`, `d1210b`)
porque no se sabe quién sale en cada una; el cambio y el **tramo** de cada foto (ráfaga seguida de una misma letra)
están en `datos/fotos/tramos.csv` (en el Drive, `data/fotos/tramos.csv`). En el Drive ya están renombradas igual.

### 10.2 Resultados de referencia (12/12)

Test: tanda `d1210b` (89 fotos), que no se usó para ajustar las reglas ni para entrenar. Se midió una sola vez.

| Vía | Aciertos | A | B | L | O | V | W | Letras equivocadas |
|---|---|---|---|---|---|---|---|---|
| Clásica | 86/89 (97 %) | 15/15 | 16/16 | 13/13 | 17/17 | 9/12 | 16/16 | 3 (V → W) |
| Red (`entrenar.ipynb`: train `d1130` + `d1210a`, validación 7 tramos) | 75/89 (84 %) | 6/15 | 16/16 | 13/13 | 17/17 | 12/12 | 11/16 | 0 (14 `?`) |

Versiones anteriores de la red en el mismo test: 45 % (fotos de móvil del 26/11) y 39 % (solo con `d1210a`,
validando con `d1130`, que no tiene W).

### 10.3 Lo que hemos aprendido

1. **Sin saber quién sale en cada foto no se puede separar por persona**, y entonces el test no mide lo que pasará con
   una persona nueva. Ahora `herramientas/ajustar_camara.py` pide la persona al arrancar (o `--persona`) y se cambia con
   la tecla `n`; `grabar_letras.py` e `importar_palabra.py` ya la pedían.
2. **Muchas fotos seguidas casi iguales no son más datos.** La red llega al 100 % en entrenamiento y no generaliza.
   Entre foto y foto hay que cambiar algo (distancia, giro, altura) y no hacer más de las que se piden.
3. **La validación tiene que tener todas las letras** y parecerse al test. Validar con el 30/11 (sin W y con otro
   encuadre) hizo elegir mal la época y el umbral: 39 % frente a 84 %.
4. **MediaPipe no encuentra la mano en algunas fotos** (8 de las 15 A del test, mano de lado o lejos). La red ni llega
   a verlas. `recortar_fotos.py` lista las fotos sin mano: hay que mirarlas y repetirlas en la misma sesión.
5. **Misma cámara, resolución y encuadre que en la demo** (ELP a 1280 × 720, `docs/CAMARA.md`).

### 10.4 Plan para el dataset final

**Antes de grabar (todos juntos, se apunta aquí y no se cambia):**

1. **Personas**: al menos **8** (las 4 del equipo y otras 4, por ejemplo del equipo de fichas). Cada una con un
   nombre fijo en minúsculas y sin espacios (`ane`, `xabier`…).
2. **Reparto por persona**: **test 2 personas** que no se usan para nada más (ni para ajustar reglas, ni para entrenar,
   ni para elegir umbrales); **validación 1–2 personas**; el resto, **entrenamiento**. Mejor que en test haya alguien
   que no sea del equipo de visión, como en la demo.
3. **Las fotos que ya hay** (`d1130`, `d1210a`, `d1210b`, `persona1`–`7`) van a entrenamiento o validación, nunca al test
   final: ya se han mirado.

**En cada sesión (una persona, una luz; dos sesiones por persona: `dia` y `artificial`):**

| Qué | Herramienta | Cantidad por sesión |
|---|---|---|
| Fotos de letras | `python herramientas/ajustar_camara.py 1 --persona <nombre>` (cambiar de persona con `n`) | **10 por letra** (60), cambiando la mano entre foto y foto |
| Vídeos de letras y de «nada» | `python grabar_letras.py --persona <nombre> --letras A B L O V W nada --segundos 5` | 3 por clase (21) |
| Palabras | grabar y `python herramientas/importar_palabra.py --palabra <P> --persona <nombre> <vídeo>` | LOBO, BOLA, OLA, VALLA y BLOWAV |
| Gestos de la cara | vídeo con la cámara de la cara | guiño, inclinar y cerrar los ojos (3 de cada), y 30 s de cara normal hablando y parpadeando (para medir falsos disparos) |

Al acabar cada sesión: `python herramientas/recortar_fotos.py` y `python extraer_recortes.py`, revisar las fotos sin
mano y los recortes (`resultados_recortes/muestra.jpg`), repetir lo que esté mal, **rellenar el registro** (apartado 7)
y subir al Drive con los mismos nombres.

**Entrenar y ajustar (solo con entrenamiento y validación):**

1. En `herramientas/entrenar.ipynb`: `PERSONAS_TRAIN`, `PERSONAS_VAL` y `PERSONAS_TEST` con los nombres decididos,
   `TRAMOS_VAL = []` (ya no hace falta apartar tramos) y `PROVISIONAL = False`. Entran a la vez los recortes de fotos y
   los de vídeo, y la clase `nada`.
2. La vía clásica se ajusta (V frente a W, tiempos de la cara) mirando solo entrenamiento y validación.

**Evaluación final (una sola vez, con las 2 personas de test y las dos vías):**

| Prueba | Datos | Medida |
|---|---|---|
| Letras en fotos | fotos de test | acierto por letra y matriz de confusión |
| Letras sueltas en vídeo | vídeos de letras de test | acierto por letra con el estabilizador |
| Palabras enteras | vídeos de palabras de test | palabras exactas y letras bien |
| Gestos de la cara | vídeos de cara de test | gestos detectados y falsos disparos por minuto |
| Por luz | lo mismo, separado en `dia` / `artificial` | diferencia entre luces |

Se usa `herramientas/evaluacion_final.py`, que rechaza modelos provisionales.

---

## 11. Sesiones guiadas: qué graba cada persona (desde el 14/12)

Para que el dataset salga ordenado y sin errores de etiqueta, las sesiones se graban con
`herramientas/sesion_dataset.py`. La herramienta pide los pasos uno a uno, así que nadie elige la letra a mano.
Cada persona hace **dos sesiones**, una con **`dia`** y otra con **`artificial`**, de unos 15–20 min cada una.

### 11.1 Qué hay en cada sesión

| Qué | Cantidad | Variaciones (las dice la pantalla) |
|---|---|---|
| Fotos de letras | 10 por letra × 6 = **60** | centro, más cerca, más lejos, izquierda, derecha, arriba, abajo, muñeca girada a la izquierda y a la derecha, natural |
| Vídeos de letras (5 s) | 3 por clase × 7 (A B L O V W `nada`) = **21** | las 3 grabaciones del apartado 4.1 |
| Palabras | las de la tabla 11.2 | brazos bajados al empezar y al acabar (apartado 4.2) |

### 11.2 Reparto de palabras

Cada palabra la graban 2 o 3 personas, y cada una en las dos luces.

| Persona | Palabras |
|---|---|
| Ainhoa | VALLA, BLOWAV (BOLA, OLA y LOBO ya están grabadas el 10/12, en `data/palabras/`) |
| Ane | LOBO, OLA, BLOWAV |
| Keltse | BOLA, VALLA, BLOWAV |
| Xabier | LOBO, BOLA, VALLA |

Una persona de fuera del equipo graba lo mismo, con las palabras que se le asignen: `--palabras LOBO BOLA`.

### 11.3 Paso a paso

```powershell
# 1. En Windows (ve la cámara ELP; solo hace falta OpenCV). Una vez por luz:
python herramientas/sesion_dataset.py --persona ane --luz dia
python herramientas/sesion_dataset.py --persona ane --luz artificial
```

- `ESPACIO`: hace la foto (cuenta atrás de 2 s) o graba el vídeo. En las palabras, un segundo `ESPACIO` termina la grabación.
- `r`: borra lo último y lo vuelve a pedir. `q`: sale; al volver a lanzar la sesión con la misma persona y luz,
  sigue donde se quedó.
- Cada fichero se apunta en `datos/sesiones/<persona>.csv` (persona, luz, tipo, letra o palabra, variación). Así se sabe
  la luz de cada fichero sin cambiar los nombres.

```bash
# 2. Donde esté MediaPipe (pip install -r requirements.txt): puntos de los vídeos de letras,
#    con el mismo nombre que el vídeo (dataset_letras/<LETRA>/<id>.npz)
python herramientas/puntos_videos.py
# 3. Recortes para la red y revisión, como en el apartado 10.4
python herramientas/recortar_fotos.py
python extraer_recortes.py
```

4. Se **revisan** los vídeos que `puntos_videos.py` marque como «para revisar» y `resultados_recortes/muestra.jpg`.
   Lo que esté mal se repite con la herramienta.
5. Se **sube al Drive** `datos/` con las mismas carpetas, **incluido `datos/sesiones/<persona>.csv`**, y se rellena el registro
   (apartado 7).

### 11.4 Lo que ya teníamos

No se empieza de cero: lo grabado antes se aprovecha, pero **solo para entrenamiento o validación**.

| Qué | Para qué sirve |
|---|---|
| Fotos `d1130`, `d1210a`, `d1210b` | Entrenamiento. Son tandas y no personas, así que no se pueden separar por persona. Además, ya se han usado para ajustar la vía clásica |
| Fotos `persona1`–`7` (26/11) | Entrenamiento o validación (fondo blanco, webcam) |
| Palabras de Ainhoa (10/12) | Ya están como `data/palabras/<PALABRA>/ainhoa_<fecha>.mp4`, con la luz en `data/sesiones/ainhoa.csv`. Cuentan como las suyas de BOLA, OLA y LOBO |
| Vídeos «desconocido» de noviembre | Solo entrenamiento, y solo si se identifica la letra; si no, se dejan fuera |

El **test final** sale solo de las sesiones nuevas de las personas de test (apartado 10.4). Ninguna foto antigua va
al test.
