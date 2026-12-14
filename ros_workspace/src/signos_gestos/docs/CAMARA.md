# Cámara de gestos (ELP USB)

Equipo 4 (gestos): Ainhoa, Ane, Keltse y Xabier.

Cómo conectar la cámara ELP, cómo ajustarla para que las fotos y vídeos sirvan a la vía clásica, y qué tiene que verse
antes de grabar o hacer la demo. Complementa a [DATASET.md](DATASET.md), que dice **qué** grabar.

> **Por qué importa:** la vía clásica separa la mano por su color (YCrCb). Si la cámara cambia sola la exposición o el
> balance de blancos, cambia el color de la piel y la máscara falla.

---

## 1. La cámara

| | |
|---|---|
| Modelo | ELP USB. En Windows sale como **"HD USB Camera"** (USB `VID_32E4&PID_0577`) |
| Resolución máxima | 1920×1080, en formato MJPG |
| Resolución que usamos | **1280×720**, la misma al grabar y en la demo (la resolución cambia el resultado, ver DATASET.md §8) |
| Enfoque | Manual, girando la lente |
| Valores de fábrica | Todo automático y **ganancia en 110** (muy alta: imagen con ruido y piel aclarada) |

---

## 2. Conectarla

### Windows (recomendado para ajustar y grabar)

1. Conecta la cámara por USB. En el *Administrador de dispositivos* → *Cámaras* debe salir **HD USB Camera**.
2. Hace falta Python para Windows con OpenCV: `pip install opencv-python`.
3. **Número de la cámara:** en un portátil con webcam propia, la webcam suele ser la **0** y la ELP la **1**.
   Si no sale la ELP, prueba con 2.

### WSL

**WSL2 no ve las cámaras USB**: no existe ningún `/dev/video*`. Para ajustar y grabar, usa Windows.
Solo si el nodo ROS tiene que ejecutarse en un portátil con WSL, se puede pasar la cámara a WSL con
[`usbipd-win`](https://learn.microsoft.com/es-es/windows/wsl/connect-usb). Mientras está pasada a WSL, Windows no puede usarla.

### Linux (ordenadores del laboratorio)

```bash
v4l2-ctl --list-devices          # qué /dev/videoX es la ELP (paquete v4l-utils)
v4l2-ctl -d /dev/video0 --list-ctrls
```

Pendiente de comprobar: que la cámara funciona dentro del contenedor Docker con `usb_cam` (ver `CLAUDE.md`).

---

## 3. Montar la escena (antes de tocar ningún ajuste)

Los ajustes buenos dependen de la luz del sitio: **primero se monta la escena y luego se ajusta**. Si cambia la luz o el
sitio, se repite el ajuste.

| | Cómo | Por qué |
|---|---|---|
| Cámara | Fija, en trípode, a la altura del pecho | Si se mueve, cambian la luz y el encuadre |
| Distancia | 50–80 cm de la mano | La de la demo. La cámara queda fuera del alcance del robot |
| Fondo | Liso y claro (pared blanca), sin nada de color piel ni madera detrás | Lo de color piel entra en la máscara |
| Luz | Por delante o desde arriba, uniforme. **Nunca una ventana detrás de la mano** | A contraluz la mano sale oscura y el fondo quemado |
| Ropa | **Manga larga oscura** hasta la muñeca, sin reloj, pulsera ni anillos | El antebrazo desnudo y las mangas marrones o rojizas entran en la máscara |
| Encuadre | Una sola mano (la derecha), entera y con margen; sin cara ni la otra mano en el cuadro | Se toma la mancha de piel más grande |

---

## 4. Ajustar la cámara con `ajustar_camara.py`

La herramienta muestra en directo la imagen, la máscara de piel (`clasico/segmentar.py`) y la letra que reconoce la
vía clásica (`clasico/reconocer.py`), así que se ve al momento el efecto de cada ajuste. Usa el código del repositorio
directamente, sin copiarlo.

Desde Windows (PowerShell), con el repo clonado en WSL:

```powershell
python \\wsl.localhost\Ubuntu-24.04\home\<usuario>\proyecto-grupo-2\ros_workspace\src\signos_gestos\herramientas\ajustar_camara.py 1
```

El último número es el de la cámara (apartado 2).

### Qué se ve en la ventana

- **Izquierda:** la imagen. Los píxeles **quemados** (casi blancos) se pintan en **rojo**.
- **Derecha:** la máscara de piel, con la mano en blanco y el resto en negro.
- **Arriba a la izquierda**, de arriba abajo:
  1. Los valores actuales de la cámara.
  2. `reconoce:`: la letra que reconoce la vía clásica, y el % de imagen quemada.
  3. Las medidas de la mano (dedos, agujero, solidez, alargamiento).
  4. `letra real:`: la letra elegida para las fotos y la carpeta donde se guardarán (apartado 7).
- **Abajo a la derecha:** la tabla que dice qué número corresponde a cada letra. La letra elegida está en **verde**.

Estas anotaciones solo se ven en la ventana: **no se guardan en las fotos**.

La ventana se puede agrandar, maximizar o encoger arrastrando el borde; la imagen no se deforma.

### Teclas

Las teclas solo funcionan si la ventana de la cámara está seleccionada. Si no responde, haz clic una vez sobre ella.

| Tecla | Qué hace |
|---|---|
| `1` … `6` | Elige la letra real de las fotos: **1 A · 2 B · 3 L · 4 O · 5 V · 6 W** (sale también en la tabla de la ventana) |
| `0` | Sin letra: las fotos son de prueba (es lo que hay al arrancar) |
| `f` | Guarda una foto, sin las anotaciones (apartado 7) |
| `n` | Cambia de persona: se escribe el nombre en la terminal (apartado 7) |
| `e` / `E` | Baja / sube la exposición (escala de Windows: −6 = 1/64 s, −5 = 1/32 s, −4 = 1/16 s) |
| `g` / `G` | Baja / sube la ganancia |
| `b` / `B` | Balance de blancos −100 K / +100 K |
| `p` | Abre la ventana de propiedades del driver, con todos los controles |
| `a` | Vuelve a poner todo en automático |
| `q` | Sale y escribe los valores finales, para apuntarlos |

### Orden de los ajustes

1. **Ganancia al mínimo** (`g`). Solo se sube si, con la exposición en −5, la imagen sigue demasiado oscura.
   La ganancia aclara, pero mete ruido.
2. **Exposición en manual** (`e` / `E`). Se baja hasta que **no quede rojo en la mano** y la palma y los
   nudillos conserven el color. Mejor un poco oscura que quemada: lo quemado ya no se recupera.
   No se sube por encima de **−5** (1/32 s), porque la mano saldría movida. Si queda oscura, se añade luz a la escena.
3. **Balance de blancos en manual** (`b` / `B`). Hay que conseguir que el **fondo blanco se vea blanco**:
   - Si se ve azulado, se baja la temperatura.
   - Si se ve amarillento, se sube.
   - Valores de partida: 4000–5000 K con fluorescentes o LED, y 5500–6500 K con luz de día.
4. **El resto, en la ventana del driver** (`p`):
   - **Compensación de contraluz** (*backlight compensation*) desactivada.
   - Brillo, contraste y nitidez en su valor por defecto.
5. **Enfoque**: se gira la lente hasta que los bordes de los dedos se vean nítidos a la distancia de la mano.
   Después no se toca más.

---

## 5. Qué se tiene que ver

Antes de grabar, se hace cada letra (A, B, L, O, V, W) delante de la cámara y se comprueba:

- [ ] **Imagen:** la mano tiene color de piel natural y **no hay rojo** (quemado) en la mano.
- [ ] **Imagen:** el fondo se ve blanco o gris neutro.
- [ ] **Máscara:** la mano sale **entera y maciza**, sin huecos dentro ni muescas en el borde.
- [ ] **Máscara:** no sale nada más (manga, antebrazo, fondo, cara). Algún punto suelto pequeño no importa.
- [ ] **Máscara:** en la **O**, el círculo índice-pulgar sale como un agujero negro claro.
- [ ] **Máscara:** en la **V**, la **L** y la **W**, los dedos salen separados, con hueco negro entre ellos.
- [ ] **Letra:** la letra de arriba a la izquierda es la correcta y se mantiene estable al mover un poco la mano.

### Si algo sale mal

| Se ve | Causa probable | Qué hacer |
|---|---|---|
| Rojo en la mano, huecos en la máscara | Sobreexposición | Bajar la exposición (`e`) o la luz que da directamente en la mano |
| Máscara con puntos por toda la mano | Imagen muy oscura o ganancia alta | Más luz en la escena; ganancia al mínimo |
| La máscara incluye la manga o el antebrazo | Ropa de color parecido a la piel o manga corta | Manga larga oscura hasta la muñeca |
| Trozos del fondo en la máscara | Fondo de madera, beis o con objetos | Fondo blanco liso |
| La piel se ve azulada o anaranjada | Balance de blancos | Ajustarlo hasta que el fondo se vea blanco |
| La imagen cambia de brillo sola | Algún ajuste sigue en automático | Exposición y blancos en manual (`e`, `b`, o `p`) |
| Imagen negra | Tapa puesta, cámara equivocada o exposición demasiado baja | Quitar la tapa, probar otro número o subir la exposición (`E`) |

---

## 6. Apuntar los valores y repetirlos en cada sesión

Los ajustes **no se guardan en la cámara**: al desconectarla o cambiar de ordenador vuelve a lo automático. Por eso
se apuntan aquí y se vuelven a poner al empezar cada sesión, con la herramienta en Windows o con `v4l2-ctl` en Linux.

| Fecha | Lugar | Luz | Resolución | Exposición | Ganancia | Blancos (K) | Quién | Notas |
|---|---|---|---|---|---|---|---|---|
| | | | 1280×720 | | | | | |

En Linux, el equivalente es (los nombres de los controles cambian según el modelo: mirarlos con `--list-ctrls`):

```bash
v4l2-ctl -d /dev/video0 -c auto_exposure=1 -c exposure_time_absolute=200 -c gain=0 \
         -c white_balance_automatic=0 -c white_balance_temperature=4500 -c backlight_compensation=0
```

La exposición en Linux va en unidades de 0,1 ms (200 = 20 ms ≈ 1/50 s). No es la misma escala que en Windows.

---

## 7. Hacer fotos etiquetadas para el dataset

Con la cámara ya ajustada (apartados 4 y 5), la misma herramienta guarda las fotos **ya etiquetadas** con la letra
real, en la carpeta del dataset. No hay que renombrar ni mover nada.

### Dónde se guardan

| Letra elegida | Dónde va la foto al pulsar `f` | Para qué |
|---|---|---|
| `1` … `6` (A … W) | `datos/fotos/<LETRA>/<persona>_<fecha>.jpg` | Dataset |
| `0` (al arrancar) | `herramientas/fotos_camara/<persona>_<fecha>.jpg` | Pruebas mientras se ajusta |

- La **carpeta es la etiqueta**: una foto en `datos/fotos/V/` es una V. Es el mismo formato que las fotos del 26/11, así
  que `comun/evaluar.py` y `herramientas/analisis_medidas.ipynb` las leen sin cambiar nada.
- **Cada foto lleva quién sale**: al arrancar, la herramienta pregunta el nombre en la terminal (o se da con
  `--persona ane`), y se cambia con la tecla **`n`** cuando se pone otra persona. El nombre se guarda en minúsculas,
  sin tildes ni espacios (`Ane Aizpuru` → `aneaizpuru`), y sale en verde en la ventana. Esos programas toman como
  persona lo que va antes del primer `_`, y con ella se separan entrenamiento, validación y test.
- Las fotos del 30/11 y del 10/12 se hicieron antes de esto y empezaban por `camara_`. Se renombraron por tandas
  (`d1130`, `d1210a`, `d1210b`) porque no se sabe quién sale en cada una; el cambio está en `datos/fotos/tramos.csv`.
- Se guarda la **imagen tal cual**, sin anotaciones. En la terminal se escribe la ruta y los valores de la cámara.
- Si se hacen dos fotos en el mismo segundo, la segunda acaba en `-2`: no se sobrescribe ninguna.

### Orden para cada letra

**Antes de que empiece cada persona, pulsa `n` y escribe su nombre** (la primera vez ya lo pregunta al arrancar). **Primero se elige la letra, después se hace el signo y al final la foto.** La letra elegida se queda puesta hasta que
se cambia, así que se puede hacer varias fotos seguidas de la misma letra.

1. **Pulsa el número de la letra** (mira la tabla de abajo a la derecha). Comprueba que esa casilla sale en **verde**
   y que arriba pone `letra real: <LETRA>   f: guarda en datos/fotos/<LETRA>/`.
2. **Haz el signo** con la mano derecha, dentro del cuadro, y **mantén la mano quieta** un momento.
3. **Comprueba la ventana** antes de disparar:
   - La máscara sale entera, sin huecos (apartado 5).
   - No hay rojo en la mano.
   - Si `reconoce:` no coincide con `letra real:`, la foto **se hace igualmente**: el dataset tiene que tener también
     los casos que la vía clásica falla. Solo se repite si el signo está mal hecho o la mano sale cortada.
4. **Pulsa `f`** sin mover la mano. En la terminal sale `Guardada ...\datos\fotos\<LETRA>\<persona>_<fecha>.jpg`.
5. Cambia un poco la mano (algo más cerca o lejos, un poco girada) y repite los pasos 2–4 para tener variedad.
6. **Antes de pasar a otra letra, pulsa su número.** Si no, las fotos se guardan en la carpeta de la letra anterior.

**Una sola persona puede hacerlo todo:** los números `1`–`6` y la `f` están en el lado izquierdo del teclado, así que
se pulsan con la mano izquierda mientras la derecha hace el signo. Con dos personas es más cómodo: una hace los signos
y la otra maneja el teclado.

### Si una foto ha salido mal o con la letra equivocada

Se borra el fichero de `datos/fotos/<LETRA>/` (o se mueve a la carpeta de la letra correcta). La ruta exacta es la que
se escribió en la terminal al hacerla.

### Dónde se comparten

Ni `datos/` ni `herramientas/fotos_camara/` van a git. Las fotos del dataset se suben al Drive del grupo, a la misma
estructura de carpetas ([DATASET.md](DATASET.md) §6).
