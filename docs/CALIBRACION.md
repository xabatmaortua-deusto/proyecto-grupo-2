# Calibración de la cámara de la bandeja

La cámara cenital (la ELP, "HD USB Camera") deforma mucho la imagen: las rectas salen curvadas, sobre todo cerca
de los bordes. Calibrarla da su matriz K y su distorsión D, y con ellas se corrige cada imagen antes de buscar los
ArUco y las fichas.

Se basa en la práctica 2 de la asignatura (`camera_calibration` con un tablero de ajedrez), pero **el patrón es la
hoja de 4 ArUco** de [`herramientas/aruco/arucos_calibracion_A4.pdf`](../herramientas/aruco/arucos_calibracion_A4.pdf).
`camera_calibration` solo reconoce tableros (ajedrez, círculos o ChArUco), así que se hace lo mismo que hace por
dentro: de cada foto salen las 16 esquinas de los ArUco y su posición real en la hoja, y `cv2.calibrateCamera`
calcula K y D (con k3 fijo a 0, como `camera_calibration` por defecto). El resultado se guarda **en el mismo YAML
que `camera_calibration`** (`ost.yaml`): `usb_cam` lo publica en `camera_info` y la visión lo usa para corregir.

| Pieza | Qué hace |
|---|---|
| `signos_bringup/launch/camara_bandeja.launch.py` | `usb_cam` a 1920 × 1080 en `/camara_bandeja/image_raw` y, si ya hay calibración, `/camara_bandeja/camera_info` |
| `ros2 run signos_fichas calibrador` | La ventana de calibración, como `cameracalibrator`: barras X, Y, Size y Skew y botones CALIBRATE y SAVE, que escribe `signos_bringup/config/camara_bandeja.yaml` |
| `ros2 run signos_fichas calibrar_camara` | Vuelve a calibrar sin cámara, con las fotos que guardó SAVE |
| `ros2 run signos_fichas corrector_distorsion` | Publica la imagen corregida en `/camara_bandeja/image_corregida`, para comprobarla |
| `ros2 run signos_fichas comprobar_calibracion` | Dice si la calibración guardada sigue valiendo, con unas pocas fotos de la hoja y sin calibrar |
| `signos_fichas/calibracion.py` | La lógica, sin ROS: puntos de la hoja, calibrar, YAML y `CalibracionCamara` (la clase de la práctica 2) |

La calibración vale para **esa cámara, esa resolución y ese enfoque**: no depende de dónde esté la cámara, así
que se puede hacer en cualquier mesa. Si se cambia la resolución o el enfoque, hay que repetirla. Para saber si
sigue valiendo sin calibrar de nuevo, ver el [paso 5](#paso-5-sigue-valiendo-la-calibración).

## Paso 0: la cámara dentro del contenedor

**En Windows (WSL)** la cámara se pasa a WSL con [usbipd-win](https://github.com/dorssel/usbipd-win), como en la
práctica 2. Solo la primera vez, en PowerShell **como administrador**:

```powershell
winget install --exact --id dorssel.usbipd-win
```

```powershell
usbipd list
```

Busca la línea de la "HD USB Camera" y comparte su BUSID (por ejemplo `2-1`):

```powershell
usbipd bind --busid 2-1
```

Cada vez que se conecte la cámara o se reinicie el ordenador:

```powershell
usbipd attach --wsl --busid 2-1
```

En WSL tiene que aparecer `/dev/video0` (`ls /dev/video*`). Mientras la cámara está en WSL, Windows no la ve; para
devolverla: `usbipd detach --busid 2-1`. En Linux nativo este paso no hace falta.

**El contenedor** tiene que crearse con acceso a `/dev`: los perfiles del laboratorio (`--lab` y `--lab-gpu`) son
privilegiados y montan `/dev` entero.

```bash
./lab.sh iniciar --lab
```

```bash
./lab.sh compilar
```

Cada terminal dentro del contenedor se abre con `./lab.sh terminal`. Con `--lab` **no hay escritorio en
`http://localhost:6081`**: las ventanas (`rqt_image_view`) se abren directamente en la pantalla (en Windows, con
WSLg, como una ventana más).

Dentro del contenedor, dos cosas que se pierden si se vuelve a crear:

- **Permiso para la cámara.** `/dev/video0` es de root y del grupo `video`; si no, `usb_cam` dice `Cannot open
  device ... double-check read / write permissions`. Después, abre una terminal nueva:

  ```bash
  sudo usermod -aG video laboratorio
  ```

- **OpenCV 4.7 o más** (la de apt es la 4.6 y no tiene lo nuevo de ArUco). Con todo `requirements.txt`, o solo
  OpenCV si no hace falta YOLO:

  ```bash
  pip install --break-system-packages "opencv-python==4.11.0.86" "numpy==1.26.4"
  ```

## Paso 1: ver la cámara

```bash
ros2 launch signos_bringup camara_bandeja.launch.py
```

Se abre `rqt_image_view` con `/camara_bandeja/image_raw`. Argumentos: `dispositivo` (`/dev/video0`), `ancho` y
`alto` (1920 × 1080), `formato_pixel` (`mjpeg2rgb`: por usbipd, `yuyv` no cabe en el ancho de banda), `fps` y
`visor`. Mientras no se haya calibrado, sale el aviso `Unable to open camera calibration file`: es normal.

Fija ya el enfoque y la exposición de la cámara (en manual), y enfoca a la distancia a la que estará la bandeja.

## Paso 2: la ventana del calibrador

- Imprime la hoja **al 100 %** y comprueba con una regla que un ArUco mide 80 mm. Pégala a un cartón: tiene que
  estar plana.
- **Que no se vea ningún otro ArUco**: si sale otro con el mismo número, la foto no vale (el 30-11 un ArUco suelto
  en la mesa estropeó la calibración).

Con la cámara del paso 1 en marcha (el visor puede seguir abierto), en otra terminal:

```bash
ros2 run signos_fichas calibrador
```

Se abre una ventana como la de `cameracalibrator` de la práctica 2: la imagen, con el contorno de la hoja en verde
cuando la detecta, y a la derecha cuatro barras que se llenan a medida que la hoja se ve en vistas variadas.

| Barra | Qué pide | Cómo conseguirla |
|---|---|---|
| **X** | posiciones de izquierda a derecha | Lleva la hoja a los bordes izquierdo y derecho |
| **Y** | posiciones de arriba a abajo | Llévala arriba y abajo, **incluidas las esquinas** |
| **Size** | distintas distancias | Acércala a la cámara y aléjala |
| **Skew** | inclinaciones | Inclínala hacia los lados y hacia arriba y abajo, unos 30–45° |

Solo cuenta una foto si la hoja está **quieta** (el contorno sale verde; mientras se mueve, amarillo: las fotos
movidas dan esquinas malas), se ven al menos 3 ArUco de la hoja, ningún número sale repetido y es distinta de las
ya guardadas (como en `camera_calibration`). Para un momento en cada posición. En la terminal sale cada foto nueva
con cómo van las barras.

## Paso 3: calibrar y guardar

1. **CALIBRATE** solo se activa (en verde) cuando **las 4 barras están llenas** y hay al menos 10 fotos. Púlsalo.
2. Al calibrar, se quitan primero las fotos con un error disparatado y después, mientras el error pase de 1,5 px, **la
   peor foto, una a una**, siempre que sin ella **las 4 barras sigan llenas** (si no, el error bajaría quedándose con
   las fotos fáciles del centro y la calibración fallaría en los bordes). Debajo de los botones sale el error y
   cuántas fotos se han quitado, y en la terminal, las que más error tienen. Las fotos usadas se guardan ya en
   `ros_workspace/datasets/fichas/calibracion/` para poder revisarlas.
3. **SAVE** solo se activa si el error es **menor de 1,5 px** (a 1080p son unos 0,5 mm en la bandeja, de sobra para el robot). Si no, haz más fotos, quieta, sobre todo de las zonas e
   inclinaciones que menos haya, y vuelve a pulsar CALIBRATE: cada foto nueva obliga a calibrar otra vez.
4. Pulsa **SAVE**: escribe `ros_workspace/src/signos_bringup/config/camara_bandeja.yaml` (formato de
   `camera_calibration`), que es el que carga la cámara (se lee del código fuente: no hace falta compilar), y guarda
   las fotos usadas en `ros_workspace/datasets/fichas/calibracion/` (fuera de git; las de la vez anterior se
   borran). El YAML sí va a git: es pequeño y es de nuestra cámara.
5. Sal con `q` o `Esc`.

Para recalcular sin cámara con esas fotos: `ros2 run signos_fichas calibrar_camara` (escribe el error de cada foto).

Reinicia la cámara del paso 1 y comprueba que ya publica la calibración:

```bash
ros2 topic echo /camara_bandeja/camera_info --once
```

## Paso 4: comprobarla

```bash
ros2 run signos_fichas corrector_distorsion
```

En `rqt_image_view`, elige `/camara_bandeja/image_corregida` (puede hacer falta darle a "refresh topics"): los bordes
de la hoja y de la mesa tienen que salir rectos también cerca de los bordes de la imagen. Con `-p alpha:=1.0` se ve
la imagen entera, con los bordes negros que deja la corrección.

## Paso 5: ¿sigue valiendo la calibración?

K y D quedan guardadas en `camara_bandeja.yaml` (en git), así que no hace falta calibrar cada vez que se monta la
cámara. Lo que no se guarda es el enfoque: en la ELP es el anillo de la lente, que no se puede leer desde el
ordenador, y si alguien lo gira, K y D dejan de valer sin que nada avise. Para comprobarlo, con la cámara del paso 1
en marcha:

```bash
ros2 run signos_fichas comprobar_calibracion
```

Pon la hoja **quieta en 5 sitios distintos**, sobre todo cerca de los bordes y las esquinas de la imagen (que es
donde más se nota la distorsión). De cada foto se calcula el error de reproyección con la K y la D guardadas, sin
recalcularlas, y al final sale el error total:

- **Menos de 1,5 px** (lo mismo que pide SAVE): la calibración vale. Con la cámara sin tocar sale como al calibrar.
- **1,5 px o más**: probablemente se ha tocado el enfoque o la lente. Hay que recalibrar (pasos 2 y 3).
- Si la cámara no da la resolución de la calibración (1920 × 1080), lo dice y se para.

Con una sola foto no basta: `solvePnP` ajusta dónde está la hoja y eso esconde parte del error. En las pruebas con
fotos sintéticas, una lente con otra distorsión da de 1 a 5 px según dónde esté la hoja, pero un cambio pequeño
de la focal (un 10 %) puede quedarse por debajo de 1 px. Cambios así de pequeños apenas mueven las fichas, pero si
dudas, recalibra. Más fotos: `--ros-args -p fotos:=8`.

Si la cámara tuviera autofoco, tiene que estar apagado o el enfoque cambiará solo. Se ve con:

```bash
v4l2-ctl -d /dev/video0 --list-ctrls
```

Si sale `focus_automatic_continuous`, ponlo a 0 (`v4l2-ctl -d /dev/video0 -c focus_automatic_continuous=0`).

## Problemas frecuentes

| Síntoma | Causa y solución |
|---|---|
| `usb_cam` muere con `terminate called after throwing an instance of 'char*'` | La cámara ya está abierta en otra terminal (otro `camara_bandeja.launch.py`). Usa esa, o ciérrala con Ctrl+C antes de lanzarla otra vez |
| `Cannot open device /dev/video0 ... permissions` | Falta `sudo usermod -aG video laboratorio` y abrir una terminal nueva (paso 0) |
| `ls /dev/video*` no muestra nada en WSL | Falta `usbipd attach --wsl --busid ...`, que hay que repetir tras reconectar la cámara o reiniciar |
| `Hace falta OpenCV 4.7 o más` | Falta instalar OpenCV con pip en el contenedor (paso 0) |
| CALIBRATE no se activa | Falta alguna barra: mira cuál está en rojo. Size es la que más cuesta: acerca y aleja bastante la hoja |
| `Unable to open camera calibration file` | Todavía no se ha calibrado. Es solo un aviso |

## Comprobado (30-11, en el contenedor `mucsi_26_27_desktop_novnc`)

- `colcon test` de `signos_fichas` y `signos_bringup`: 86 tests, 0 fallos. Los de `calibracion.py` generan fotos
  sintéticas de la hoja con una cámara conocida (la de la práctica 2: K con fx ≈ 619 y k1 = −0,46) y comprueban que
  la calibración la recupera, que descarta una foto mala y un ArUco repetido, y que una recta corregida sale recta.
- Con una cámara falsa que publica esas fotos: `calibrar_camara` da fx = 619,2 (real 618,6), k1 = −0,458 (real
  −0,46) y 0,33 px de error, `camera_calibration_parsers` lee el YAML y el corrector publica la imagen corregida.
- El calibrador con una pantalla virtual (Xvfb): las barras se llenan con cada foto nueva y, como las fotos falsas
  apenas cambian de distancia, Size se queda a medias y CALIBRATE sigue desactivado. Los botones no se han pulsado
  (no se puede sin ratón); su lógica y el dibujo tienen tests.
- **Sin probar con la cámara de verdad**: la cámara dentro del contenedor (usbipd + `--lab`) y la calibración con
  fotos reales.

## Pendiente

- Calibrar la ELP de verdad y subir `camara_bandeja.yaml`.
- ~~`bandeja.py` todavía corrige la lente con el `calibracion_camara.json` (k1, k2) de `herramientas/aruco/calibrar.py`.
  Hay que pasarla a `CalibracionCamara` con este YAML (Mikel)~~: hecho el 09-12 (con `alpha = 1`, para no recortar
  ningún ArUco).
- Que el nodo de fichas use la misma resolución que la calibración (1920 × 1080).
