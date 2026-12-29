# Cadena completa de visión de fichas y nodo ROS

Une las etapas de [`PLAN_FICHAS.md`](PLAN_FICHAS.md) para pasar de una foto de la cámara cenital a las fichas con
su letra, y las publica en `/signos/fichas` para el robot.

![Cadena completa con fichas reales](figuras/cadena_fichas.jpg)

*Fichas reales de Scrabble (recortes de `test/datos`) pegadas en una bandeja sintética. Verde: la ficha detectada;
amarillo: la letra reconocida; rojo: `theta`, hacia la parte de arriba de la letra.*

## Las etapas

| Etapa | Módulo | Clásico | DL | Quién |
|---|---|---|---|---|
| Lente | `bandeja.corregir_lente` | `CalibracionCamara` con `camara_bandeja.yaml` | igual | Garai, Xabat, Mikel |
| 1. Bandeja | `bandeja.py` | ArUco → homografía → enderezar (2 px/mm) | igual | Mikel |
| 2. Detección | `deteccion.py` | varios umbrales + contornos + `minAreaRect` | YOLO + `minAreaRect` en la caja | Garai |
| 3. Letra y giro | `letras.py` | plantillas de trazos de cada letra | **falta `reconocer_dl`** | Xabat |
| 4. Unirlo todo | `cadena.py` | `theta = angulo + giro · 90°` | igual | Mikel |
| 5. ROS | `nodo_fichas.py` | bandeja → `world` y `FichaArray` | igual | Mikel |

Mientras no exista `letras.reconocer_dl`, el método DL usa YOLO para detectar y el reconocimiento clásico para la
letra. En cuanto se añada `reconocer_dl` a `letras.py` (con la misma salida que `reconocer_clasico`), la cadena y el
nodo lo usan solos, sin tocar nada más.

## Probarlo con fotos

Dentro del contenedor, después de `colcon build`:

```bash
ros2 run signos_fichas ver_fichas foto1.png foto2.png --metodo clasico
ros2 run signos_fichas ver_fichas fotos/*.png --metodo dl --salida dibujos
```

Escribe cada ficha (letra, x e y en mm de la bandeja, `theta` y confianza) y dibuja el resultado como en la figura.
Corrige la lente con `signos_bringup/config/camara_bandeja.yaml` (otra con `--calibracion`). Las fotos tienen que ser
de la resolución calibrada (1920 × 1080) y verse al menos 3 ArUco.

## El nodo

```bash
ros2 launch signos_bringup camara_bandeja.launch.py visor:=false
ros2 run signos_fichas nodo_fichas --ros-args -p metodo:=clasico -p ver:=true
ros2 topic echo /signos/fichas
```

| Parámetro | Por defecto | Qué es |
|---|---|---|
| `metodo` | `clasico` | `clasico` o `dl` |
| `topic_imagen` | `/camara_bandeja/image_raw` | imagen de la cámara cenital, sin corregir |
| `ruta_calibracion` | `~/ros_workspace/src/signos_bringup/config/camara_bandeja.yaml` | calibración de la cámara |
| `config` | `mesa.yaml` de `signos_bringup` | de ahí sale dónde está la bandeja en `world` |
| `min_aruco` | `2` | ArUco que se tienen que ver para publicar |
| `ver` | `false` | ventana con lo detectado, como la figura |

Por cada imagen publica una `FichaArray` con el `stamp` de la imagen y `frame_id` `world`. Si no se ven 2 ArUco, no
publica nada (por ejemplo, mientras el brazo tapa la bandeja). Es el nombre que espera `sistema.launch.py` de `main`
con `fichas:=clasico|dl`.

**Bandeja → `world`.** Se usa `bandeja_a_world` con `bandeja.aruco_0` (centro del ArUco 0 en `world`, m) y
`bandeja.angulo_0_1` (dirección del ArUco 0 al 1, rad) de `mesa.yaml`. Se miden en B3 llevando la pinza encima de
los centros de los ArUco 0 y 1 (`colocacion_desde_aruco` los calcula; el ArUco 2 sirve para comprobar), con las
posiciones de ROS (`ros2 run tf2_ros tf2_echo world tool0`), no las del teach pendant. Mientras no estén, el nodo
supone la bandeja en `bandeja.centro`, con el ArUco 0 → 1 hacia +X, y avisa de que es provisional.

**Si no se ven los 4 ArUco.** Los que se han visto antes y ahora tapa un reflejo se recuerdan (`MemoriaAruco`), porque
la cámara y la bandeja no se mueven; si se mueven, se olvidan. Si aun así faltan, la homografía se saca de la posición
de la cámara (con la matriz de `camara_bandeja.yaml`). Conviene arrancar el nodo con los 4 a la vista.

## Correcciones tras probar con el robot (23-12)

En el laboratorio costaba leer las letras y algunas fichas quedaban torcidas. Medido en una bandeja 3D simulada (cámara
real, fichas con canto y sombra, ArUco pegados con 2° y 1 mm de error), con una sola imagen:

| | Antes | Ahora |
|---|---|---|
| Fichas bien leídas (letra y giro) | 74 % | 98 % |
| De ellas, la O | 80 % | 95 % |
| De ellas, la W | 0 % | 100 % |
| Error de posición medio viendo solo 2 ArUco | 4,4-4,6 mm | 1,7-1,8 mm |

- **Letras (clásico)**: la regla de agujeros y cortes fallaba en cuanto el trazo se cortaba o se cerraba. Ahora se
  compara la forma entera con una plantilla de cada letra. Con los recortes reales desenfocados y otras letras
  (C, D, E, F, G), las que se aceptan por error bajan del 15,8 % al 1,8 %.
- **La O y la W** fallaban más: el canto oscuro de la ficha se pegaba a la letra, y un lado del trazo flojo se perdía
  con un solo umbral. Ahora no se mira el borde del recorte y se prueban tres umbrales. Ojo: los recortes reales que hay de
  la O y de la W son de solo 3 imágenes de cada una; conviene grabar más.
- **Fichas torcidas**: con 2 ArUco la posición se iba varios mm, y la pinza podía empujar la ficha o cogerla de un
  extremo y girarla. Además, en los vídeos del 23-11 el ángulo de una imagen suelta salta a veces 2-4°: el robot junta
  ahora 5 imágenes (`orquestador.n_detecciones` en `mesa.yaml`).
- **Sin medir**: el reconocimiento DL no se ha tocado (los pesos no están en el repositorio), y falta repetir la
  prueba en el laboratorio.

## Detección y giro de la O (29-12)

- **Detección**: con sombras o con la mesa clara se perdían fichas. Ahora prueba varios umbrales (detalle y medidas en
  [`DETECCION_FICHAS.md`](DETECCION_FICHAS.md)). En la bandeja simulada, la cadena lee bien 221 de 224 fichas; con la
  detección de antes, 159. Ninguna letra cambiada por otra.
- **La O** es simétrica y salía siempre con giro 0: la mitad de las veces la ficha iba tumbada y la pinza la cogía por
  el lado largo. Ahora el giro sale de la ficha, que es más larga a lo alto de la letra (en las simuladas, 41 de 41
  bien). En las fotos reales, 19 de las 22 letras que dicen su giro van a lo largo del lado largo; las otras 3 son la
  misma ficha, vista muy de lado. Puede quedar boca abajo: sin la raya no se puede saber.

## Comprobado (09-12)

- `test_cadena.py`: con 6 fichas reales (A, B, L, O, V, W) en una bandeja sintética, la cadena acierta las 6 letras,
  la posición con menos de 0,5 mm de error y `theta` con ±1°.
- `test_lente.py`: con una lente de barril simulada, el ArUco 3 sale a 10-15 mm de donde debería; tras corregir, a
  1-1,7 mm (como sin distorsión).
- `test_nodo_fichas.py`: la colocación de la bandeja (medida y provisional) y el paso a `world`.
- Todos los tests de `signos_fichas` pasan con OpenCV 4.11 y numpy 1.26 (las versiones de `requirements.txt`).
- **Sin probar**: el nodo con ROS y la cámara real, y la cadena con fotos reales de la bandeja entera.

## Pendiente

- `letras.reconocer_dl` (Xabat) para que el DL lo sea también en la letra.
- Probar el nodo en el laboratorio y la cadena con fotos reales (los vídeos del 26-11 o la segunda sesión).
