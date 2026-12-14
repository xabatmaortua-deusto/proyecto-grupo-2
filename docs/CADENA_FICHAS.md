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
| 2. Detección | `deteccion.py` | umbral (Otsu) + contornos + `minAreaRect` | YOLO + `minAreaRect` en la caja | Garai |
| 3. Letra y giro | `letras.py` | agujeros, cortes y plantillas | **falta `reconocer_dl`** | Xabat |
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
| `ver` | `false` | ventana con lo detectado, como la figura |

Por cada imagen publica una `FichaArray` con el `stamp` de la imagen y `frame_id` `world`. Si no se ven 3 ArUco, no
publica nada (por ejemplo, mientras el brazo tapa la bandeja). Es el nombre que espera `sistema.launch.py` de `main`
con `fichas:=clasico|dl`.

**Bandeja → `world`.** Se usa `bandeja_a_world` con `bandeja.aruco_0` (centro del ArUco 0 en `world`, m) y
`bandeja.angulo_0_1` (dirección del ArUco 0 al 1, rad) de `mesa.yaml`. Se miden en B3 llevando la pinza encima de
los centros de los ArUco 0 y 1 (`colocacion_desde_aruco` los calcula; el ArUco 2 sirve para comprobar), con las
posiciones de ROS (`ros2 run tf2_ros tf2_echo world tool0`), no las del teach pendant. Mientras no estén, el nodo
supone la bandeja en `bandeja.centro`, con el ArUco 0 → 1 hacia +X, y avisa de que es provisional.

## Comprobado (09-12)

- `test_cadena.py`: con 6 fichas reales (A, B, L, O, V, W) en una bandeja sintética, la cadena acierta las 6 letras,
  la posición con menos de 0,5 mm de error y `theta` con ±1°.
- `test_lente.py`: con una lente de barril simulada, el ArUco 3 sale a 10-15 mm de donde debería; tras corregir, a
  1-1,7 mm (como sin distorsión).
- `test_nodo_fichas.py`: la colocación de la bandeja (medida y provisional) y el paso a `world`.
- Todos los tests de `signos_fichas` pasan con OpenCV 4.11 y numpy 1.26 (las versiones de `requirements.txt`).
- **Sin probar**: el nodo con ROS y la cámara real, y la cadena con fotos reales de la bandeja entera.

## Pendiente

- `ANCHO_MM` y `FONDO_MM` medidos en `bandeja.py` (ahora 300 × 250 mm provisionales).
- B3: `bandeja.aruco_0` y `bandeja.angulo_0_1` en `mesa.yaml`.
- `letras.reconocer_dl` (Xabat) para que el DL lo sea también en la letra.
- Probar el nodo en el laboratorio y la cadena con fotos reales (los vídeos del 26-11 o la segunda sesión).
