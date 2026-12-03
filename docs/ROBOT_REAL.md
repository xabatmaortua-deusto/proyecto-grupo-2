# Paso al robot real (R4)

Cómo pasar el sistema de la simulación al robot **205** real. Responsable: Ainhoa · revisa: Xabier.
Reparto completo en `ros_workspace/src/signos_gestos/docs/REPARTO_ROBOTICA.md` (rama `grupo-4-gestos`).

## 1. Qué cambia entre simulación y robot real

| | Simulación (`simulacion:=true`) | Robot real (`simulacion:=false`) |
|---|---|---|
| Robot | `./lab.sh sim 205` | `./lab.sh robot 205`, desde la red del laboratorio |
| Escena de MoveIt | Mesa, bandeja **y** las fichas de `fichas.simulacion` | Mesa y bandeja, **sin** fichas falsas (`escena --ros-args -p fichas:=false`) |
| Comprobar el agarre | No (la pinza simulada no se para con la ficha) | Sí: `CogerDejar(..., comprobar_agarre=True)` |
| Fichas | Nodo falso con las fichas de `mesa.yaml` | `signos_fichas` con la cámara cenital (o el nodo falso, para la primera prueba) |
| Velocidad | La de `mesa.yaml` | La primera vez, la mínima (ver apartado 4) |

**Lo que necesita R4 del nodo orquestador (R1, Keltse):**
- El parámetro `simulacion` decide `comprobar_agarre = not simulacion`.
- En `ERROR` y en `FIN` el nodo **no vuelve a mandar ningún movimiento**: escribe por log qué ha pasado
  (en `ERROR`, en qué estado estaba y qué ficha llevaba) y se queda quieto. En `ERROR` lo resuelve una persona con el
  robot parado.
- Si el robot no llega a `home` al empezar, `en_home(False)` → `ERROR` (ya lo hace `orquestador.py`).

## 2. Elegir `home`

`home` tiene que cumplir tres cosas: la pinza hacia abajo, el brazo **fuera del campo de la cámara de la bandeja**
(el orquestador solo usa detecciones hechas con el robot en `home`) y que desde ahí lleguen bien la bandeja y la palabra.
El valor actual de `mesa.yaml` está sin comprobar.

1. Con la cámara de la bandeja ya colocada en su trípode, abrir su imagen (`rqt_image_view`).
2. Con el teach pendant en modo libre, llevar el brazo a una postura con la pinza hacia abajo, apartada de la bandeja,
   hasta que no aparezca en la imagen.
3. `python3 pruebas/leer_home.py` y copiar la línea `home: [...]` en la sección `robot:` de `mesa.yaml`.
4. Recompilar (`./lab.sh compilar`) y probar **antes en simulación** que se llega a `home` y que desde ahí se coge
   y se deja una ficha: `ros2 run signos_robot probar_coger_dejar`.

## 3. Lista de seguridad (cada vez que se mueve el robot real)

- [ ] El movimiento se ha probado antes en simulación, con el mismo `mesa.yaml`.
- [ ] Una persona tiene la **seta de emergencia** o el teach pendant en la mano y no hace otra cosa.
- [ ] Nadie tiene las manos en la zona de trabajo. La cámara de gestos está fuera del alcance del brazo.
- [ ] La primera ejecución de cada cosa nueva va a velocidad mínima (apartado 4).
- [ ] La mesa, la bandeja y la zona de la palabra están donde dice `mesa.yaml`.

## 4. Primera prueba en el laboratorio

Se hace por pasos y no se pasa al siguiente hasta que el anterior funcione. Velocidades para la primera vez en
`mesa.yaml`: `velocidad_general: 0.05` y `velocidad_aproximacion: 0.02` (luego se vuelve a 0.1 y 0.03).

1. **Pinza**: `python3 pruebas/leer_pinza.py` con el robot lanzado. Abrir y cerrar con y sin ficha, y apuntar la
   anchura a la que se para con la ficha (debe ser > `anchura_cerrada + margen_agarre`).
2. **Escena**: `ros2 run signos_robot escena --ros-args -p fichas:=false` y comprobar en RViz que la mesa y la bandeja
   coinciden con las reales.
3. **Coger y dejar una ficha** sin visión ni orquestador. La ficha se pone a mano en la posición de
   `fichas.simulacion` de su letra:
   `ros2 run signos_robot probar_coger_dejar --ros-args -p simulacion:=false -p letra:=B -p hueco:=0`.
   Ajustar `altura_agarre`, la fuerza y las anchuras de la pinza en `mesa.yaml` si hace falta.
4. **Orquestador con nodos falsos**: el sistema completo con `gestos:=falso fichas:=falso` y las fichas colocadas a
   mano donde dice `mesa.yaml`. Palabra corta (BO) y luego BOLA.
5. **Con visión**: primero `fichas` real y `gestos` falso; luego los dos reales.

## 5. Resultados

Apuntar aquí cada sesión (sirve para la memoria).

| Fecha | Paso | Configuración (velocidad, métodos) | Resultado | Qué se ha cambiado |
|---|---|---|---|---|
| | | | | |
