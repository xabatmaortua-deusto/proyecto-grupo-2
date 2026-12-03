# Reparto de robótica del Equipo 4 · Nodo orquestador

Equipo 4: **Ainhoa, Ane, Keltse y Xabier**. Este reparto es solo la parte de **robótica**; la de visión de gestos está en
[REPARTO_TAREAS.md](../REPARTO_TAREAS.md). El diseño general está en el `CLAUDE.md` de la raíz.

> **Esto es una propuesta.** Los nombres se pueden cambiar entre nosotros. Lo importante es que cada tarea tenga una
> persona responsable, alguien que la revise y un entregable claro.

---

## 1. Qué hay y qué falta (3/12)

En `main` ya está todo lo necesario para mover el robot, pero nada lo une con la visión:

| Pieza | Estado |
|---|---|
| `signos_robot/orquestador.py` (C3, C4) | Máquina de estados **sin ROS**, con tests |
| `signos_robot/coger_dejar.py` (C2) | `ir_home()`, `coger(ficha)` y `dejar(hueco)` probados en simulación |
| `signos_robot/escena.py` (C1) | Escena de colisión de MoveIt a partir de `mesa.yaml` |
| Nodos falsos y `simulacion.launch.py` | En la rama `bringup/nodos-falsos` (Garai), **sin integrar en `main`** |
| **Nodo orquestador** | **Falta**: nadie se suscribe a `/signos/palabra` ni a `/signos/fichas` ni llama a `coger_dejar` |
| **Launch del sistema completo** | **Falta** |

## 2. Lo que acordamos antes de empezar

Así los cuatro trabajamos en paralelo sin pisarnos:

- **Ejecutable:** `ros2 run signos_robot orquestador`, con los parámetros `config` (ruta de `mesa.yaml`) y
  `simulacion` (`true`/`false`).
- **Sección nueva en `mesa.yaml`:**
  ```yaml
  orquestador:
    n_huecos: 5            # De momento el robot solo llega a 5 huecos (último commit de C2)
    max_intentos: 3        # N: intentos de coger la misma ficha
    espera_reintento: 5.0  # X s: cada cuánto se vuelve a mirar si no hay ficha de la letra
  ```
- **Antes de empezar**, pedir a Garai que integre `bringup/nodos-falsos` en `main`.

## 3. Tareas

| # | Tarea | Responsable | Revisa | Ficheros | Hecho cuando… |
|---|---|---|---|---|---|
| R1 | **Nodo orquestador.** Suscribirse a `/signos/palabra` y `/signos/fichas`, pasar los mensajes a dicts y llamar a los eventos del `Orquestador` (`palabra`, `fichas`, `en_home`, `cogida`, `dejada`, `reintentar`). Un bucle mira `estado` y llama a `ir_home` / `coger` / `dejar`. `ControlRobot` ya hace *spin* en su propio hilo: los *callbacks* solo actualizan el orquestador (con un *lock*) y los movimientos van en el hilo principal. Añadir el `entry_point` y `signos_interfaces` en `package.xml` (ahora falta) | **Keltse** | Ainhoa | `signos_robot/nodo_orquestador.py`, `setup.py`, `package.xml` | Con la simulación y los nodos falsos lanzados a mano, el robot coloca BOLA |
| R2 | **Launch del sistema completo.** A partir del `simulacion.launch.py` de Garai: robot (`sim_205` o real), escena, nodo de gestos, nodo de fichas y orquestador. Argumentos `simulacion:=true\|false`, `gestos:=falso\|clasico\|dl` y `fichas:=falso\|clasico\|dl`. Añadir la sección `orquestador:` a `mesa.yaml` | **Ane** | Keltse | `signos_bringup/launch/sistema.launch.py`, `mesa.yaml` | Un solo comando arranca todo en simulación |
| R3 | **Pruebas del sistema en simulación.** Ampliar `fichas.simulacion` de `mesa.yaml` con al menos dos O y dos L. Probar BOLA, LOBO (letras repetidas), una letra sin ficha (`SIN_FICHA` y reintento), una palabra más larga que los huecos y un fallo de agarre. Apuntar los resultados para la memoria | **Xabier** | Ane | `mesa.yaml` (solo `fichas`), `docs/PRUEBAS_ROBOT.md` | Tabla por caso: qué se espera, qué pasa y vídeo o captura |
| R4 | **Paso al robot real.** Modo `simulacion:=false` (escena sin fichas falsas y `comprobar_agarre=True`), `home` fuera del campo de la cámara de la bandeja (pendiente en `mesa.yaml`), comprobar que el robot se queda quieto en `ERROR` y `FIN`, primera prueba en el laboratorio a velocidad mínima con alguien en la seta, y README con cómo lanzar la demo | **Ainhoa** | Xabier | `mesa.yaml` (solo `robot.home`), `README.md` | El robot real coloca una palabra con los nodos falsos |

## 4. Orden

```
Acuerdo (apartado 2) + integrar bringup/nodos-falsos
        │
        ├── R1 Keltse ─┐
        ├── R2 Ane ────┤  en paralelo
        │              ▼
        ├── R3 Xabier: prepara las fichas y los casos ya; los ejecuta cuando estén R1 y R2
        └── R4 Ainhoa: home y README ya; laboratorio cuando estén R1 y R2
```

## 5. Normas

- Una rama por tarea (`robot/<tarea>`) y un **pull request a `main`** revisado por quien pone la columna «Revisa».
- Toda lógica nueva lleva su test (`python -m pytest test/...`).
- Cada movimiento nuevo se prueba antes en simulación. Con el robot real, la primera vez a velocidad mínima y con
  alguien en la seta de emergencia.
- El nodo de gestos de `main` publica BOLA fijo: para robótica sirve como gestos falso. Conectar el reconocedor real es
  parte de visión (F5 de [REPARTO_TAREAS.md](../REPARTO_TAREAS.md)).
