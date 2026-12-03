# Planificación y reparto de visión · Equipo 4 (gestos)

Equipo 4: **Ainhoa, Ane, Keltse y Xabier**. Solo la parte de **visión** (mano y cara); robótica tiene su propio reparto.
Estado a 3/12/2026, con el nuevo enfoque de control por gestos de cara ([CONTROL_CARA.md](CONTROL_CARA.md)).

> **Esto es una propuesta.** Los nombres se cambian entre nosotros. Lo importante es que cada tarea tenga una persona
> responsable, alguien que la revise y un entregable claro.

---

## 1. Cómo se ha repartido

- Cada tarea tiene un peso en **puntos** (1 punto ≈ una tarde de trabajo, 3-4 h) para que la carga quede equilibrada.
- **Cuenta lo ya hecho el 3/12** (apartado 2): Ane ya ha hecho buena parte de la vía clásica de la cara, así que le
  queda menos de lo pendiente.
- Las tareas **de todos** (grabar el dataset, escribir cada uno su parte de la memoria, preparar la demo) no
  cuentan en el reparto: las hacemos los cuatro por igual.
- Keltse se encarga de la vía clásica de la mano y del nodo, y Xabier de la vía DL. Ainhoa sigue con el dataset, el
  Random Forest y la evaluación.
- El **revisor** revisa el pull request y conoce la tarea lo suficiente para seguirla si hace falta. Cuando se puede,
  es alguien de la otra vía.

## 2. Ya hecho el 3/12 (Ane)

| # | Tarea | Puntos | Ficheros |
|---|---|---|---|
| H1 | Test de la vía clásica con las 107 fotos de la cámara ELP (86 %) y modo `--fotos` en `evaluar.py` | 1 | `comun/evaluar.py`, `test/test_evaluar.py` |
| H2 | `Palabra.borrar()` | 0,5 | `comun/palabra.py`, `test/test_palabra.py` |
| H3 | Máquina de estados del control con la cara | 1,5 | `comun/control.py`, `test/test_control.py` |
| H4 | Estado de la cara con Haar en cascada (vía clásica) | 2 | `clasico/cara.py`, `test/test_cara_clasico.py` |
| H5 | Descarga de modelos y herramienta en directo (prueba y grabación de gestos de cara) | 1,5 | `herramientas/descargar_modelos_cara.py`, `herramientas/probar_cara.py` |
| H6 | Plan del nuevo enfoque y presentación intermedia | 1 | `docs/CONTROL_CARA.md`, presentación |
| | **Total** | **7,5** | |

## 3. Tareas pendientes

### Dataset

| # | Tarea | Puntos | Responsable | Revisa | Entregable |
|---|---|---|---|---|---|
| F1 | **Coordinar el dataset**: fotos de referencia de cada letra (LSE), fijar la persona de test, registro de sesiones, división train/val/test y subida al Drive (mano y cara) | 1,5 | **Ainhoa** | Keltse | `docs/DATASET.md` actualizado y `docs/division.md` |
| F2 | **Fotos de la W** con la cámara ELP (no hay ninguna) y subir al Drive las fotos del 26/11 y del 30/11 | 0,5 | **Keltse** | Ainhoa | `datos/fotos/W/` en el Drive |
| F3 | Sesiones de grabación: letras y palabras (`grabar_letras.py`) y gestos de cara (`probar_cara.py`), dos luces | — | **Todos** | Ainhoa | Las grabaciones de cada uno en el Drive |

### Mano · vía clásica

| # | Tarea | Puntos | Responsable | Revisa | Entregable |
|---|---|---|---|---|---|
| M1 | **Separar la L de la V y evitar dedos de más**: repetir `analisis_medidas.ipynb` con los datos de entrenamiento y ajustar `UMBRAL_ANGULO` y `FRACCION_MIN_PROFUNDIDAD` (hoy la L acierta el 43 % y la V el 63 %) | 2 | **Keltse** | Ane | Umbrales comentados en `clasico/reconocer.py` y `medidas.py`, gráficas en `docs/figuras/` |
| M2 | **Revisar la segmentación** con los vídeos del dataset: rangos YCrCb y lista de fallos | 1 | **Keltse** | Xabier | Rangos comentados en `clasico/segmentar.py` |

### Mano · vía DL

| # | Tarea | Puntos | Responsable | Revisa | Entregable |
|---|---|---|---|---|---|
| D1 | **Entrenar la ResNet18** con los recortes del dataset y elegir en validación el umbral del «?» | 2,5 | **Xabier** | Keltse | `modelo.pt` en el Drive, curvas y métricas de validación |
| D2 | **Integrar la rama `gestos/entrenar-red`** en `grupo-4-gestos` (PR) | 0,5 | **Xabier** | Ane | PR aprobado |
| D3 | **Random Forest de MediaPipe** con el dataset nuevo, como referencia | 1,5 | **Ainhoa** | Xabier | `modelo_letras.joblib` en el Drive y resultados |

### Cara

| # | Tarea | Puntos | Responsable | Revisa | Entregable |
|---|---|---|---|---|---|
| K1 | **Probar la vía clásica de la cara en directo** con la cámara y ajustar los parámetros de Haar (`VECINOS_OJOS`, `UMBRAL_INCLINACION`, `ANGULO_GIRO`, fichero de ojos) | 1,5 | **Keltse** | Ane | Parámetros comentados en `clasico/cara.py` |
| K2 | **Vía DL de la cara**: `estado_cara()` con el FaceLandmarker de MediaPipe (apertura de cada ojo e inclinación) y sus tests | 2 | **Xabier** | Ane | `dl/cara.py`, `test/test_cara_dl.py` |
| K3 | **Evaluación de la cara**: con los vídeos de gestos, ¿salta cada gesto una vez? ¿hay falsas activaciones en «nada»? Ajustar los `FOTOGRAMAS_*` de `control.py` con entrenamiento | 2 | **Ainhoa** | Xabier | `comun/evaluar_cara.py` y su test |

### Integración

| # | Tarea | Puntos | Responsable | Revisa | Entregable |
|---|---|---|---|---|---|
| I1 | **Nodo ROS con dos cámaras**: suscribirse a la cámara de la mano y a la de la cara, usar `Control` y `metodo:=clasico\|dl`, y publicar `texto` y `terminada` | 2 | **Keltse** | Xabier | `nodo_gestos.py` (rama `robotica/nodo_gestos`) y su test |
| I2 | **Quitar el fin de palabra por pausa de 3 s** (rama `gestos/integrar-trabajovision`): ahora termina con los ojos cerrados | 0,5 | **Ainhoa** | Keltse | `comun/palabra.py` sin la pausa |
| I3 | **Actualizar `CLAUDE.md`**: el robot espera a `terminada` y la palabra se controla con la cara (PR revisado por robótica) | 0,5 | **Ane** | Ainhoa | PR aprobado |
| I4 | **Ventana de feedback**: imagen de las dos cámaras, estado del control, letra actual y palabra | 1 | **Ainhoa** | Keltse | Función en `comun/` usada por el nodo |

### Evaluación final

| # | Tarea | Puntos | Responsable | Revisa | Entregable |
|---|---|---|---|---|---|
| E1 | **Evaluación final en test**, una sola vez: mano (clásica frente a DL, por letra, palabras, por persona y luz) y cara (gestos y falsas activaciones) | 2 | **Xabier** | Ane | Tablas y matrices de confusión en `docs/figuras/` |
| E2 | Memoria de visión: cada uno escribe la parte de sus tareas | — | **Todos** | — | Memoria |
| E3 | Preparar y ensayar la demo | — | **Todos** | — | Demo en el laboratorio |

## 4. Resumen de la carga

| Persona | Hecho | Pendiente | Total | Tareas |
|---|---|---|---|---|
| **Ane** | 7,5 | 0,5 | **8** | H1-H6 · I3 · revisa M1, D2, K1, K2 y E1 |
| **Keltse** | — | 7 | **7** | F2 · M1 · M2 · K1 · I1 |
| **Xabier** | — | 7 | **7** | D1 · D2 · K2 · E1 |
| **Ainhoa** | — | 6,5 | **6,5** | F1 · D3 · K3 · I2 · I4 |

Ane, con menos pendiente, revisa más pull requests. Ainhoa, con algo menos de puntos, coordina el dataset, que lleva
más trabajo de organización del que se ve en la tabla.

## 5. Orden

```
Semana 1   F1 + F2 + F3 (dataset, todos)           K1 (Keltse: probar Haar ya, no necesita dataset)
           D2 (Xabier)                             I2, I3
               │
Semana 2   M1, M2 (Keltse)   D1 (Xabier)   D3 (Ainhoa)   K2 (Xabier)   K3 (Ainhoa)
           I1 (Keltse) + I4 (Ainhoa)  ← necesitan K1 y Control
               │
Semana 3   E1 (Xabier): evaluación final en test, UNA sola vez
           E2 memoria + E3 demo (todos)
```

- **Lo que bloquea a todos es el dataset (F1-F3):** sin él no se pueden ajustar umbrales (M1, M2), entrenar (D1, D3)
  ni evaluar la cara (K3).
- **K1 y K2 se pueden empezar ya** con la cámara de cada uno.
- **E1 va al final:** el conjunto de test no se mira para ajustar nada antes.
- Las fechas de cada semana se fijan cuando sepamos el día de la defensa.

## 6. Normas

- Una rama por tarea (`gestos/<tarea>`) y un pull request a `grupo-4-gestos` revisado por quien pone la columna «Revisa».
- Toda lógica nueva lleva su test. Antes de cada commit, desde `signos_gestos/`:
  `python -m pytest test/test_segmentar.py test/test_medidas.py test/test_reconocer_clasico.py test/test_palabra.py test/test_evaluar.py test/test_control.py test/test_cara_clasico.py`
- Técnicas vistas en clase primero; cada técnica no vista se justifica en el código y en la memoria.
- Datos, vídeos y modelos, al Drive, nunca a git.
