# Reparto de tareas · a partir del 1 de diciembre

Equipo 4: **Ainhoa, Ane, Keltse y Xabier**. El detalle técnico está en [PLAN.md](PLAN.md), el plan del dataset en
[docs/DATASET.md](docs/DATASET.md) y la organización de la carpeta en [docs/ESTRUCTURA.md](docs/ESTRUCTURA.md).

> **Esto es una propuesta.** Sustituye al reparto anterior («dos personas por vía»). Los nombres se cambian entre
> nosotros: lo importante es que cada tarea tenga una persona responsable, alguien que la revise y un entregable claro.

---

## 1. Por qué cambiamos el reparto

Las dos vías comparten casi todo: **el mismo dataset, la misma `Palabra`, el mismo `evaluar.py` y el mismo nodo ROS**.
Lo único que cambia es la función `reconocer(frame_bgr)`. Por eso nos repartimos por **frentes de trabajo** y no por vía:

- Cada persona trabaja en **las dos vías** y entiende las dos (en la defensa nos pueden preguntar cualquiera).
- Cada tarea tiene un **responsable** y un **revisor**, que es quien revisa su pull request y la conoce lo suficiente
  para seguirla si hace falta. El revisor es, cuando se puede, alguien que trabaja en la otra vía.
- Lo que bloquea a todos (el dataset) lo hacemos **todos a la vez**, en la primera semana.

## 2. Dónde estamos (30/11)

| | Estado |
|---|---|
| Común | `Palabra` y `evaluar.py` (letras y palabras) hechos y probados |
| Vía clásica | Segmentación, medidas y reglas hechas, pero con umbrales de imágenes **sintéticas**. Con las 42 fotos reales acierta el **31 %** (la O siempre; la A y la B nunca: la máscara tiene ruido que cuenta como dedos o agujeros) |
| Vía DL | Código de MediaPipe + Random Forest hecho, **sin entrenar**. La red (ResNet) sin empezar |
| Dataset | Plan hecho. Hay 42 fotos (7 personas) y 7 vídeos de palabras de prueba. **Faltan las grabaciones de letras** |
| ROS | `nodo_gestos.py` sin empezar. Nadie detecta aún el final de la palabra (`terminada`). `main` sigue en la Fase 0 |

---

## 3. Frentes y responsables

### F1 · Dataset — todos (coordina Ainhoa)

| # | Tarea | Responsable | Revisa | Entregable |
|---|---|---|---|---|
| F1.1 | Cerrar las decisiones previas: cómo se hace cada letra (fotos de referencia), **persona de test**, `.npz` en git o Drive | Todos (lo propone Ainhoa) | — | Apartado 9 de DATASET.md marcado |
| F1.2 | Sesiones de grabación (letras + palabras) con una luz | **Todos**, cada uno la suya | Ainhoa | 21 grabaciones de letras y 5 palabras por persona en el Drive |
| F1.3 | Segunda luz, a ser posible en el laboratorio con la cámara ELP | Todos | Ainhoa | Lo mismo con la otra luz |
| F1.4 | Registro de sesiones, recortes (`extraer_recortes.py`) y fichero de la división train/val/test por persona | Ainhoa | Xabier | Registro en DATASET.md y `docs/division.md` |

### F2 · Segmentación de la mano — la usan la vía clásica y la revisión de los recortes

| # | Tarea | Responsable | Revisa | Entregable |
|---|---|---|---|---|
| F2.1 | Limpiar la máscara: apertura/cierre y quedarse con el componente conexo más grande (C2) | Xabier | Keltse | `clasico/segmentar.py` + test |
| F2.2 | Quitar el antebrazo con `distanceTransform` (C3) | Xabier | Ane | `recortar_brazo()` + test |
| F2.3 | Ajustar los rangos YCrCb con las fotos y los vídeos de **entrenamiento**, y revisar las máscaras a ojo (C1, C4) | Ainhoa | Xabier | Rangos comentados y lista de fallos |

### F3 · Reglas de la vía clásica

| # | Tarea | Responsable | Revisa | Entregable |
|---|---|---|---|---|
| F3.1 | Repetir las gráficas de `analisis_medidas.ipynb` con **datos reales** (fotos y vídeos de entrenamiento) | Ane | Ainhoa | Gráficas por letra para la memoria |
| F3.2 | Ajustar los umbrales de las reglas con esas gráficas (C8) y medir con `evaluar.py` en **validación** | Ane | Keltse | Umbrales comentados en `clasico/reconocer.py` |

### F4 · Vía deep learning

| # | Tarea | Responsable | Revisa | Entregable |
|---|---|---|---|---|
| F4.1 | `entrenar.ipynb` a partir de la Práctica 3 (ResNet18): `ImageFolder` con los recortes, aumento de datos **sin volteo**, división por persona, solo la última capa y luego *fine-tuning*. Se monta ya con las 42 fotos y se entrena de verdad con los recortes. **Montado y probado con las fotos** (`herramientas/entrenar.ipynb`); falta entrenarlo con el dataset | Keltse | Xabier | Notebook + curvas + `modelo_resnet.pt` en el Drive |
| F4.2 | `dl/reconocer.py`: recorte de la mano + red, y `?` si la probabilidad máxima es baja (D8). **Hecho** y en `evaluar.py` (`--via dl`); con el modelo de las 42 fotos acierta 0/7 palabras: faltan datos | Keltse | Ane | `reconocer(frame_bgr)` + test |
| F4.3 | Entrenar el Random Forest de MediaPipe con el dataset nuevo, como **segunda opción y referencia** | Ainhoa | Keltse | `modelo_letras.joblib` en el Drive y resultados |
| F4.4 | (Si da tiempo) comparar con ASL Alphabet qué letras coinciden con la LSE (D1) | Xabier | Ane | Tabla ASL ↔ LSE |

> **Decisión pendiente:** cuál es «la» vía DL de la demo. Propuesta: la **ResNet** (es lo visto en clase, Práctica 3), y
> MediaPipe + Random Forest como referencia (T4). Hay que preguntar al profesor si MediaPipe cuenta como DL.

### F5 · Integración con ROS y Robótica

Todo F5 se hace en la rama **`gestos/integrar-trabajovision`**, que se integra en `grupo-4-gestos` con un pull request.
Antes de empezar hay que ponerla al día (el 30/11 iba 27 commits por detrás y no tenía commits propios):

```powershell
git fetch origin
git switch gestos/integrar-trabajovision
git merge --ff-only origin/grupo-4-gestos
```

| # | Tarea | Responsable | Revisa | Entregable |
|---|---|---|---|---|
| F5.1 | **Fin de la palabra** (`terminada`): la mano fuera del cuadro un tiempo configurable (≈1 s) | Keltse | Xabier | `comun/palabra.py` + test |
| F5.2 | `nodo_gestos.py`: cámara → `reconocer` → `Palabra` → `/signos/palabra`, con `metodo:=clasico\|dl`. Se empieza con un `reconocer` falso | Xabier | Keltse | Nodo + entrada en `setup.py` |
| F5.3 | Launch con la cámara de manos (`usb_cam`) en `signos_bringup` y prueba en simulación con el robot | Xabier | Ainhoa | Launch probado en `sim` |
| F5.4 | `colcon build` y `colcon test` limpios (flake8 de ROS) y **pull request de `grupo-4-gestos` a `main`** | Ainhoa | Ane | PR revisado por alguien de cada parte |
| F5.5 | Ordenar la carpeta según ESTRUCTURA.md (`letras_comun.py` → `dl/mano.py`, scripts a `herramientas/`, `PLAN.md` y este fichero a `docs/`) | Ainhoa | Keltse | Con `git mv` |

### F6 · Evaluación y memoria

| # | Tarea | Responsable | Revisa | Entregable |
|---|---|---|---|---|
| F6.1 | Evaluación final con el **conjunto de test** (una sola vez): acierto por letra, matriz de confusión, % de `?` y palabras, para las dos vías + MediaPipe (T1–T4) | Keltse | Ane | Tablas y matrices en `docs/figuras/` |
| F6.2 | Robustez por persona y por luz (T3) | Keltse | Ainhoa | Tabla y gráfica |
| F6.3 | Memoria: metodología, decisiones, LSE ↔ ASL y limitaciones. **Cada uno escribe el apartado de sus tareas**; Ane lo une | Ane (todos escriben) | Xabier | Memoria |

---

## 4. Calendario

Las fechas son orientativas: hay que ajustarlas a la fecha del examen.

| Semana | Objetivo | Tareas |
|---|---|---|
| **1** · 1–7 dic | **Tener datos** y desbloquear todo lo demás | F1.1, F1.2 (todos) · F2.1, F2.2 con las fotos · F4.1 montado con las fotos · F5.1 · F5.2 con `reconocer` falso · F5.5 |
| **2** · 8–14 dic | **Las dos vías funcionan con datos reales** | F1.3, F1.4 · F2.3 · F3.1, F3.2 · F4.1 entrenado, F4.2, F4.3 · F5.3, F5.4 |
| **3** · 15–21 dic | **Evaluación y laboratorio** | F6.1, F6.2 · prueba en el laboratorio con la cámara ELP y el robot · F6.3 |
| **4** · hasta el examen | **Ensayar la demo** | Ensayos completos (palabra → robot) · arreglar fallos · extras solo si todo lo anterior funciona (más letras, F4.4) |

**Hitos** (si no se cumplen, se habla antes de seguir):
- Fin de la semana 1: dataset con una luz en el Drive; el nodo publica palabras en simulación.
- Fin de la semana 2: las dos vías reconocen letras en directo con la webcam; el PR a `main` está aprobado.
- Fin de la semana 3: resultados con el conjunto de test y una palabra formada con el robot real.

## 5. Carga por persona (visión)

| | Semana 1 | Semana 2 | Semana 3 |
|---|---|---|---|
| **Ainhoa** | Coordinar grabación · ordenar carpeta | Rangos YCrCb · recortes y división · Random Forest · PR a `main` | Robustez (revisión) · memoria |
| **Ane** | Grabar · gráficas con las fotos | Umbrales de las reglas | Memoria (unir) · revisar evaluación |
| **Keltse** | Grabar · fin de palabra · notebook de la red | Entrenar la red · `dl/reconocer.py` | Evaluación final y robustez |
| **Xabier** | Grabar · limpiar máscara y quitar el brazo · nodo | Launch y simulación | Laboratorio · memoria (revisión) |

Robótica la hacemos **los 8**: este reparto es solo la parte de visión de gestos. El tiempo que cada uno dedica a
Robótica se reparte con el Equipo 9 y no debería dejar ninguna tarea de las semanas 1–2 sin responsable.

## 6. Normas

- **Un pull request por tarea**, en una rama `gestos/<tarea>`, revisado por quien pone la columna «Revisa».
  La excepción es la integración (F5), que va toda en `gestos/integrar-trabajovision`.
- Toda lógica nueva lleva **su test** (`python -m pytest test/...`).
- El **conjunto de test no se toca** hasta F6.1: ni para ajustar umbrales ni para elegir el modelo.
- Datos, vídeos y modelos van **solo al Drive**, nunca a git.
- Una **reunión de 15 minutos** después de cada clase: qué he hecho, qué voy a hacer y qué me bloquea.
