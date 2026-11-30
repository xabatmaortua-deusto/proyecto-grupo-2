# Guía: calibrar la cámara ELP y colocar los ArUco

Paso a paso de la lista "ArUco y calibración de la cámara (B1)" de [`PLAN_FICHAS.md`](PLAN_FICHAS.md).
Todo se hace en **Windows, en PowerShell**, con la cámara ELP conectada por USB al portátil. Los programas son
los de clase, en [`herramientas/aruco/`](../herramientas/aruco/README.md).

## Qué hace falta

- Portátil con Windows, con el repo clonado y Python 3.
- Cámara **ELP** con su cable USB y el **trípode**.
- La hoja `herramientas/aruco/arucos_calibracion_A4.pdf` impresa (paso 2), un **cartón** del tamaño de un folio
  y pegamento o cinta.
- **Regla**, **tijeras** y la **bandeja**.

Lo ideal es hacerlo **en el laboratorio, con la cámara donde estará en la demo**. Si luego cambian la altura, el
enfoque o la luz, hay que repetir parte de los pasos.

---

## Paso 0 · Abrir la terminal y preparar Python

1. Pulsa la **tecla Windows**, escribe `PowerShell` y ábrelo.
2. Entra en la carpeta de ArUco del repo. Cambia `RUTA_DEL_REPO` por donde tengas clonado `proyecto-grupo-2`:
   ```powershell
   cd "RUTA_DEL_REPO\proyecto-grupo-2\herramientas\aruco"
   ```
   Un truco: en el Explorador de Windows, entra en la carpeta `herramientas\aruco`, haz clic en la barra de
   direcciones de arriba, copia la ruta y pégala entre las comillas.
3. **Solo la primera vez**, instala lo que necesitan los programas:
   ```powershell
   python -m pip install "opencv-python>=4.7" numpy scipy
   ```
   Si dice que `python` no existe, prueba con `py` en lugar de `python` en todos los comandos de la guía.

Si cierras la ventana, al abrir otra repite el punto 2.

---

## Paso 1 · Saber qué número tiene la cámara

1. Conecta la ELP por USB.
2. Ejecuta:
   ```powershell
   python capturar.py --list-cams
   ```
3. Sale algo así:
   ```
     cámara 0: 640x480
     cámara 1: 640x480
   ```
   Una es la webcam del portátil y otra la ELP. Para saber cuál es la ELP: desconéctala, vuelve a ejecutar el
   comando y mira qué número desaparece. Vuelve a conectarla.
4. **Apunta el número.** En la guía se usa `1`: si el tuyo es otro, cámbialo en todos los comandos.

---

## Paso 2 · Imprimir y preparar la hoja

1. Abre `herramientas\aruco\arucos_calibracion_A4.pdf` e imprímelo con **"Tamaño real" / "100 %"**.
   **No** marques "Ajustar a página".
2. Comprueba con la regla:
   - la **regla dibujada en la hoja** mide **100 mm**;
   - **cada cuadrado negro** (cada ArUco) mide **80 mm** de lado.

   Si no, la impresora ha escalado la hoja: vuelve a imprimir.
3. Pega la hoja **entera** en el cartón, bien plana. **Todavía no recortes nada.**

---

## Paso 3 · Poner la cámara en su sitio

1. ELP en el trípode, **a la altura y en la posición de la demo**, mirando hacia abajo a la mesa.
2. Desde aquí, **no muevas la cámara ni la desenchufes** hasta terminar el paso 6 (al desenchufarla puede volver
   a los ajustes automáticos).

---

## Paso 4 · Ajustar la cámara (enfoque, exposición y color)

1. Pon la hoja sobre la mesa, debajo de la cámara, donde irá la bandeja.
2. Ejecuta:
   ```powershell
   python ajustar_camara.py 1
   ```
3. En la terminal sale `Resolución: 3840x2160` (o la que sea). **Apúntala.**
4. Se abren tres ventanas (si no ves alguna, búscala en la barra de tareas):
   - **"Vista"**: la imagen entera con dos números arriba, **nitidez** y **quemado**.
   - **"Centro a tamaño real"**: un trozo del centro sin reducir, para ver bien el enfoque.
   - **El panel de ajustes de Windows**.
5. En el panel, pestaña **"Control de cámara"**:
   - **Foco**: quita **"Automático"** y mueve la barra despacio hasta que **nitidez** sea **lo más alta posible**.
     En la ventana del centro, los bordes de los ArUco tienen que verse nítidos. Si la barra de Foco sale gris, se
     enfoca **girando el anillo de la lente**; cuando esté, no lo toques más (mejor sujetarlo con cinta).
   - **Exposición**: quita **"Automático"** y bájala hasta que **quemado** salga **en verde** (menos de 0,5 %).
     El papel tiene que verse blanco, no brillante.
6. Pestaña **"Amplificador de procesamiento de vídeo"**:
   - **Balance de blancos**: quita **"Automático"** y deja el papel **blanco neutro** (ni azulado ni amarillento).
   - El resto, no lo toques.
7. **Apunta los valores** de Foco, Exposición y Balance de blancos: se usan los mismos en la sesión de fotos.
8. Pulsa **"Aceptar"** en el panel. Haz clic en la ventana "Vista" y pulsa **q** para cerrar
   (**p** vuelve a abrir el panel si lo has cerrado antes de tiempo).

---

## Paso 5 · Hacer unas 30 fotos de la hoja

1. Ejecuta:
   ```powershell
   python capturar.py --cam 1 --width 3840 --height 2160
   ```
2. En la terminal sale `Cámara 1: 3840x2160 -> ...`: tiene que ser la misma resolución del paso 4.
3. En la ventana, arriba, **"marcadores: N"** dice cuántos ArUco ve. Guarda solo cuando ponga **3 o 4**.
4. Para guardar: clic en la ventana y **ESPACIO**. Haz unas **30 fotos**, moviendo la hoja entre una y otra:
   - **plana** en el centro de la imagen (3-4 fotos);
   - **plana en cada esquina de la imagen** (2 en cada una): **lo más importante**, es donde la lente deforma más;
   - **inclinada** hacia un lado, el otro, delante y atrás (1-2 de cada);
   - **girada** sobre la mesa unos 30° y 90°;
   - **más cerca** (levantándola un poco) y **más lejos**.
5. En cada foto, la hoja **quieta** (si sale movida no sirve) y **sin dedos encima de los ArUco**.
6. Con unas 30, pulsa **q**. Las fotos quedan en `herramientas\aruco\capturas\` (no se suben a git; si se quieren
   guardar, a Drive).

---

## Paso 6 · Calibrar

1. Ejecuta:
   ```powershell
   python calibrar.py capturas
   ```
2. Primero dice cuántas fotos le han servido, p. ej. `27 imágenes útiles de 30 (3840x2160)`. Hacen falta
   **unas 15 o más**; si no, vuelve al paso 5.
3. Después saca una tabla. En la columna **"ajuste … px"**, el valor tiene que **bajar bastante** de la primera
   fila (sin corrección) a las siguientes (con corrección). En clase bajó de 1,3 px a 0,5 px.
4. Al final pone `Guardado ...calibracion_camara.json`: es **el resultado de la calibración**
   (queda en `herramientas\aruco\`).
5. **Haz una foto o copia de toda la tabla.**

Desde aquí ya se puede mover o desenchufar la cámara, pero **sin tocar el enfoque**. Si cambian el enfoque, la
resolución o la exposición, hay que repetir los pasos 4 a 6.

---

## Paso 7 · Recortar y pegar los ArUco en la bandeja

**Antes de pegar nada, decidir con robótica dónde va la bandeja**: tiene que quedar a menos de unos 40 cm de la
base del robot.

1. Recorta los 4 ArUco **dejando al menos 1 cm de papel blanco alrededor** de cada uno (sin ese borde blanco la
   cámara no los detecta bien).
2. Pégalos en las esquinas de la bandeja, en este orden **visto desde la cámara** (el número está impreso debajo
   de cada uno en la hoja, "ID 0", "ID 1"...; fíjate antes de recortar):
   ```
    0 -------- 1
    |          |
    2 -------- 3
   ```
3. **Todos con el mismo giro que en la hoja**: si el texto "ID…" estaba debajo de cada uno, en la bandeja también.
4. **Planos, bien pegados y formando un rectángulo**: el 0 a la misma altura que el 1, y alineado con el 2.

---

## Paso 8 · Medir con la regla

Se mide de **centro a centro**. Truco: como los cuatro son iguales y con el mismo giro, es lo mismo que medir
**del borde izquierdo de uno al borde izquierdo del otro** (o de borde de arriba a borde de arriba).

1. **Ancho**: del ArUco **0** al **1**, en mm.
2. **Fondo**: del ArUco **0** al **2**, en mm.
3. Para comprobar que es un rectángulo: del **2** al **3** (igual que el ancho) y del **1** al **3** (igual que el
   fondo).
4. **Apunta las 4 medidas.**

---

## Paso 9 · Comprobar las medidas con la cámara

1. Bandeja bajo la cámara y **una foto**:
   ```powershell
   python capturar.py --cam 1 --width 3840 --height 2160
   ```
   **ESPACIO** una vez (con "marcadores: 4") y **q**. En la terminal sale el nombre, p. ej.
   `capturas\img_20261130_180501_123.png`.
2. Medir los ArUco en esa foto (pon el nombre que te haya salido; escribiendo `capturas\img_` y pulsando
   **Tab** se completa solo):
   ```powershell
   python medir_arucos.py --image capturas\img_20261130_180501_123.png --no-gui
   ```
3. Salen líneas como `0-1: 44.52 cm`, `0-2: 25.03 cm`... Usa la calibración del paso 6 automáticamente.
   **Compara con la regla**: tienen que coincidir con unos pocos mm de diferencia (ojo: aquí en **cm**, la regla
   en **mm**).

---

## Paso 10 · Qué pasar a Mikel

1. El fichero **`calibracion_camara.json`** de `herramientas\aruco\`.
2. La **tabla del paso 6** (foto o copia).
3. Las **4 medidas de regla** del paso 8.
4. Lo que sacó **`medir_arucos.py`** en el paso 9.
5. Los **valores de la cámara**: resolución, foco, exposición y balance de blancos.
6. La **foto de la bandeja** del paso 9.

Con eso se ponen `ANCHO_MM` y `FONDO_MM` en `bandeja.py`, la calibración en `signos_fichas` y se comprueba que la
bandeja se endereza bien.

---

## Si algo falla

- **`No se pudo abrir la cámara`**: el número no es el bueno (repite el paso 1) o la tiene abierta otro programa
  (cierra otras ventanas de la cámara, Teams, el navegador...).
- **`ModuleNotFoundError`** (falta `cv2`, `numpy` o `scipy`): repite el punto 3 del paso 0.
- **"marcadores" se queda en 0 o 1**: poca luz, desenfoque o reflejos sobre la hoja. Revisa el paso 4.
- **La resolución no sale 3840x2160**: apunta la que salga y usa siempre esa misma.
- **Cualquier error en rojo**: cópialo entero y pásaselo a Mikel.
