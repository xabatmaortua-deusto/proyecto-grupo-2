# D1. Entrenamiento de ResNet18

## 1. Objetivo

Entrenar un modelo de reconocimiento de gestos mediante
transfer learning y fine-tuning de ResNet18, compatible
con el reconocedor desarrollado en D2.

## 2. Dataset provisional

Clases: A, B, L, O, V y W.

| Conjunto | Personas | Imágenes |
|---|---|---:|
| Entrenamiento | 1, 2, 3 y 4 | 23 |
| Validación | 5 | 6 |
| Test reservado | 6 y 7 | 12 |

La separación se realiza por personas para evitar fugas
de información entre los conjuntos.

El conjunto de test no se ha utilizado durante el
entrenamiento ni durante la selección del umbral.

Todavía no existen ejemplos disponibles de la clase `nada`.

## 3. Configuración experimental

- Arquitectura: ResNet18 preentrenada en ImageNet.
- Resolución de entrada: 224 × 224.
- Semilla: 42.
- Optimizador: Adam.
- Función de pérdida: CrossEntropyLoss.
- Batch size: 2.
- Normalización: media y desviación de ImageNet.
- Data augmentation: recortes, rotaciones y cambios de color,
  aplicados exclusivamente al entrenamiento.
- Early stopping: paciencia de 5 épocas.
- Selección del checkpoint: mayor accuracy de validación
  y, en caso de empate, menor pérdida de validación.

### Fase 1: entrenamiento de la cabeza

- Capas convolucionales congeladas.
- Entrenamiento exclusivo de la capa `fc`.
- Learning rate: 0.001.
- Épocas: 15.

### Fase 2: fine-tuning

- Recuperación del mejor checkpoint de la fase anterior.
- Descongelación de `layer4` y entrenamiento de `fc`.
- Learning rate: 0.0001.
- Épocas: 10.

## 4. Resultados

| Métrica | Cabeza | Fine-tuning |
|---|---:|---:|
| Mejor época global | 15 | 20 |
| Accuracy de validación | 50.00% | 66.67% |
| Pérdida de validación | 1.290 | 0.562 |

Métricas finales de validación:

- Accuracy: 0.667.
- Precision macro: 0.500.
- Recall macro: 0.667.
- F1-score macro: 0.556.

El entrenamiento terminó tras 25 épocas y se seleccionaron
los pesos correspondientes a la época 20 mediante checkpoint.

A partir de esa época se observaron indicios de sobreajuste,
con una reducción de la pérdida de entrenamiento y un
incremento de la pérdida de validación.

## 5. Umbral de confianza

Se seleccionó provisionalmente un umbral de 0.60, maximizando
el número de letras correctas aceptadas sin aceptar predicciones
incorrectas entre los umbrales considerados en validación.

| Letra real | Predicción | Confianza | Salida final |
|---|---|---:|---|
| A | O | 39.16% | ? |
| B | B | 98.50% | B |
| L | L | 85.44% | L |
| O | O | 99.57% | O |
| V | V | 62.18% | V |
| W | V | 59.32% | ? |

Resultados aplicando el umbral:

- Predicciones correctas aceptadas: 4.
- Predicciones incorrectas aceptadas: 0.
- Predicciones rechazadas: 2.
- Cobertura: 66.67%.
- Acierto entre predicciones aceptadas: 100%.

El 100% de acierto entre predicciones aceptadas no
equivale a un 100% de accuracy global.

## 6. Archivos generados

Los resultados del entrenamiento provisional están disponibles
en la carpeta `Trabajo_Vision/D1_ResNet18_provisional`
del Drive compartido:

- `modelo_resnet_provisional.pt`
- `curvas_aprendizaje.png`
- `matriz_confusion.png`
- `metricas_validacion.txt`
- `historial_completo.npy`
- `mejor_modelo.json`
- `umbral.json`

La versión reentrenada el 12/12 con las fotos de la cámara ELP (84 % en el test,
ver `DATASET.md` §10.2) está en `Trabajo_Vision/D1_ResNet18_provisional_20261212`,
con los mismos archivos y un `LEEME.txt` con la separación de los datos y los resultados.

Los pesos y los datos experimentales no se incluyen en Git.

## 7. Integración y pruebas

Se ha comprobado correctamente:

- Carga del modelo mediante `cargar_red()`.
- Compatibilidad del formato del modelo con el reconocedor D2.
- Funcionamiento del umbral mediante `decidir()`.
- Tests de regresión: 103 superados.

## 8. Notebook de entrenamiento

El notebook `herramientas/entrenar.ipynb` incorpora el
procedimiento de entrenamiento y evaluación siguiendo
la metodología vista en clase.

Cada experimento genera una carpeta independiente en
`datos/experimentos_resnet/`, evitando sobrescribir los
resultados anteriores.

El notebook permite modificar los hiperparámetros, entrenar
el modelo, generar las curvas de aprendizaje, calcular las
métricas, seleccionar el umbral y exportar el modelo.

Se ha comprobado la sintaxis de las 12 celdas y el funcionamiento
de las celdas posteriores al entrenamiento, recuperando el mejor
checkpoint del experimento provisional.

Se han reproducido las métricas de validación, la selección
del umbral y la exportación del modelo.

El notebook actualizado todavía no se ha ejecutado completamente
desde cero. El entrenamiento original se realizó en dos fases
independientes desde la terminal.

## 9. Limitaciones y trabajo pendiente

Los resultados son provisionales debido al reducido número
de fotografías disponibles.

La ausencia de ejemplos de la clase `nada` impide evaluar
adecuadamente las falsas activaciones ante gestos desconocidos.

Será necesario revisar la división por personas, repetir el
entrenamiento y seleccionar nuevamente el umbral cuando
esté disponible el dataset completo.

La evaluación independiente queda reservada para la tarea E1.