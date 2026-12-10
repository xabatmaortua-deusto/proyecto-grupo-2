# E1 - Evaluación final

## Objetivo

Comparar el rendimiento de la visión clásica y ResNet18
utilizando el mismo conjunto de test, reservado por personas.

La evaluación se realiza con los modelos, reglas y umbrales
definitivos, sin realizar ajustes sobre el conjunto de test.

## Implementación

- Evaluador: herramientas/evaluacion_final.py
- Pruebas: test/test_evaluacion_final.py

## Métricas

- Accuracy por fotograma.
- Tasa de rechazo de letras válidas.
- Tasa de falsas activaciones.
- Matrices de confusión.
- Resultados por letra, persona e iluminación.
- Acierto de palabras completas.

Cada vídeo se procesa una sola vez por método.
Las predicciones se reutilizan para calcular las métricas.

## Registro de sesiones

El evaluador utiliza un CSV separado por punto y coma:

persona;inicio;fin;luz

Las fechas se expresan en formato ISO y la iluminación
puede ser dia o artificial.

El registro debe obtenerse de las sesiones reales del dataset.

## Ejecución definitiva

Desde la raíz del paquete signos_gestos:

    python -m herramientas.evaluacion_final \
        --personas PERSONAS_TEST \
        --sesiones RUTA_SESIONES_CSV \
        --modelo RUTA_MODELO_DEFINITIVO \
        --confirmar-test

Se deben sustituir las rutas y personas por las definitivas.

## Protecciones

- Rechazo de modelos provisionales.
- Comprobación de la división train, validation y test.
- Comprobación de que no existe solapamiento entre personas.
- Validación de las sesiones y condiciones de iluminación.
- Comprobación de la presencia de todas las clases por persona y luz.
- Confirmación explícita de la evaluación final.
- No sobrescritura de carpetas de resultados existentes.

## Resultados

Los resultados se generan en docs/figuras/evaluacion_final/
en formato CSV y PNG.

## Validación de la implementación

- 28 pruebas propias de E1 superadas.
- 103 pruebas de regresión anteriores superadas.
- 131 pruebas superadas en total.
- Prueba integral con reconocedores simulados.
- Rechazo del modelo provisional comprobado desde terminal.

Estas pruebas validan el evaluador, no el rendimiento real
de los modelos definitivos.

## Estado y trabajo pendiente

La evaluación de manos está implementada y probada
mediante datos sintéticos y reconocedores simulados.

Queda pendiente:

- Dataset y división definitiva por personas.
- Registro real de sesiones.
- Entrenamiento definitivo de ResNet18.
- Confirmar la independencia del test respecto al ajuste clásico.
- Incorporar el evaluador facial de K3.
- Ejecutar la evaluación definitiva.
- Interpretar e incorporar los resultados experimentales.

El conjunto de test definitivo no se ha utilizado durante
el desarrollo de esta herramienta.
