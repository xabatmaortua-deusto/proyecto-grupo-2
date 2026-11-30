# División del dataset por persona

Responsable: Ainhoa (F1.4). Revisor: Xabier.

Este fichero fija qué personas entran en entrenamiento, validación y test.
La lista se decide antes de grabar y no se cambia al ver los resultados.

## Estado

La persona de test todavía no está decidida.

| Conjunto | Personas | Uso |
|---|---|---|
| Entrenamiento | Pendiente | Ajustar la vía clásica, entrenar el modelo DL y el Random Forest |
| Validación | Pendiente | Elegir hiperparámetros y comparar métodos durante el desarrollo |
| Test | Pendiente | Usar una sola vez en F6.1, después de cerrar umbrales y modelos |

## Reglas

- Las grabaciones se identifican con `<persona>_<fecha>`.
- Una grabación completa se mantiene dentro del mismo conjunto.
- No se mezclan grabaciones de una misma persona entre conjuntos.
- Los vídeos de las personas propuestas para test no se abren ni se usan para ajustar umbrales.
- Los vídeos anteriores con persona `desconocido` son solo datos de desarrollo.

## Al completar el dataset

Anotar una fila por persona con las grabaciones disponibles y el conjunto asignado:

| Persona | Luz | Grabaciones de letras | Grabaciones de palabras | Conjunto |
|---|---|---|---|---|
| | | | | |
