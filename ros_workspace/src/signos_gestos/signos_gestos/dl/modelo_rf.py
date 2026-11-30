"""Construcción y combinación de datos del clasificador Random Forest."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier


def juntar_grabaciones(grabaciones):
    """Convierte grabaciones en matrices X e etiquetas y."""
    if not grabaciones:
        raise ValueError("No hay grabaciones para combinar")
    caracteristicas = np.vstack([grabacion[3] for grabacion in grabaciones])
    etiquetas = np.concatenate([
        [grabacion[0]] * len(grabacion[3])
        for grabacion in grabaciones
    ])
    return caracteristicas, etiquetas


def nuevo_modelo():
    """Crea el Random Forest usado por el entrenador."""
    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
