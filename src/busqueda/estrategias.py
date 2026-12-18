"""GridSearchCV y RandomizedSearchCV bajo el mismo protocolo."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline

from src.clasificadores.ensambles import PASO, FabricaEnsambles
from src.config import METRICA_SELECCION, N_FOLDS, N_ITER_RANDOM, RANDOM_STATE
from src.embeddings.representaciones import FabricaRepresentaciones

Folds = list[tuple[np.ndarray, np.ndarray]]


def crear_folds(X_train: np.ndarray, y_train: np.ndarray) -> Folds:
    """Índices fijos de los folds. Los comparten todas las búsquedas de una base."""
    division = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return list(division.split(X_train, y_train))


def crear_pipeline(representacion: str, ensamble: str, n_clases: int) -> Pipeline:
    """Píxeles → embedding → ensamble, todo sin ajustar.

    La búsqueda recibe el pipeline completo y no un embedding ya calculado. Así las
    fotografías de validación no influyen en las medias ni en las direcciones.
    """
    return Pipeline(
        [
            ("embedding", FabricaRepresentaciones().crear(representacion, n_clases)),
            (PASO, FabricaEnsambles().crear(ensamble)),
        ]
    )


def crear_busqueda(
    estrategia: str,
    representacion: str,
    ensamble: str,
    n_clases: int,
    folds: Folds,
) -> GridSearchCV | RandomizedSearchCV:
    """Grid recorre los 12 candidatos; Random muestrea 6 del mismo espacio."""
    pipeline = crear_pipeline(representacion, ensamble, n_clases)
    espacio = FabricaEnsambles().espacio(ensamble)
    # n_jobs=1 para que los tiempos de ambas estrategias sean comparables.
    comun = dict(
        cv=folds,
        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
        refit=METRICA_SELECCION,
        n_jobs=1,
        return_train_score=True,
        error_score="raise",
    )
    if estrategia == "grid":
        return GridSearchCV(pipeline, espacio, **comun)
    if estrategia == "random":
        return RandomizedSearchCV(
            pipeline, espacio, n_iter=N_ITER_RANDOM, random_state=RANDOM_STATE, **comun
        )
    raise ValueError(f"Estrategia desconocida: {estrategia}")
