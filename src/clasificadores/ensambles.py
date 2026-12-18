"""Random Forest, AdaBoost y Gradient Boosting con sus espacios de búsqueda."""

from __future__ import annotations

from sklearn.base import ClassifierMixin
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.tree import DecisionTreeClassifier

from src.config import ENSAMBLES, RANDOM_STATE

# Nombre del paso dentro del Pipeline; los hiperparámetros se dirigen a él.
PASO = "clasificador"

_ESPACIOS: dict[str, dict[str, list]] = {
    "rf": {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "min_samples_leaf": [1, 2],
    },
    "ada": {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1, 1.0],
        "estimator__max_depth": [1, 2],
    },
    "gb": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
        "max_depth": [1, 2, 3],
    },
}


class FabricaEnsambles:
    """Entrega un ensamble nuevo en cada llamada, listo para ``fit``."""

    def disponibles(self) -> tuple[str, ...]:
        return ENSAMBLES

    def crear(self, nombre: str) -> ClassifierMixin:
        """Clasificador nuevo con los parámetros fijos de la pauta."""
        if nombre == "rf":
            return RandomForestClassifier(
                bootstrap=True, max_features="sqrt", n_jobs=1, random_state=RANDOM_STATE
            )
        if nombre == "ada":
            return AdaBoostClassifier(
                estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
                random_state=RANDOM_STATE,
            )
        if nombre == "gb":
            return GradientBoostingClassifier(
                loss="log_loss", subsample=1.0, random_state=RANDOM_STATE
            )
        raise ValueError(f"Ensamble desconocido: {nombre}")

    def espacio(self, nombre: str) -> dict[str, list]:
        """Doce combinaciones por ensamble, comunes a Grid y a Random."""
        if nombre not in _ESPACIOS:
            raise ValueError(f"Ensamble desconocido: {nombre}")
        return {f"{PASO}__{clave}": list(v) for clave, v in _ESPACIOS[nombre].items()}

    def nota_probabilidad(self, nombre: str) -> str:
        """Qué significa el número que muestra la interfaz."""
        notas = {
            "rf": "Random Forest: promedio de las probabilidades de todos los árboles.",
            "ada": (
                "AdaBoost: se obtiene de los votos ponderados de los árboles. Sirve para "
                "ordenar identidades; no es una probabilidad calibrada."
            ),
            "gb": (
                "Gradient Boosting: softmax sobre la puntuación acumulada de cada identidad."
            ),
        }
        if nombre not in notas:
            raise ValueError(f"Ensamble desconocido: {nombre}")
        return notas[nombre]
