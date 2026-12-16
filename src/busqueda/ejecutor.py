"""Ejecuta las 18 búsquedas de una base usando solo TRAIN."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from time import perf_counter

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src.busqueda.estrategias import Folds, crear_busqueda
from src.config import ENSAMBLES, ESTRATEGIAS, REPRESENTACIONES
from src.modelos import Particion


@dataclass
class BusquedaTerminada:
    """Una búsqueda ya reajustada con todo TRAIN y el tiempo que costó."""

    dataset: str
    representacion: str
    ensamble: str
    estrategia: str
    busqueda: GridSearchCV | RandomizedSearchCV
    tiempo_s: float

    @property
    def clave(self) -> str:
        return f"{self.dataset}_{self.representacion}_{self.ensamble}_{self.estrategia}"


class EjecutorBusquedas:
    """3 representaciones × 3 ensambles × 2 estrategias con los mismos folds."""

    def ejecutar(
        self, dataset: str, particion: Particion, n_clases: int, folds: Folds
    ) -> list[BusquedaTerminada]:
        combinaciones = list(product(REPRESENTACIONES, ENSAMBLES, ESTRATEGIAS))
        terminadas: list[BusquedaTerminada] = []
        for i, (representacion, ensamble, estrategia) in enumerate(combinaciones, 1):
            busqueda = crear_busqueda(
                estrategia, representacion, ensamble, n_clases, folds
            )
            inicio = perf_counter()
            busqueda.fit(particion.X_train, particion.y_train)
            tiempo_s = perf_counter() - inicio
            terminadas.append(
                BusquedaTerminada(
                    dataset, representacion, ensamble, estrategia, busqueda, tiempo_s
                )
            )
            print(
                f"  [{i:2}/{len(combinaciones)}] {representacion:11} {ensamble:3} "
                f"{estrategia:6} macro-F1 CV={busqueda.best_score_:.3f}  {tiempo_s:7.1f}s",
                flush=True,
            )
        return terminadas
