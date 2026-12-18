"""Evaluación en TEST y registro de la evidencia de cada búsqueda.

Se usa después de terminar las 18 búsquedas de una base: TEST no interviene en la
elección de hiperparámetros. Cada pipeline ganador solo hace ``predict``.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.busqueda.ejecutor import BusquedaTerminada
from src.busqueda.estrategias import Folds
from src.config import (
    DIR_RESULTADOS,
    METRICA_SELECCION,
    N_FOLDS,
    RANDOM_STATE,
    TEST_SIZE,
    dir_resultados,
    ruta_modelo,
)
from src.modelos import ConjuntoRostros, Particion


@dataclass
class EvaluacionTest:
    """Métricas de un pipeline ganador sobre el 25 % reservado."""

    fila: dict
    predicciones: np.ndarray
    matriz: np.ndarray
    por_identidad: pd.DataFrame


def evaluar_en_test(
    terminada: BusquedaTerminada, particion: Particion, conjunto: ConjuntoRostros
) -> EvaluacionTest:
    """Apéndice D de la guía: predecir sin reentrenar y resumir calidad y costo."""
    busqueda = terminada.busqueda
    inicio = perf_counter()
    pred = np.asarray(busqueda.predict(particion.X_test))
    tiempo_prediccion = perf_counter() - inicio

    etiquetas = np.arange(conjunto.n_clases)
    resultados = busqueda.cv_results_
    i = busqueda.best_index_
    n_candidatos = len(resultados["params"])
    fila = dict(
        dataset=terminada.dataset,
        embedding=terminada.representacion,
        algoritmo=terminada.ensamble,
        busqueda=terminada.estrategia,
        mejores_parametros=json.dumps(_sin_prefijo(busqueda.best_params_)),
        f1_cv=float(busqueda.best_score_),
        de_cv=float(resultados[f"std_test_{METRICA_SELECCION}"][i]),
        accuracy_cv=float(resultados["mean_test_accuracy"][i]),
        f1_train_cv=float(resultados[f"mean_train_{METRICA_SELECCION}"][i]),
        n_candidatos=n_candidatos,
        ajustes_cv=n_candidatos * N_FOLDS,
        tiempo_busqueda_s=terminada.tiempo_s,
        tiempo_prediccion_s=tiempo_prediccion,
        accuracy_test=float(accuracy_score(particion.y_test, pred)),
        f1_test=float(
            f1_score(particion.y_test, pred, average="macro", zero_division=0)
        ),
    )
    precision, recall, f1, soporte = precision_recall_fscore_support(
        particion.y_test, pred, labels=etiquetas, zero_division=0
    )
    por_identidad = pd.DataFrame(
        dict(
            dataset=terminada.dataset,
            embedding=terminada.representacion,
            algoritmo=terminada.ensamble,
            busqueda=terminada.estrategia,
            identidad=etiquetas,
            nombre=[conjunto.nombres_identidades[c] for c in etiquetas],
            n_test=soporte,
            errores=soporte - np.round(recall * soporte).astype(int),
            recall=recall,
            precision=precision,
            f1=f1,
        )
    )
    matriz = confusion_matrix(particion.y_test, pred, labels=etiquetas)
    return EvaluacionTest(fila, pred, matriz, por_identidad)


def _sin_prefijo(parametros: dict) -> dict:
    """``clasificador__max_depth`` → ``max_depth`` para leer la tabla."""
    return {k.split("__", 1)[1]: v for k, v in parametros.items()}


class RegistroResultados:
    """Escribe CSV, pipelines y metadatos de una base en ``data/``."""

    def __init__(self, conjunto: ConjuntoRostros, particion: Particion) -> None:
        self.conjunto = conjunto
        self.particion = particion
        self.carpeta = dir_resultados(conjunto.nombre)

    def guardar_splits(self, folds: Folds) -> Path:
        """Índice original de cada fotografía, su conjunto y su fold de validación."""
        filas = [
            dict(indice_original=int(idx), conjunto="test", fold_validacion=-1)
            for idx in self.particion.indices_test
        ]
        fold_de = np.full(self.particion.indices_train.size, -1)
        for f, (_, validacion) in enumerate(folds):
            fold_de[validacion] = f
        filas += [
            dict(indice_original=int(idx), conjunto="train", fold_validacion=int(f))
            for idx, f in zip(self.particion.indices_train, fold_de)
        ]
        ruta = self.carpeta / "splits_y_folds.csv"
        pd.DataFrame(filas).sort_values("indice_original").to_csv(ruta, index=False)
        return ruta

    def guardar_busqueda(self, terminada: BusquedaTerminada, evaluacion: EvaluacionTest) -> None:
        """cv_results_ completos, confusión en TEST y el pipeline ganador."""
        nombre = f"{terminada.representacion}_{terminada.ensamble}_{terminada.estrategia}"
        pd.DataFrame(terminada.busqueda.cv_results_).to_csv(
            self.carpeta / "cv" / f"{nombre}_cv.csv", index=False
        )
        pd.DataFrame(evaluacion.matriz).to_csv(
            self.carpeta / "confusion" / f"{nombre}_confusion.csv", index=False
        )
        joblib.dump(
            dict(
                pipeline=terminada.busqueda.best_estimator_,
                dataset=self.conjunto.nombre,
                representacion=terminada.representacion,
                ensamble=terminada.ensamble,
                estrategia=terminada.estrategia,
                mejores_parametros=terminada.busqueda.best_params_,
                random_state=RANDOM_STATE,
                test_size=TEST_SIZE,
                nombres=self.conjunto.nombres_identidades,
                alto=self.conjunto.alto,
                ancho=self.conjunto.ancho,
            ),
            ruta_modelo(
                self.conjunto.nombre,
                terminada.representacion,
                terminada.ensamble,
                terminada.estrategia,
            ),
        )

    def guardar_resumen(
        self, filas: list[dict], por_identidad: list[pd.DataFrame]
    ) -> Path:
        """Una fila por representación, ensamble y estrategia (18 por base)."""
        resumen = pd.DataFrame(filas)
        resumen.to_csv(self.carpeta / "resumen_busquedas.csv", index=False)
        pd.concat(por_identidad, ignore_index=True).to_csv(
            self.carpeta / "errores_por_identidad.csv", index=False
        )
        self._actualizar_mejores_parametros(resumen)
        self._unir_resumenes()
        return self.carpeta / "resumen_busquedas.csv"

    def guardar_entorno(self, tiempo_total_s: float) -> Path:
        """Equipo, versiones y semillas para poder comparar los tiempos."""
        info = dict(
            dataset=self.conjunto.nombre,
            n_fotografias=int(self.conjunto.X.shape[0]),
            n_identidades=self.conjunto.n_clases,
            alto=self.conjunto.alto,
            ancho=self.conjunto.ancho,
            n_train=int(self.particion.X_train.shape[0]),
            n_test=int(self.particion.X_test.shape[0]),
            random_state=RANDOM_STATE,
            test_size=TEST_SIZE,
            n_folds=N_FOLDS,
            tiempo_total_s=round(tiempo_total_s, 1),
            python=platform.python_version(),
            scikit_learn=sklearn.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
            sistema=platform.platform(),
            procesador=_procesador(),
        )
        ruta = self.carpeta / "entorno.json"
        ruta.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        return ruta

    def _actualizar_mejores_parametros(self, resumen: pd.DataFrame) -> None:
        """JSON pequeño (versionado) con los ganadores; la interfaz reajusta desde él."""
        ruta = DIR_RESULTADOS / "mejores_parametros.json"
        todo = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
        todo[self.conjunto.nombre] = {
            f"{f.embedding}_{f.algoritmo}_{f.busqueda}": json.loads(f.mejores_parametros)
            for f in resumen.itertuples()
        }
        ruta.write_text(json.dumps(todo, indent=2, sort_keys=True), encoding="utf-8")

    @staticmethod
    def _unir_resumenes() -> None:
        partes = [
            pd.read_csv(r) for r in sorted(DIR_RESULTADOS.glob("*/resumen_busquedas.csv"))
        ]
        pd.concat(partes, ignore_index=True).to_csv(
            DIR_RESULTADOS / "resumen_busquedas.csv", index=False
        )


def _procesador() -> str:
    try:
        for linea in Path("/proc/cpuinfo").read_text().splitlines():
            if linea.startswith("model name"):
                return linea.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()
