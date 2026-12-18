"""Comprueba el protocolo de la pauta sin descargar datos.

    python -m unittest
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import ParameterGrid

from src.busqueda.ejecutor import BusquedaTerminada
from src.busqueda.estrategias import crear_busqueda, crear_folds, crear_pipeline
from src.clasificadores.ensambles import FabricaEnsambles
from src.config import ENSAMBLES, REPRESENTACIONES
from src.datos.division import DivisorEstratificado
from src.evaluacion.registro import evaluar_en_test
from src.modelos import ConjuntoRostros


def datos_ficticios(n_clases: int = 5, por_clase: int = 36, p: int = 150):
    azar = np.random.default_rng(0)
    y = np.repeat(np.arange(n_clases), por_clase)
    centros = azar.normal(scale=2.0, size=(n_clases, p))
    return centros[y] + azar.normal(size=(y.size, p)), y


class TestProtocolo(unittest.TestCase):
    def test_cada_ensamble_tiene_doce_candidatos(self):
        for ensamble in ENSAMBLES:
            self.assertEqual(len(ParameterGrid(FabricaEnsambles().espacio(ensamble))), 12)

    def test_los_parametros_existen_en_el_pipeline(self):
        for representacion in REPRESENTACIONES:
            for ensamble in ENSAMBLES:
                disponibles = crear_pipeline(representacion, ensamble, 40).get_params()
                self.assertLessEqual(set(FabricaEnsambles().espacio(ensamble)), set(disponibles))

    def test_folds_estratificados_disjuntos_y_repetibles(self):
        X, y = datos_ficticios()
        folds = crear_folds(X, y)
        self.assertEqual(len(folds), 3)
        for subtrain, validacion in folds:
            self.assertEqual(np.intersect1d(subtrain, validacion).size, 0)
            self.assertEqual(set(np.bincount(y[validacion])), {12})
        for (_, a), (_, b) in zip(folds, crear_folds(X, y)):
            np.testing.assert_array_equal(a, b)

    def test_random_explora_seis_candidatos_de_la_misma_cuadricula(self):
        X, y = datos_ficticios()
        folds = crear_folds(X, y)
        with patch.dict(
            "src.clasificadores.ensambles._ESPACIOS",
            {"rf": {"n_estimators": [2, 3], "max_depth": [1, 2, 3], "min_samples_leaf": [1, 2]}},
        ):
            grid = crear_busqueda("grid", "pca", "rf", 5, folds).fit(X, y)
            azar = crear_busqueda("random", "pca", "rf", 5, folds).fit(X, y)
        candidatos_grid = grid.cv_results_["params"]
        candidatos_azar = azar.cv_results_["params"]
        self.assertEqual((len(candidatos_grid), len(candidatos_azar)), (12, 6))
        self.assertTrue(all(c in candidatos_grid for c in candidatos_azar))
        self.assertGreaterEqual(grid.best_score_, azar.best_score_)

    def test_el_embedding_solo_ve_el_subtrain_de_cada_fold(self):
        X, y = datos_ficticios()
        folds = crear_folds(X, y)
        vistos: list[int] = []
        original = PCA._fit

        def espiar(self, X_fit, *args, **kwargs):
            vistos.append(X_fit.shape[0])
            return original(self, X_fit, *args, **kwargs)

        with patch.dict("src.clasificadores.ensambles._ESPACIOS", {"rf": {"n_estimators": [2]}}):
            with patch.object(PCA, "_fit", espiar):
                crear_busqueda("grid", "pca", "rf", 5, folds).fit(X, y)
        # Un ajuste por fold con 2/3 de TRAIN y un reajuste final con todo TRAIN.
        self.assertEqual(vistos, [120, 120, 120, 180])

    def test_test_solo_se_usa_para_predecir(self):
        X, y = datos_ficticios()
        conjunto = ConjuntoRostros(
            "ficticio", X.reshape(-1, 10, 15), X, y,
            [f"ID {c}" for c in range(5)], 10, 15,
        )
        particion = DivisorEstratificado().dividir(conjunto)
        folds = crear_folds(particion.X_train, particion.y_train)
        with patch.dict("src.clasificadores.ensambles._ESPACIOS", {"rf": {"n_estimators": [2]}}):
            busqueda = crear_busqueda("grid", "pca", "rf", 5, folds)
            busqueda.fit(particion.X_train, particion.y_train)
        terminada = BusquedaTerminada("ficticio", "pca", "rf", "grid", busqueda, 0.1)
        with patch.object(type(busqueda.best_estimator_), "fit", side_effect=AssertionError):
            evaluacion = evaluar_en_test(terminada, particion, conjunto)
        self.assertEqual(evaluacion.matriz.sum(), particion.y_test.size)
        self.assertEqual(int(evaluacion.por_identidad.n_test.sum()), particion.y_test.size)
        self.assertEqual(evaluacion.fila["ajustes_cv"], 3)
        self.assertEqual(evaluacion.fila["mejores_parametros"], '{"n_estimators": 2}')


if __name__ == "__main__":
    unittest.main()
