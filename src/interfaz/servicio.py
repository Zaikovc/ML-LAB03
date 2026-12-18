"""Reconocimiento sobre fotografías de TEST con los pipelines ganadores del LAB03."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.busqueda.estrategias import crear_pipeline
from src.clasificadores.ensambles import FabricaEnsambles
from src.config import (
    DIR_RESULTADOS,
    ENSAMBLES,
    ESTRATEGIAS,
    RANDOM_STATE,
    REPRESENTACIONES,
    TEST_SIZE,
    asegurar_directorios,
    dir_resultados,
    ruta_modelo,
)
from src.modelos import Prediccion
from src.pipeline import cargar_y_dividir


class ServicioReconocimiento:
    """Usa el mismo split y los mismos pipelines que ``main.py``. Nunca reajusta con TEST."""

    def __init__(self, dataset: str) -> None:
        asegurar_directorios()
        self.dataset = dataset
        self.conjunto, self.particion = cargar_y_dividir(dataset)
        self._memoria: dict[tuple[str, str, str], dict] = {}

    def etiquetas_prueba(self) -> list[str]:
        return [
            f"TEST {i} · {self._nombre(int(identidad))}"
            for i, identidad in enumerate(self.particion.y_test)
        ]

    def imagen_prueba(self, indice: int) -> np.ndarray:
        self._exigir_indice(indice)
        return self.particion.images_test[indice]

    def metricas(self, representacion: str, ensamble: str, estrategia: str) -> dict | None:
        """Fila del resumen (CV y TEST) si ``main.py`` ya se ejecutó en esta máquina."""
        ruta = dir_resultados(self.dataset) / "resumen_busquedas.csv"
        if not ruta.exists():
            return None
        resumen = pd.read_csv(ruta)
        fila = resumen[
            (resumen.embedding == representacion)
            & (resumen.algoritmo == ensamble)
            & (resumen.busqueda == estrategia)
        ]
        return None if fila.empty else fila.iloc[0].to_dict()

    def hiperparametros(self, representacion: str, ensamble: str, estrategia: str) -> dict:
        bundle = self._obtener_bundle(representacion, ensamble, estrategia)
        return {k.split("__", 1)[1]: v for k, v in bundle["mejores_parametros"].items()}

    def predecir(
        self, indice: int, representacion: str, ensamble: str, estrategia: str
    ) -> Prediccion:
        self._exigir_indice(indice)
        bundle = self._obtener_bundle(representacion, ensamble, estrategia)
        pipeline = bundle["pipeline"]
        x = self.particion.X_test[indice : indice + 1]
        probabilidad = np.asarray(pipeline.predict_proba(x)[0], dtype=float)
        clases = np.asarray(pipeline.classes_)
        ganador = int(np.argmax(probabilidad))
        predicha = int(clases[ganador])
        real = int(self.particion.y_test[indice])
        orden = np.argsort(probabilidad)[::-1]
        return Prediccion(
            indice=indice,
            identidad_real=real,
            identidad_predicha=predicha,
            nombre_real=self._nombre(real),
            nombre_predicho=self._nombre(predicha),
            probabilidad=float(probabilidad[ganador]),
            acierto=predicha == real,
            probabilidades=[
                (self._nombre(int(clases[i])), float(probabilidad[i])) for i in orden
            ],
            nota_probabilidad=FabricaEnsambles().nota_probabilidad(ensamble),
        )

    def _obtener_bundle(self, representacion: str, ensamble: str, estrategia: str) -> dict:
        if representacion not in REPRESENTACIONES or ensamble not in ENSAMBLES:
            raise ValueError(f"Combinación desconocida: {representacion}, {ensamble}")
        if estrategia not in ESTRATEGIAS:
            raise ValueError(f"Estrategia desconocida: {estrategia}")
        clave = (representacion, ensamble, estrategia)
        if clave not in self._memoria:
            ruta = ruta_modelo(self.dataset, *clave)
            bundle = joblib.load(ruta) if ruta.exists() else None
            if (
                bundle is None
                or bundle.get("random_state") != RANDOM_STATE
                or bundle.get("test_size") != TEST_SIZE
            ):
                bundle = self._reajustar(*clave)
            self._memoria[clave] = bundle
        return self._memoria[clave]

    def _reajustar(self, representacion: str, ensamble: str, estrategia: str) -> dict:
        """Sin el .joblib (por ejemplo, en la nube): reajusta en TRAIN con los
        hiperparámetros que eligió la búsqueda, guardados en mejores_parametros.json."""
        ruta = DIR_RESULTADOS / "mejores_parametros.json"
        todos = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
        sin_prefijo = todos.get(self.dataset, {}).get(f"{representacion}_{ensamble}_{estrategia}")
        if sin_prefijo is None:
            raise FileNotFoundError(
                f"No hay pipeline guardado ni hiperparámetros para {self.dataset}. "
                f"Ejecute antes `python main.py {self.dataset}`."
            )
        parametros = {f"clasificador__{k}": v for k, v in sin_prefijo.items()}
        pipeline = crear_pipeline(representacion, ensamble, self.conjunto.n_clases)
        pipeline.set_params(**parametros)
        pipeline.fit(self.particion.X_train, self.particion.y_train)
        bundle = dict(
            pipeline=pipeline,
            dataset=self.dataset,
            representacion=representacion,
            ensamble=ensamble,
            estrategia=estrategia,
            mejores_parametros=parametros,
            random_state=RANDOM_STATE,
            test_size=TEST_SIZE,
            nombres=self.conjunto.nombres_identidades,
            alto=self.conjunto.alto,
            ancho=self.conjunto.ancho,
        )
        joblib.dump(bundle, ruta_modelo(self.dataset, representacion, ensamble, estrategia))
        return bundle

    def _nombre(self, identidad: int) -> str:
        nombres = self.conjunto.nombres_identidades
        if 0 <= identidad < len(nombres):
            return nombres[identidad]
        return f"Identidad {identidad}"

    def _exigir_indice(self, indice: int) -> None:
        n = self.particion.images_test.shape[0]
        if indice < 0 or indice >= n:
            raise IndexError(f"La prueba {indice} no existe. Hay {n} fotografías de test.")
