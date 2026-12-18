"""Orquestación del LAB03: 18 búsquedas por base, evaluación en TEST y figuras."""

from __future__ import annotations

import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from src.busqueda.ejecutor import EjecutorBusquedas
from src.busqueda.estrategias import crear_folds
from src.clasificadores.ensambles import FabricaEnsambles
from src.config import (
    DIR_RESULTADOS,
    ETIQUETAS,
    asegurar_directorios,
    dir_resultados,
    ruta_modelo,
)
from src.datos.division import DivisorEstratificado
from src.datos.lfw import CargadorLFW
from src.datos.olivetti import CargadorOlivetti
from src.evaluacion.registro import RegistroResultados, evaluar_en_test
from src.evaluacion.visualizacion import Visualizador
from src.modelos import ConjuntoRostros, Particion

CARGADORES = {"olivetti": CargadorOlivetti, "lfw": CargadorLFW}


def cargar_y_dividir(dataset: str) -> tuple[ConjuntoRostros, Particion]:
    """Misma carga y mismo split (semilla 42, 75/25 estratificado) en todo el proyecto."""
    conjunto = CARGADORES[dataset]().cargar()
    return conjunto, DivisorEstratificado().dividir(conjunto)


def elegir_mejor(resumen: pd.DataFrame) -> pd.Series:
    """Ganador por macro-F1 de CV; el empate lo decide el menor tiempo. TEST no interviene."""
    orden = resumen.sort_values(["f1_cv", "tiempo_busqueda_s"], ascending=[False, True])
    return orden.iloc[0]


class PipelineEnsambles:
    """Coordina carga, split, folds, búsquedas, evaluación en TEST y figuras."""

    def __init__(
        self,
        ejecutor: EjecutorBusquedas | None = None,
        visualizador: Visualizador | None = None,
    ) -> None:
        self.ejecutor = ejecutor or EjecutorBusquedas()
        self.visualizador = visualizador or Visualizador()

    def ejecutar(self, dataset: str) -> pd.DataFrame:
        print(f"== {ETIQUETAS[dataset]}: 3 representaciones × 3 ensambles × 2 búsquedas ==")
        inicio_total = perf_counter()
        asegurar_directorios(dataset)
        conjunto, particion = cargar_y_dividir(dataset)
        print(
            f"N={conjunto.X.shape[0]}  C={conjunto.n_clases}  "
            f"H={conjunto.alto}  W={conjunto.ancho}  "
            f"train={particion.X_train.shape[0]}  test={particion.X_test.shape[0]}"
        )
        registro = RegistroResultados(conjunto, particion)
        folds = crear_folds(particion.X_train, particion.y_train)
        registro.guardar_splits(folds)

        terminadas = self.ejecutor.ejecutar(dataset, particion, conjunto.n_clases, folds)
        filas, por_identidad = [], []
        for terminada in terminadas:
            evaluacion = evaluar_en_test(terminada, particion, conjunto)
            registro.guardar_busqueda(terminada, evaluacion)
            filas.append(evaluacion.fila)
            por_identidad.append(evaluacion.por_identidad)
        ruta = registro.guardar_resumen(filas, por_identidad)
        registro.guardar_entorno(perf_counter() - inicio_total)
        resumen = pd.DataFrame(filas)
        self._imprimir(resumen)
        print(f"Resumen guardado en {ruta}")

        self._figuras_base(dataset, conjunto, particion)
        self._figuras_globales()
        return resumen

    def ejecutar_todo(self) -> None:
        for dataset in CARGADORES:
            self.ejecutar(dataset)

    def regenerar_figuras(self) -> None:
        """Vuelve a dibujar desde los CSV y los pipelines guardados, sin buscar."""
        for dataset in CARGADORES:
            if (dir_resultados(dataset) / "resumen_busquedas.csv").exists():
                conjunto, particion = cargar_y_dividir(dataset)
                self._figuras_base(dataset, conjunto, particion)
        self._figuras_globales()

    def _figuras_globales(self) -> None:
        ruta = DIR_RESULTADOS / "resumen_busquedas.csv"
        if not ruta.exists():
            return
        resumen = pd.read_csv(ruta)
        for figura in (
            self.visualizador.f1_test(resumen),
            self.visualizador.f1_cv(resumen),
            self.visualizador.tiempos(resumen),
            self.visualizador.calidad_vs_costo(resumen),
        ):
            print(f"  figura {figura.name}")

    def _figuras_base(
        self, dataset: str, conjunto: ConjuntoRostros, particion: Particion
    ) -> None:
        carpeta = dir_resultados(dataset)
        resumen = pd.read_csv(carpeta / "resumen_busquedas.csv")
        cv = {
            ruta.name.removesuffix("_cv.csv"): pd.read_csv(ruta)
            for ruta in (carpeta / "cv").glob("*_cv.csv")
        }
        print(f"  figura {self.visualizador.candidatos(dataset, cv).name}")

        mejor = elegir_mejor(resumen)
        nombre = f"{mejor.embedding}_{mejor.algoritmo}_{mejor.busqueda}"
        titulo = (
            f"{ETIQUETAS[dataset]} · {ETIQUETAS[mejor.embedding]} + "
            f"{ETIQUETAS[mejor.algoritmo]} ({ETIQUETAS[mejor.busqueda]})"
        )
        matriz = pd.read_csv(carpeta / "confusion" / f"{nombre}_confusion.csv").values
        print(f"  figura {self.visualizador.confusion(matriz, dataset, titulo).name}")

        errores = pd.read_csv(carpeta / "errores_por_identidad.csv")
        errores = errores[
            (errores.embedding == mejor.embedding)
            & (errores.algoritmo == mejor.algoritmo)
            & (errores.busqueda == mejor.busqueda)
        ]
        print(f"  figura {self.visualizador.errores_por_identidad(errores, dataset, titulo).name}")

        bundle = joblib.load(
            ruta_modelo(dataset, mejor.embedding, mejor.algoritmo, mejor.busqueda)
        )
        figura = self._ejemplos(dataset, conjunto, particion, bundle)
        print(f"  figura {figura.name}")
        (carpeta / "mejor_pipeline.json").write_text(
            json.dumps(
                dict(
                    criterio="mayor macro-F1 CV; empate: menor tiempo de búsqueda",
                    embedding=mejor.embedding,
                    algoritmo=mejor.algoritmo,
                    busqueda=mejor.busqueda,
                    mejores_parametros=json.loads(mejor.mejores_parametros),
                    f1_cv=mejor.f1_cv,
                    f1_test=mejor.f1_test,
                    accuracy_test=mejor.accuracy_test,
                    nota_probabilidad=FabricaEnsambles().nota_probabilidad(mejor.algoritmo),
                ),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def _ejemplos(self, dataset, conjunto, particion, bundle):
        """Primer acierto y primer error del pipeline ganador en TEST."""
        pipeline = bundle["pipeline"]
        proba = pipeline.predict_proba(particion.X_test)
        clases = pipeline.classes_
        pred = clases[np.argmax(proba, axis=1)]
        aciertos = np.flatnonzero(pred == particion.y_test)
        errores = np.flatnonzero(pred != particion.y_test)
        elegidos = [int(i) for i in (aciertos[:1].tolist() + errores[:1].tolist())]
        nombres = conjunto.nombres_identidades
        imagenes, titulos, tops = [], [], []
        for i in elegidos:
            real, predicha = int(particion.y_test[i]), int(pred[i])
            estado = "acierto" if real == predicha else "error"
            imagenes.append(particion.images_test[i])
            titulos.append(
                f"TEST {i} · {estado}\nreal: {nombres[real]}\npredicho: {nombres[predicha]}"
            )
            orden = np.argsort(proba[i])[::-1][:5]
            tops.append([(nombres[int(clases[k])], float(proba[i, k])) for k in orden])
        return self.visualizador.ejemplos(imagenes, titulos, tops, dataset)

    @staticmethod
    def _imprimir(resumen: pd.DataFrame) -> None:
        columnas = [
            "embedding", "algoritmo", "busqueda", "f1_cv", "de_cv",
            "f1_test", "accuracy_test", "tiempo_busqueda_s", "tiempo_prediccion_s",
        ]
        with pd.option_context("display.width", 140):
            print(resumen[columnas].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
