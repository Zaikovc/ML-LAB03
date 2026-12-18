"""Rutas y constantes compartidas del laboratorio.

Toda ruta se calcula desde la raíz del repositorio para que el pipeline
funcione igual si se ejecuta `python main.py` desde cualquier cwd.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Raíz del repositorio (un nivel sobre src/).
RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

DATA_DIR = RAIZ / "data"
DIR_RESULTADOS = DATA_DIR / "resultados"
DIR_MODELOS = DATA_DIR / "modelos"
DIR_FIGURAS = RAIZ / "figuras"

_cache = os.getenv("SKLEARN_DATA_HOME", "data/cache").strip() or "data/cache"
DIR_CACHE = Path(_cache) if Path(_cache).is_absolute() else RAIZ / _cache

RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.25"))

DATASETS = ("olivetti", "lfw")
REPRESENTACIONES = ("pca", "lda", "fisherfaces")
ENSAMBLES = ("rf", "ada", "gb")
ESTRATEGIAS = ("grid", "random")

# Dimensiones fijas: en este laboratorio solo se optimiza el ensamble.
D_PCA = 20
D_PCA_FISHERFACES = 100
D_LDA_MAX = 20

N_FOLDS = 3
N_ITER_RANDOM = 6
METRICA_SELECCION = "f1_macro"

ETIQUETAS = {
    "olivetti": "Olivetti",
    "lfw": "LFW",
    "pca": "PCA",
    "lda": "LDA",
    "fisherfaces": "Fisherfaces",
    "rf": "Random Forest",
    "ada": "AdaBoost",
    "gb": "Gradient Boosting",
    "grid": "Grid",
    "random": "Random",
}


def dir_resultados(dataset: str) -> Path:
    """Carpeta con los CSV de una base: resumen, cv_results_, confusiones y splits."""
    return DIR_RESULTADOS / dataset


def ruta_modelo(dataset: str, representacion: str, ensamble: str, estrategia: str) -> Path:
    """Pipeline ganador (embedding + ensamble) reajustado con todo TRAIN."""
    return DIR_MODELOS / f"{dataset}_{representacion}_{ensamble}_{estrategia}.joblib"


def asegurar_directorios(*datasets: str) -> None:
    """Crea caché, modelos, resultados y figuras si todavía no existen."""
    for ruta in (DIR_CACHE, DIR_MODELOS, DIR_RESULTADOS, DIR_FIGURAS):
        ruta.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        for sub in ("cv", "confusion"):
            (dir_resultados(dataset) / sub).mkdir(parents=True, exist_ok=True)
