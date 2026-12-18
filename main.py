#!/usr/bin/env python3
"""Orquestador de experimentos del LAB03 (punto de entrada).

Uso (con el entorno conda activado):

    python main.py olivetti       # 18 búsquedas en Olivetti, TEST, CSV y figuras
    python main.py lfw            # 18 búsquedas en LFW (≈ 1 h con n_jobs=1)
    python main.py experimentos   # ambas bases, una después de la otra
    python main.py figuras        # redibuja desde los CSV y pipelines guardados
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

# Permite `python main.py` sin instalar el paquete.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import PipelineEnsambles  # noqa: E402


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ensambles y búsqueda de hiperparámetros sobre embeddings faciales (LAB03).",
    )
    parser.add_argument(
        "etapa",
        choices=["olivetti", "lfw", "experimentos", "figuras"],
        help="Base a evaluar, ambas ('experimentos') o solo redibujar las figuras.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    pipeline = PipelineEnsambles()
    acciones = {
        "olivetti": lambda: pipeline.ejecutar("olivetti"),
        "lfw": lambda: pipeline.ejecutar("lfw"),
        "experimentos": pipeline.ejecutar_todo,
        "figuras": pipeline.regenerar_figuras,
    }
    acciones[args.etapa]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
