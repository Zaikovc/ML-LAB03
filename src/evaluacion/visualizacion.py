"""Figuras del LAB03: calidad, costo, candidatos, confusión y errores.

Todas se generan desde los CSV de ``data/resultados``; así se pueden repetir con
``python main.py figuras`` sin volver a ejecutar las búsquedas.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from src.config import (
    DIR_FIGURAS,
    ENSAMBLES,
    ETIQUETAS,
    REPRESENTACIONES,
)

COLOR = {"grid": "#257de0", "random": "#f47230"}
TINTA = "#191919"
TINTA_2 = "#666666"
GRILLA = "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": TINTA_2,
        "axes.labelcolor": TINTA,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TINTA_2,
        "ytick.color": TINTA_2,
        "legend.frameon": False,
    }
)


def _combo(fila) -> str:
    return f"{ETIQUETAS[fila.embedding]}\n{_corto(fila.algoritmo)}"


def _corto(ensamble: str) -> str:
    return {"rf": "RF", "ada": "AdaBoost", "gb": "GB"}[ensamble]


def _ordenar(resumen: pd.DataFrame) -> pd.DataFrame:
    orden_rep = {r: i for i, r in enumerate(REPRESENTACIONES)}
    orden_ens = {e: i for i, e in enumerate(ENSAMBLES)}
    return resumen.assign(
        _r=resumen["embedding"].map(orden_rep), _e=resumen["algoritmo"].map(orden_ens)
    ).sort_values(["_r", "_e", "busqueda"])


class Visualizador:
    """Guarda las figuras que usa el informe en ``figuras/``."""

    def __init__(self, directorio: Path = DIR_FIGURAS) -> None:
        self.directorio = directorio
        self.directorio.mkdir(parents=True, exist_ok=True)

    def f1_test(self, resumen: pd.DataFrame) -> Path:
        """Macro-F1 TEST por representación × ensamble, una fila por base."""
        datasets = [d for d in ("olivetti", "lfw") if d in set(resumen["dataset"])]
        fig, ejes = plt.subplots(
            len(datasets), 2, figsize=(7.0, 2.6 * len(datasets)), squeeze=False
        )
        for fila_ax, dataset in zip(ejes, datasets):
            for ax, estrategia in zip(fila_ax, ("grid", "random")):
                sub = resumen[(resumen.dataset == dataset) & (resumen.busqueda == estrategia)]
                tabla = (
                    sub.pivot(index="embedding", columns="algoritmo", values="f1_test")
                    .reindex(index=list(REPRESENTACIONES), columns=list(ENSAMBLES))
                )
                ax.imshow(tabla.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
                for i in range(tabla.shape[0]):
                    for j in range(tabla.shape[1]):
                        v = tabla.values[i, j]
                        ax.text(
                            j, i, f"{v:.3f}", ha="center", va="center",
                            color="white" if v > 0.6 else TINTA, fontsize=9,
                        )
                ax.set_xticks(range(3), [_corto(e) for e in ENSAMBLES])
                ax.set_yticks(range(3), [ETIQUETAS[r] for r in REPRESENTACIONES])
                ax.set_title(f"{ETIQUETAS[dataset]} · {ETIQUETAS[estrategia]}")
                ax.tick_params(length=0)
                for borde in ax.spines.values():
                    borde.set_visible(False)
        fig.suptitle("Macro-F1 en TEST del pipeline elegido por CV", fontsize=10)
        fig.tight_layout()
        return self._guardar(fig, "f1_test_por_combinacion.png")

    def tiempos(self, resumen: pd.DataFrame) -> Path:
        """Tiempo de búsqueda de Grid y Random para cada combinación."""
        return self._barras_pareadas(
            resumen,
            columna="tiempo_busqueda_s",
            etiqueta_y="Tiempo de búsqueda (s, escala log)",
            titulo="Costo de la búsqueda: 36 ajustes (Grid) frente a 18 (Random)",
            nombre="tiempo_busqueda.png",
            log=True,
        )

    def f1_cv(self, resumen: pd.DataFrame) -> Path:
        """Mejor macro-F1 de validación cruzada (± DE) de Grid y Random."""
        return self._barras_pareadas(
            resumen,
            columna="f1_cv",
            error="de_cv",
            etiqueta_y="Macro-F1 CV (media de 3 folds)",
            titulo="Calidad elegida en TRAIN: mejor candidato de cada búsqueda",
            nombre="f1_cv_grid_random.png",
        )

    def _barras_pareadas(
        self,
        resumen: pd.DataFrame,
        columna: str,
        etiqueta_y: str,
        titulo: str,
        nombre: str,
        error: str | None = None,
        log: bool = False,
    ) -> Path:
        datasets = [d for d in ("olivetti", "lfw") if d in set(resumen["dataset"])]
        fig, ejes = plt.subplots(
            len(datasets), 1, figsize=(7.0, 2.5 * len(datasets)), squeeze=False
        )
        ancho = 0.38
        for ax, dataset in zip(ejes[:, 0], datasets):
            sub = _ordenar(resumen[resumen.dataset == dataset])
            grid = sub[sub.busqueda == "grid"].reset_index(drop=True)
            azar = sub[sub.busqueda == "random"].reset_index(drop=True)
            x = np.arange(len(grid))
            for desplazamiento, datos, estrategia in (
                (-ancho / 2 - 0.01, grid, "grid"),
                (ancho / 2 + 0.01, azar, "random"),
            ):
                ax.bar(
                    x + desplazamiento,
                    datos[columna],
                    ancho,
                    yerr=datos[error] if error else None,
                    error_kw=dict(ecolor=TINTA_2, lw=0.8, capsize=2),
                    color=COLOR[estrategia],
                    label=ETIQUETAS[estrategia],
                    zorder=2,
                )
            ax.set_xticks(x, [_combo(f) for f in grid.itertuples()], fontsize=7.5)
            ax.set_ylabel(etiqueta_y, fontsize=8)
            ax.set_title(ETIQUETAS[dataset], loc="left")
            ax.grid(axis="y", color=GRILLA, zorder=0)
            if log:
                ax.set_yscale("log")
            else:
                ax.set_ylim(0, 1.05)
            ax.legend(ncols=2, loc="lower right", bbox_to_anchor=(1, 1), fontsize=8)
        fig.suptitle(titulo, fontsize=10)
        fig.tight_layout()
        return self._guardar(fig, nombre)

    def calidad_vs_costo(self, resumen: pd.DataFrame) -> Path:
        """Macro-F1 TEST frente al tiempo de búsqueda; una línea une Grid y Random."""
        datasets = [d for d in ("olivetti", "lfw") if d in set(resumen["dataset"])]
        fig, ejes = plt.subplots(1, len(datasets), figsize=(7.0, 3.0), squeeze=False)
        for ax, dataset in zip(ejes[0], datasets):
            sub = resumen[resumen.dataset == dataset]
            for (rep, alg), par in sub.groupby(["embedding", "algoritmo"]):
                par = par.set_index("busqueda")
                ax.plot(
                    par.loc[["grid", "random"], "tiempo_busqueda_s"],
                    par.loc[["grid", "random"], "f1_test"],
                    color=GRILLA, lw=1.2, zorder=1,
                )
            for estrategia in ("grid", "random"):
                puntos = sub[sub.busqueda == estrategia]
                ax.scatter(
                    puntos.tiempo_busqueda_s, puntos.f1_test, s=36,
                    color=COLOR[estrategia], edgecolor="white", linewidth=1.5,
                    label=ETIQUETAS[estrategia], zorder=2,
                    marker="o" if estrategia == "grid" else "s",
                )
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xlabel("Tiempo de búsqueda (s, escala log)")
            ax.set_ylabel("Macro-F1 TEST")
            ax.set_title(ETIQUETAS[dataset], loc="left")
            ax.grid(color=GRILLA, zorder=0)
            ax.legend(fontsize=8)
        fig.suptitle("Calidad frente a costo de cada búsqueda", fontsize=10)
        fig.tight_layout()
        return self._guardar(fig, "calidad_vs_costo.png")

    def candidatos(self, dataset: str, cv: dict[str, pd.DataFrame]) -> Path:
        """Los 12 candidatos de Grid (puntos) y los 6 que eligió Random (cuadros)."""
        fig, ax = plt.subplots(figsize=(7.0, 2.8))
        etiquetas = []
        for i, rep in enumerate(REPRESENTACIONES):
            for j, alg in enumerate(ENSAMBLES):
                k = i * 3 + j
                etiquetas.append(f"{ETIQUETAS[rep]}\n{_corto(alg)}")
                grid = cv.get(f"{rep}_{alg}_grid")
                azar = cv.get(f"{rep}_{alg}_random")
                if grid is None or azar is None:
                    continue
                ax.scatter(
                    np.full(len(grid), k - 0.12), grid.mean_test_f1_macro, s=14,
                    color=COLOR["grid"], alpha=0.85, zorder=2,
                    label="Grid (12 candidatos)" if k == 0 else None,
                )
                ax.scatter(
                    np.full(len(azar), k + 0.12), azar.mean_test_f1_macro, s=14,
                    marker="s", color=COLOR["random"], alpha=0.85, zorder=2,
                    label="Random (6 candidatos)" if k == 0 else None,
                )
        ax.set_xticks(range(len(etiquetas)), etiquetas, fontsize=7.5)
        ax.set_ylabel("Macro-F1 CV del candidato")
        ax.set_title(f"{ETIQUETAS[dataset]} · candidatos de cada búsqueda", loc="left")
        ax.grid(axis="y", color=GRILLA, zorder=0)
        ax.legend(fontsize=8, ncols=2, loc="lower right", bbox_to_anchor=(1, 1))
        fig.tight_layout()
        return self._guardar(fig, f"candidatos_{dataset}.png")

    def confusion(self, matriz: np.ndarray, dataset: str, titulo: str) -> Path:
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        imagen = ax.imshow(matriz, cmap="Blues")
        ax.set_xlabel("Identidad predicha")
        ax.set_ylabel("Identidad real")
        ax.set_title(titulo, fontsize=9)
        fig.colorbar(imagen, ax=ax, fraction=0.046, label="Fotografías de TEST")
        fig.tight_layout()
        return self._guardar(fig, f"confusion_{dataset}_mejor.png")

    def errores_por_identidad(self, por_identidad: pd.DataFrame, dataset: str, titulo: str) -> Path:
        """Recall de cada identidad en TEST, ordenado; el ancho de barra es fijo."""
        datos = por_identidad.sort_values(["recall", "n_test"]).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(7.0, 2.6))
        ax.bar(range(len(datos)), datos.recall, 0.8, color=COLOR["grid"], zorder=2)
        ax.set_xlim(-0.6, len(datos) - 0.4)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([])
        ax.set_xlabel(f"Identidades ordenadas por recall ({len(datos)})")
        ax.set_ylabel("Recall en TEST")
        ax.set_title(titulo, loc="left", fontsize=9)
        ax.grid(axis="y", color=GRILLA, zorder=0)
        peores = datos.head(3)
        for fila in peores.itertuples():
            ax.annotate(
                f"{fila.nombre}\n{fila.n_test - fila.errores}/{fila.n_test}",
                (fila.Index, fila.recall), xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=6.5, color=TINTA,
            )
        fig.tight_layout()
        return self._guardar(fig, f"errores_identidad_{dataset}.png")

    def ejemplos(
        self,
        imagenes: list[np.ndarray],
        titulos: list[str],
        probabilidades: list[list[tuple[str, float]]],
        dataset: str,
    ) -> Path:
        """Foto de TEST → probabilidades de las cinco identidades más probables."""
        n = len(imagenes)
        fig, ejes = plt.subplots(
            n, 2, figsize=(7.0, 1.9 * n), gridspec_kw=dict(width_ratios=[1, 2.6]),
            squeeze=False,
        )
        for (ax_img, ax_bar), imagen, titulo, top in zip(ejes, imagenes, titulos, probabilidades):
            ax_img.imshow(imagen, cmap="gray")
            ax_img.set_title(titulo, fontsize=8)
            ax_img.axis("off")
            nombres = [n for n, _ in top][::-1]
            valores = [v for _, v in top][::-1]
            ax_bar.barh(range(len(top)), valores, 0.7, color=COLOR["grid"], zorder=2)
            ax_bar.set_yticks(range(len(top)), nombres, fontsize=7.5)
            ax_bar.set_xlim(0, 1)
            ax_bar.set_xlabel("Probabilidad (predict_proba)", fontsize=8)
            ax_bar.grid(axis="x", color=GRILLA, zorder=0)
            for i, v in enumerate(valores):
                ax_bar.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=7, color=TINTA)
        fig.tight_layout()
        return self._guardar(fig, f"ejemplos_{dataset}.png")

    def _guardar(self, fig: plt.Figure, nombre: str) -> Path:
        ruta = self.directorio / nombre
        fig.savefig(ruta, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return ruta
