"""Representaciones del LAB03 como transformadores de scikit-learn.

Se entregan sin ajustar. Van dentro de un ``Pipeline`` junto al clasificador para
que cada fold vuelva a aprender medias y direcciones solo con su subtrain.
"""

from __future__ import annotations

from sklearn.base import TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.config import D_LDA_MAX, D_PCA, D_PCA_FISHERFACES, REPRESENTACIONES


class FabricaRepresentaciones:
    """Crea PCA, LDA o Fisherfaces sin ajustar, con las dimensiones fijas de la pauta."""

    def disponibles(self) -> tuple[str, ...]:
        return REPRESENTACIONES

    def crear(self, nombre: str, n_clases: int) -> TransformerMixin:
        """PCA(20), LDA(min(20, C−1)) o Fisherfaces = PCA(100) → LDA(min(20, C−1))."""
        if nombre == "pca":
            return PCA(n_components=D_PCA, svd_solver="full")
        if nombre == "lda":
            return LinearDiscriminantAnalysis(
                n_components=self.dimension_lda(n_clases), solver="svd"
            )
        if nombre == "fisherfaces":
            return Pipeline(
                [
                    ("pca", PCA(n_components=D_PCA_FISHERFACES, svd_solver="full")),
                    (
                        "lda",
                        LinearDiscriminantAnalysis(
                            n_components=self.dimension_lda(n_clases), solver="svd"
                        ),
                    ),
                ]
            )
        raise ValueError(f"Representación desconocida: {nombre}")

    @staticmethod
    def dimension_lda(n_clases: int) -> int:
        """LDA entrega como máximo C − 1 direcciones."""
        if n_clases < 2:
            raise ValueError("LDA necesita al menos dos identidades.")
        return min(D_LDA_MAX, n_clases - 1)
