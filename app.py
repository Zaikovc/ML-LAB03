#!/usr/bin/env python3
"""Interfaz web: una foto de TEST recorre el pipeline ganador (embedding + ensamble).

Uso (con el entorno conda activado, después de `python main.py experimentos`):

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from src.config import ENSAMBLES, ESTRATEGIAS, ETIQUETAS, REPRESENTACIONES
from src.interfaz.servicio import ServicioReconocimiento

st.set_page_config(page_title="Ensambles faciales", layout="wide")


@st.cache_resource(show_spinner="Cargando la base y su partición 75/25...")
def obtener_servicio(dataset: str) -> ServicioReconocimiento:
    return ServicioReconocimiento(dataset)


def main() -> None:
    st.title("Reconocimiento de rostros con ensambles")

    with st.sidebar:
        st.header("Modelo")
        dataset = st.radio("Base", options=["olivetti", "lfw"], format_func=ETIQUETAS.get)
        representacion = st.radio(
            "Representación", options=list(REPRESENTACIONES), format_func=_etiqueta_rep
        )
        ensamble = st.radio("Ensamble", options=list(ENSAMBLES), format_func=ETIQUETAS.get)
        estrategia = st.radio(
            "Búsqueda de hiperparámetros",
            options=list(ESTRATEGIAS),
            format_func=lambda e: {"grid": "GridSearchCV (12)", "random": "RandomizedSearchCV (6)"}[e],
        )
        servicio = obtener_servicio(dataset)
        etiquetas = servicio.etiquetas_prueba()
        indice = st.selectbox(
            "Fotografía de TEST",
            options=range(len(etiquetas)),
            format_func=lambda i: etiquetas[i],
        )

    st.caption(
        f"{ETIQUETAS[dataset]}: {servicio.particion.images_test.shape[0]} fotografías de TEST "
        f"y {servicio.conjunto.n_clases} identidades. La foto elegida no participó en la "
        "búsqueda ni en el reajuste; el pipeline solo aplica transform y predict_proba."
    )

    with st.spinner("Cargando el pipeline ajustado en TRAIN..."):
        try:
            prediccion = servicio.predecir(indice, representacion, ensamble, estrategia)
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()

    columna_foto, columna_resultado = st.columns([1, 1.6], gap="large")
    with columna_foto:
        st.image(
            servicio.imagen_prueba(indice),
            caption=f"Identidad real: {prediccion.nombre_real}",
            clamp=True,
            width=260,
        )
        metricas = servicio.metricas(representacion, ensamble, estrategia)
        if metricas:
            st.markdown(
                f"**Macro-F1 CV** {metricas['f1_cv']:.3f} ± {metricas['de_cv']:.3f}  \n"
                f"**Macro-F1 TEST** {metricas['f1_test']:.3f} · "
                f"**Accuracy TEST** {metricas['accuracy_test']:.3f}  \n"
                f"**Búsqueda** {metricas['tiempo_busqueda_s']:.1f} s"
            )
        with st.expander("Hiperparámetros elegidos"):
            st.json(servicio.hiperparametros(representacion, ensamble, estrategia))

    with columna_resultado:
        if prediccion.acierto:
            st.success("Acierto: el pipeline identificó a la persona.")
        else:
            st.error("Error: el pipeline asignó otra identidad.")
        real, predicha, probabilidad = st.columns(3)
        real.markdown(f"**Identidad real**\n\n{prediccion.nombre_real}")
        predicha.markdown(f"**Identidad predicha**\n\n{prediccion.nombre_predicho}")
        probabilidad.markdown(f"**Probabilidad**\n\n{prediccion.probabilidad:.1%}")
        st.caption(prediccion.nota_probabilidad)

        st.subheader("Probabilidades por clase")
        tabla = pd.DataFrame(prediccion.probabilidades, columns=["identidad", "probabilidad"])
        st.bar_chart(tabla.head(10), x="identidad", y="probabilidad", horizontal=True, sort="-probabilidad")
        with st.expander(f"Las {len(tabla)} identidades"):
            st.dataframe(tabla, hide_index=True, width="stretch")


def _etiqueta_rep(nombre: str) -> str:
    return {"pca": "PCA (20)", "lda": "LDA (min(20, C−1))", "fisherfaces": "Fisherfaces (PCA 100 → LDA)"}[nombre]


main()
