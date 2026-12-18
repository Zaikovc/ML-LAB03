# Laboratorio 03: ensambles y búsqueda de hiperparámetros

Pipeline académico para comparar **Random Forest**, **AdaBoost** y **Gradient Boosting** en el reconocimiento de rostros de **Olivetti** y **LFW**, con hiperparámetros elegidos por **GridSearchCV** y **RandomizedSearchCV**.

La pregunta de trabajo es si una fotografía nueva corresponde a una identidad ya conocida. El píxel no se compara directo: primero se obtiene un embedding lineal (PCA, LDA o Fisherfaces) y después un ensamble elige la identidad.

## Requisitos

- [Conda](https://docs.conda.io/) (Miniconda o Anaconda)
- Uso académico de Olivetti y LFW, con atribución a scikit-learn y a las fuentes originales de las fotografías

## Entorno conda

No use `pip install` ni `requirements.txt`. El entorno oficial es `environment.yml`. La única excepción es `deploy/requirements.txt`, que solo usa Streamlit Cloud.

```bash
conda env create -f environment.yml
conda activate lab03-ensambles-faciales
```

Para recrearlo:

```bash
conda env update -f environment.yml --prune
```

Los valores por defecto (semilla 42, 25 % de prueba, caché en `data/cache`) alcanzan para ejecutar el laboratorio. Si quiere cambiarlos:

```bash
cp .env.example .env
```

## Cómo ejecutar

Desde la raíz del repositorio, con el entorno activado:

```bash
python main.py olivetti       # 18 búsquedas; guarda tablas, figuras y modelos (≈ 10 min)
python main.py lfw            # las mismas 18 búsquedas en LFW (≈ 1 h)
python main.py experimentos   # Olivetti y después LFW
python main.py figuras        # redibuja las figuras sin volver a buscar
python -m unittest            # pruebas del protocolo, sin descargar datos
streamlit run app.py          # rostros de prueba con el pipeline elegido
```

La primera ejecución descarga Olivetti y LFW en `data/cache/`. Cada búsqueda recibe el pipeline completo (embedding + ensamble), así que en cada fold TRAIN aprende la media, las direcciones y el ensamble. TEST solo pasa por `predict` cuando terminan las 18 búsquedas.

`main.py` fija `OMP_NUM_THREADS=1` antes de importar NumPy para que los tiempos de Grid y Random sean comparables.

Salida esperada al cargar: Olivetti `N=400  C=40  H=64  W=64  train=300  test=100`; LFW `N=2773  C=50  H=62  W=47  train=2079  test=694`.

## Qué está implementado

| Módulo | Estado | Qué hace |
| --- | --- | --- |
| `src/datos/olivetti.py` y `division.py` | Curso | 400 fotos, 40 identidades, 64×64; split estratificado |
| `src/datos/lfw.py` | Grupo (LAB02) | Las 50 identidades más frecuentes con al menos 20 fotos |
| `src/embeddings/representaciones.py` | Grupo | PCA(20), LDA(min(20, C−1)) y Fisherfaces = PCA(100) → LDA |
| `src/clasificadores/ensambles.py` | Grupo | Random Forest, AdaBoost y Gradient Boosting con sus espacios de 12 combinaciones |
| `src/busqueda/` | Grupo | Folds comunes, GridSearchCV (12 candidatos) y RandomizedSearchCV (6) |
| `src/evaluacion/registro.py` | Grupo | Evaluación en TEST, CSV, confusiones y pipelines |
| `src/evaluacion/visualizacion.py` | Modificado | Figuras de CV, TEST, tiempo y errores |
| `src/interfaz/` y `app.py` | Modificado | Base, ensamble y búsqueda; foto de prueba, acierto y probabilidades |
| `tests/test_protocolo.py` | Grupo | Candidatos, folds y ajuste sin fuga |

Se eliminaron los extractores y la fábrica de SVM, k-NN y árbol del LAB02, junto con `EtapaPendienteAlumno`: ya no quedan etapas pendientes.

## Protocolo

- Semilla `42` y `test_size=0.25`, con `stratify=y`. Olivetti queda en 300/100 fotos y LFW en 2.079/694.
- `StratifiedKFold(3, shuffle=True, random_state=42)` dentro de TRAIN, con los mismos folds para las 18 búsquedas de cada base.
- Representaciones fijas: PCA(20, `svd_solver="full"`), LDA(min(20, C−1), `solver="svd"`) y Fisherfaces = PCA(100) → LDA.
- Espacios de 12 combinaciones, comunes a Grid y Random:
  - Random Forest: `n_estimators` {100, 200}, `max_depth` {10, 20, None}, `min_samples_leaf` {1, 2}; fijos `bootstrap=True` y `max_features="sqrt"`
  - AdaBoost: `n_estimators` {100, 200}, `learning_rate` {0.05, 0.1, 1.0}, `estimator__max_depth` {1, 2}; árbol base `DecisionTreeClassifier(random_state=42)`
  - Gradient Boosting: `n_estimators` {50, 100}, `learning_rate` {0.05, 0.1}, `max_depth` {1, 2, 3}; fijos `loss="log_loss"` y `subsample=1.0`
- `scoring` macro-F1 y accuracy, `refit="f1_macro"` y `n_jobs=1`. Random evalúa 6 candidatos con `random_state=42`.
- El ganador de cada base se elige por macro-F1 de CV; si hay empate, gana el menor tiempo. TEST no elige.

`data/resultados/<base>/` guarda `resumen_busquedas.csv` (una fila por representación, ensamble y búsqueda), los `cv_results_` en `cv/`, las confusiones en `confusion/`, `errores_por_identidad.csv`, `splits_y_folds.csv`, `mejor_pipeline.json` y `entorno.json`. Las figuras quedan en `figuras/`. Los pipelines, en `data/modelos/`. Esas salidas se regeneran y no se suben a Git, salvo `data/resultados/mejores_parametros.json`, que usa la interfaz publicada.

## Interfaz

`streamlit run app.py` muestra una fotografía del conjunto de prueba de Olivetti o LFW. En la barra se elige la base, la representación, el ensamble y la búsqueda. La pantalla indica si la identidad predicha coincide con la real y muestra la probabilidad de cada identidad.

Si falta el `.joblib`, el pipeline se ajusta solo con TRAIN usando `mejores_parametros.json`. Así funciona en Streamlit Cloud, que arranca desde `deploy/streamlit_app.py`.

No cargue fotografías personales. Los rostros son datos biométricos.

## Diseño en breve

`PipelineEnsambles` coordina:

1. `CargadorOlivetti` o `CargadorLFW`.
2. `DivisorEstratificado`, que deja cada identidad de test también en train.
3. `crear_folds`, una sola vez por base.
4. `EjecutorBusquedas`, que arma cada búsqueda con `FabricaRepresentaciones` y `FabricaEnsambles` y la ajusta solo con TRAIN.
5. `evaluar_en_test` y `RegistroResultados`, después de las 18 búsquedas.
6. `Visualizador` para F1, tiempos, candidatos, confusiones y ejemplos.
7. `ServicioReconocimiento`, que lee el mismo artefacto que guardó el orquestador.

## Ética

- El análisis es académico y no justifica vigilancia ni un rendimiento en poblaciones nuevas.
- Use Olivetti y LFW respetando sus condiciones y cite las fuentes.
- No incorpore fotografías personales sin autorización ni infiera atributos sensibles.
- Un acierto en este conjunto de prueba no demuestra que el sistema reconozca a otras personas.

## Estructura del repositorio

```
main.py                 Búsquedas, tablas y figuras
app.py                  Interfaz Streamlit
environment.yml         Entorno conda
deploy/                 Entrada y dependencias para Streamlit Cloud
src/pipeline.py         PipelineEnsambles
src/datos/              Olivetti y LFW
src/embeddings/         PCA, LDA y Fisherfaces
src/clasificadores/     Random Forest, AdaBoost y Gradient Boosting
src/busqueda/           Folds, GridSearchCV y RandomizedSearchCV
src/evaluacion/         Evaluación en TEST, registro y figuras
src/interfaz/           Predicción sobre el conjunto de prueba
tests/                  Pruebas del protocolo
data/                   Caché, modelos y CSV (generados)
figuras/                F1, tiempos, candidatos, confusiones y ejemplos
```
