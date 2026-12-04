# Aprendizaje automático con Python y scikit-learn

### Un libro práctico en cuadernos Jupyter: teoría, matemáticas y muchos ejemplos

Este repositorio es un **libro completo de aprendizaje automático** (*machine learning*) en español, escrito como una serie de 18 cuadernos de Jupyter. Cada capítulo combina:

* **teoría explicada con calma**: intuición primero, después las matemáticas (derivaciones, demostraciones cortas, fórmulas en LaTeX);
* **código ejecutable** con scikit-learn, NumPy, pandas y Matplotlib, con todas las salidas ya incluidas;
* **implementaciones desde cero** de los algoritmos principales (regresión lineal y logística, KNN, el mejor corte de un árbol, K-medias, *gradient boosting*, retropropagación…), comparadas con scikit-learn;
* **casos de estudio con datos reales** (casas de Saratoga, pingüinos, vinos, cáncer de mama, billetes falsos, disparos de cañón, municipios de México…);
* un **resumen** y **ejercicios con respuestas sugeridas** al final de cada capítulo.

Está organizado al estilo de un libro de texto y es el primero de una serie de tres:

1. **ML_Py_Libro** (este): aprendizaje automático con scikit-learn.
2. [DL_Py_Libro](https://github.com/gttealainctorw/DL_Py_Libro): aprendizaje profundo con Keras y TensorFlow.
3. [LLM_Py_Libro](https://github.com/gttealainctorw/LLM_Py_Libro): modelos de lenguaje y Transformers, hasta un mini-GPT entrenado desde cero.

## Índice

| # | Capítulo | Contenido principal |
|---|---|---|
| 1 | [El panorama del Machine Learning](C01_Panorama_del_Machine_Learning.ipynb) | Qué es el ML, tipos de aprendizaje, retos principales, primer modelo |
| 2 | [Un proyecto de principio a fin](C02_Proyecto_de_principio_a_fin.ipynb) | El flujo completo con las casas de Saratoga: exploración, muestreo estratificado, *pipelines*, validación cruzada, búsqueda de hiperparámetros, intervalo de confianza, guardar el modelo |
| 3 | [Entrenamiento, validación y prueba](C03_Entrenamiento_validacion_y_prueba.ipynb) | Generalización, sesgo-varianza (con derivación), validación cruzada y sus variantes, fugas de información |
| 4 | [Escalado de variables](C04_Escalado_de_variables.ipynb) | Estandarización, min-max, escalado robusto, transformaciones de potencia y cuantiles |
| 5 | [Variables categóricas](C05_Codificacion_de_variables_categoricas.ipynb) | One-hot, ordinal, *target encoding* con *cross-fitting*, variables cíclicas |
| 6 | [Valores faltantes](C06_Valores_faltantes.ipynb) | MCAR/MAR/MNAR, imputación simple, KNN e iterativa, indicadores de faltantes |
| 7 | [*Pipelines*](C07_Pipelines_y_preprocesamiento_reproducible.ipynb) | `Pipeline`, `ColumnTransformer`, transformadores propios, un predictor reutilizable |
| 8 | [Reducción de dimensionalidad: PCA](C08_Reduccion_de_dimensionalidad_PCA.ipynb) | Derivación de PCA (Rayleigh, SVD), varianza explicada, kernel PCA, t-SNE |
| 9 | [Regresión lineal y regularización](C09_Regresion_lineal_y_regularizacion.ipynb) | Ecuación normal, descenso de gradiente (lote, estocástico, mini-lote), polinomios, Ridge, Lasso, Elastic Net, diagnóstico de residuos |
| 10 | [Clasificación y su evaluación](C10_Clasificacion_y_evaluacion.ipynb) | Matriz de confusión, precisión/sensibilidad/F1, umbrales y costos, ROC y PR, multiclase, desbalance, calibración |
| 11 | [Regresión logística y softmax](C11_Regresion_logistica_y_softmax.ipynb) | Sigmoide, *odds*, máxima verosimilitud, entropía cruzada, implementación desde cero, regularización, softmax |
| 12 | [K vecinos más cercanos](C12_K_vecinos_mas_cercanos.ipynb) | Distancias, escalado, $k$ y sesgo-varianza, maldición de la dimensionalidad, árboles KD, búsqueda por similitud |
| 13 | [Árboles de decisión](C13_Arboles_de_decision.ipynb) | CART, Gini y entropía, poda por complejidad de costo, regresión, inestabilidad, importancia de variables |
| 14 | [Máquinas de vectores de soporte](C14_Maquinas_de_vectores_de_soporte.ipynb) | Margen máximo, margen suave, pérdida bisagra, problema dual, truco del kernel, SVR |
| 15 | [Ensambles y bosques aleatorios](C15_Aprendizaje_por_ensambles_y_bosques_aleatorios.ipynb) | Votación, *bagging*, OOB, bosques aleatorios, AdaBoost, *gradient boosting*, *stacking* |
| 16 | [K-medias](C16_Aprendizaje_no_supervisado_K_medias.ipynb) | Algoritmo de Lloyd, K-medias++, codo y silueta, segmentación de imágenes, aprendizaje semisupervisado |
| 17 | [DBSCAN y otros algoritmos de agrupamiento](C17_DBSCAN_y_otros_algoritmos_de_agrupamiento.ipynb) | DBSCAN, HDBSCAN, aglomerativo y dendrogramas, mezclas gaussianas y EM, métricas de evaluación |
| 18 | [Introducción a las redes neuronales](C18_Introduccion_a_las_redes_neuronales.ipynb) | Perceptrón, MLP, activaciones, aproximación universal, retropropagación desde cero, `MLPClassifier`, Keras |

### Rutas de lectura sugeridas

* **Curso completo**: capítulos 1 a 18 en orden.
* **Lo esencial en poco tiempo**: 1, 2, 3, 7, 9, 10, 11, 13, 15.
* **Solo aprendizaje no supervisado**: 4, 8, 16, 17.

## Cómo usar el libro

1. Instala Python 3.10 o posterior y las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

2. Abre los cuadernos con Jupyter (o VS Code, o Google Colab subiendo la carpeta completa con `data/`):

   ```bash
   jupyter lab
   ```

3. Los cuadernos ya incluyen sus salidas, así que puedes leerlos sin ejecutarlos. Para practicar, ejecútalos de arriba abajo (**Kernel → Restart & Run All**), modifica los ejemplos y resuelve los ejercicios antes de abrir las respuestas.

Todos los ejemplos usan semillas fijas, así que deberías obtener los mismos resultados (salvo pequeñas diferencias según la versión de las bibliotecas y el sistema operativo).

## Estructura del repositorio

```
ML_Py_Libro/
├── C01_...ipynb … C18_...ipynb   ← los capítulos (cuadernos con salidas)
├── fuentes/                       ← los capítulos en Markdown (fuente editable)
├── herramientas/construir.py      ← convierte las fuentes en cuadernos y los ejecuta
├── data/                          ← conjuntos de datos usados en el libro
└── requirements.txt
```

### Editar o reconstruir los capítulos

Los cuadernos se **generan** a partir de los archivos de `fuentes/`: el texto Markdown se convierte en celdas de texto y cada bloque ` ```python ` en una celda de código. Para modificar un capítulo, edita su fuente y reconstruye:

```bash
python herramientas/construir.py                  # regenera todos los cuadernos (sin ejecutar)
python herramientas/construir.py --ejecutar       # regenera y ejecuta todos (guarda las salidas)
python herramientas/construir.py C11 --ejecutar   # solo el capítulo 11
```

El capítulo 2 guarda un modelo entrenado (`modelo_precios_saratoga.pkl`) en la carpeta raíz, como ejemplo de puesta en producción.

## Conjuntos de datos

| Carpeta / archivo | Descripción | Capítulos |
|---|---|---|
| `Saratoga/` | Casas de Saratoga, Nueva York: precio y características | 1, 2, 4, 5, 7, 9, 12, 13, 15, 18 |
| `pinguinos/` | Medidas de pingüinos de tres especies | 5, 6, 7, 11, 13 |
| `vinos/` | Análisis químico de vinos de tres variedades | 3, 4, 8, 9, 12, 14, 16, 17 |
| `cancer/`, `breast_cancer_dataset.csv` | Diagnóstico de tumores de mama (también vía `load_breast_cancer`) | 3, 7, 8, 10–13, 15 |
| `billetes/` | Autenticación de billetes a partir de imágenes | 10, 11, 14 |
| `disparos_mini/` | Disparos de un cañón: velocidad, ángulo y acierto | 14 |
| `iris_dataset.csv` | Las flores iris de Fisher | 1, 11, 12, 14, 18 |
| `diabetes/` | Progresión de la diabetes | 6, 9 y ejercicios de 10, 12–15, 18 |
| `ciudades_mex/` | Municipios y ciudades de México con coordenadas | 5, 7, 12, 16, 17 |
| `peliculas/` | Películas de 2014–2015 | 5 |
| `datos_*.csv` | Conjuntos pequeños para escalado, codificación y faltantes | 4, 5, 6, 7 |
| (`load_digits` de scikit-learn) | Dígitos escritos a mano de 8×8 píxeles | 1, 8, 10, 15–18 |

## Requisitos

* Python ≥ 3.10
* scikit-learn ≥ 1.6 (los cuadernos se verificaron con scikit-learn 1.9, pandas 3.1, NumPy 2.5 y Matplotlib 3.11)
* Ver `requirements.txt`.
