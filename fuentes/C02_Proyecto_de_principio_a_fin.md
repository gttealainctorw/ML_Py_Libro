# Capítulo 2. Un proyecto de Machine Learning de principio a fin

En este capítulo te pondrás en los zapatos de un científico de datos recién contratado por una inmobiliaria. Tu primera misión: **construir un modelo que estime el precio de venta de una casa** a partir de sus características. Recorreremos, sin atajos, todas las etapas de un proyecto real:

1. Mirar el panorama general.
2. Obtener los datos.
3. Explorarlos y visualizarlos para ganar intuición.
4. Prepararlos para los algoritmos.
5. Seleccionar y entrenar varios modelos.
6. Afinar el mejor.
7. Evaluarlo una sola vez en el conjunto de prueba.
8. Presentar la solución, desplegarla y mantenerla.

Muchos conceptos aparecerán aquí por primera vez de forma práctica y se estudiarán a fondo en capítulos posteriores (escalado, codificación, pipelines, validación cruzada, bosques aleatorios…). No te preocupes si algo no queda claro del todo: la idea es ver **cómo encajan las piezas**.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 2.1 Mirar el panorama general

### Enmarcar el problema

La primera pregunta que hay que hacerle a quien pide el modelo es: **¿cuál es exactamente el objetivo de negocio?** Construir un modelo casi nunca es el fin en sí mismo. Supongamos que la respuesta es:

> "Nuestros valuadores tardan días en estimar el precio de cada casa y se equivocan con frecuencia en más de 20%. Queremos una estimación automática que sirva como **punto de partida** para el valuador y alimente un sistema que decide en qué casas invertir."

Esto nos dice mucho:

* El modelo es una pieza de un **sistema mayor** (un *pipeline* de datos). Sus predicciones alimentan otro componente.
* Existe una **solución actual** (los valuadores humanos) con un error de referencia: ~20%. Nuestro modelo debe mejorarlo.
* Los datos llegan como un archivo estático y no cambian rápido: un **aprendizaje por lotes** es suficiente.

Con esto ya podemos enmarcar el problema técnicamente: es un problema de **aprendizaje supervisado** (tenemos ejemplos etiquetados con su precio), de **regresión** (predecimos un número), más precisamente **regresión múltiple** (usamos varias características) y **univariada** (predecimos un solo valor por casa).

### Elegir una medida de desempeño

La medida típica para regresión es la **raíz del error cuadrático medio** (RMSE):

$$\text{RMSE}(X, h) = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(h(\mathbf{x}^{(i)}) - y^{(i)}\right)^2}$$

Nos dice, aproximadamente, cuánto se equivoca el sistema "típicamente", dando más peso a los errores grandes. Si hay muchos valores atípicos, puede preferirse el **error absoluto medio** (MAE):

$$\text{MAE}(X, h) = \frac{1}{n}\sum_{i=1}^{n}\left|h(\mathbf{x}^{(i)}) - y^{(i)}\right|$$

Ambas son formas de medir la **distancia** entre el vector de predicciones y el vector de valores reales:

* El RMSE corresponde a la **norma euclidiana** $\ell_2$, $\|\mathbf{v}\|_2 = \sqrt{\sum v_i^2}$.
* El MAE corresponde a la **norma Manhattan** $\ell_1$, $\|\mathbf{v}\|_1 = \sum |v_i|$.
* En general, $\|\mathbf{v}\|_k = \left(\sum |v_i|^k\right)^{1/k}$. Cuanto mayor es $k$, más importancia se da a los valores grandes y menos a los pequeños. Por eso el RMSE es más sensible a atípicos que el MAE.

### Verificar las suposiciones

Antes de seguir, conviene enumerar y verificar las suposiciones hechas hasta ahora. Por ejemplo, damos por hecho que el sistema que consume nuestras predicciones necesita un **precio** y no una **categoría** ("barata", "normal", "cara"). Si fuera lo segundo, el problema sería de clasificación. Descubrir esto después de meses de trabajo sería muy frustrante.

## 2.2 Obtener los datos

```python
casas = pd.read_csv("data/Saratoga/Saratoga.csv")
casas.head()
```

Cada fila es una casa vendida en el condado de Saratoga (Nueva York) y tiene 16 columnas:

| Columna | Descripción |
|---|---|
| `lotSize` | Tamaño del terreno (acres) |
| `age` | Antigüedad de la casa (años) |
| `landValue` | Valor del terreno (USD) |
| `livingArea` | Superficie habitable (pies²) |
| `pctCollege` | % de vecinos con estudios universitarios |
| `bedrooms`, `fireplaces`, `bathrooms`, `rooms` | Recámaras, chimeneas, baños, cuartos |
| `heating` | Tipo de calefacción |
| `fuel` | Combustible de la calefacción |
| `sewer` | Tipo de drenaje |
| `waterfront`, `newConstruction`, `centralAir` | Frente al agua, construcción nueva, aire central (Sí/No) |
| `price` | **Precio de venta (USD) — la variable objetivo** |

```python
casas.info()
```

Hay 1,728 casas, ninguna columna tiene valores faltantes, y seis columnas son de tipo texto (categóricas). Veamos qué valores toman:

```python
for col in casas.select_dtypes(exclude="number").columns:
    print(casas[col].value_counts().to_dict())
```

```python
casas.describe().T.round(2)
```

`describe()` resume las columnas numéricas: conteo, media, desviación estándar, mínimo, máximo y percentiles. El percentil 25 (primer cuartil) indica el valor por debajo del cual cae el 25% de las observaciones. Los histogramas completan la foto:

```python
casas.hist(bins=40, figsize=(14, 10))
plt.tight_layout(); plt.show()
```

Observaciones importantes:

1. Las variables tienen **escalas muy distintas**: `lotSize` va de 0 a 12, `landValue` llega a 400,000. Muchos algoritmos lo resienten (cap. 4).
2. Varias distribuciones tienen **cola pesada a la derecha** (`lotSize`, `landValue`, `price`, `age`). Para algunos modelos conviene transformarlas, por ejemplo con logaritmos.
3. Algunas variables son **discretas** (recámaras, chimeneas) aunque se guarden como números.

### Crear un conjunto de prueba (¡ya!)

Puede parecer extraño apartar datos tan pronto, sin haberlos explorado. Pero el cerebro humano es un sistema de detección de patrones asombroso… y propenso al sobreajuste. Si miras el conjunto de prueba, podrías notar un patrón y elegir un modelo en consecuencia; la estimación final sería demasiado optimista. A esto se le llama **sesgo de espionaje de datos** (*data snooping bias*).

La forma más simple es elegir al azar un 20% de las filas:

```python
from sklearn.model_selection import train_test_split

train_aleatorio, test_aleatorio = train_test_split(casas, test_size=0.2, random_state=42)
len(train_aleatorio), len(test_aleatorio)
```

> **Nota.** Fijar `random_state` hace que la partición sea **reproducible**: siempre se obtiene la misma. Si cada vez que ejecutas el código se generara un conjunto de prueba distinto, con el tiempo el modelo (o tú) acabaría viendo todos los datos.

El muestreo puramente aleatorio funciona bien con conjuntos grandes. Con conjuntos pequeños puede introducir **sesgo de muestreo**. Las encuestadoras lo saben: si la población es 51% mujeres y 49% hombres, una encuesta de 1,000 personas debería mantener esa proporción. A esto se le llama **muestreo estratificado**: se divide a la población en grupos homogéneos (**estratos**) y se toma de cada uno el número correcto de instancias.

Supongamos que los expertos nos dicen que la **superficie habitable** es el atributo más importante para predecir el precio. Queremos que el conjunto de prueba represente bien todos los rangos de superficie. Como es una variable continua, primero creamos una categoría:

```python
casas["cat_superficie"] = pd.cut(casas["livingArea"],
                                 bins=[0, 1200, 1600, 2000, 2600, np.inf],
                                 labels=[1, 2, 3, 4, 5])
casas["cat_superficie"].value_counts().sort_index().plot.bar(rot=0)
plt.xlabel("Categoría de superficie"); plt.ylabel("Número de casas"); plt.show()
```

```python
train_set, test_set = train_test_split(casas, test_size=0.2, random_state=42,
                                       stratify=casas["cat_superficie"])
# Repetimos la partición aleatoria (misma semilla) ahora que existe la columna auxiliar
_, test_aleatorio = train_test_split(casas, test_size=0.2, random_state=42)

def proporciones(datos):
    return datos["cat_superficie"].value_counts(normalize=True).sort_index()

comparacion = pd.DataFrame({
    "Total": proporciones(casas),
    "Estratificado": proporciones(test_set),
    "Aleatorio": proporciones(test_aleatorio),
})
comparacion["Error aleatorio %"] = 100 * (comparacion["Aleatorio"] / comparacion["Total"] - 1)
comparacion["Error estratificado %"] = 100 * (comparacion["Estratificado"] / comparacion["Total"] - 1)
comparacion.round(3)
```

El conjunto estratificado reproduce casi exactamente las proporciones de la población; el aleatorio se desvía bastante más en algunas categorías. Ya no necesitamos la columna auxiliar:

```python
for conjunto in (train_set, test_set):
    conjunto.drop(columns="cat_superficie", inplace=True)
casas = casas.drop(columns="cat_superficie")
```

## 2.3 Explorar y visualizar los datos para ganar intuición

A partir de aquí **solo trabajamos con el conjunto de entrenamiento**. Hacemos una copia para poder experimentar sin dañar el original:

```python
explorar = train_set.copy()
```

### Buscar correlaciones

El **coeficiente de correlación de Pearson** entre dos variables $x$ y $y$ es

$$r = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sqrt{\sum_i (x_i-\bar x)^2}\sqrt{\sum_i (y_i-\bar y)^2}} \in [-1, 1].$$

Cuando $r$ es cercano a 1, hay una fuerte relación lineal positiva; cercano a −1, una fuerte relación lineal negativa; cercano a 0, **no hay relación lineal** (¡pero puede haber una no lineal!).

```python
corr = explorar.corr(numeric_only=True)
corr["price"].sort_values(ascending=False).round(3)
```

```python
fig, eje = plt.subplots(figsize=(8, 6.5))
im = eje.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
eje.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
eje.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        eje.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im); eje.grid(False); plt.title("Matriz de correlación"); plt.tight_layout(); plt.show()
```

> **Cuidado.** El coeficiente de correlación solo mide relaciones **lineales**. Los cuatro conjuntos del famoso *cuarteto de Anscombe* tienen exactamente la misma correlación (≈ 0.82) y, sin embargo, son completamente distintos:

```python
anscombe = {
    "I":   ([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
    "II":  ([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
    "III": ([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
    "IV":  ([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8], [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]),
}
fig, ejes = plt.subplots(1, 4, figsize=(15, 3.3), sharey=True)
for eje, (nombre, (xa, ya)) in zip(ejes, anscombe.items()):
    eje.scatter(xa, ya); eje.set_title(f"{nombre}: r = {np.corrcoef(xa, ya)[0, 1]:.3f}")
plt.tight_layout(); plt.show()
```

La moraleja: **siempre grafica tus datos**. Una matriz de dispersión muestra cada variable contra las demás:

```python
from pandas.plotting import scatter_matrix

atributos = ["price", "livingArea", "landValue", "bathrooms", "age"]
scatter_matrix(explorar[atributos], figsize=(11, 9), alpha=0.25, s=8, diagonal="hist")
plt.show()
```

La variable más prometedora es `livingArea`. Además de la relación lineal clara, se aprecia que la dispersión del precio **aumenta** con la superficie (heterocedasticidad), algo común en precios.

### Explorar las variables categóricas

Para una variable categórica, comparamos la distribución del precio en cada categoría con diagramas de caja:

```python
fig, ejes = plt.subplots(1, 3, figsize=(14, 4))
for eje, col in zip(ejes, ["waterfront", "centralAir", "heating"]):
    grupos = [g["price"].values / 1000 for _, g in explorar.groupby(col)]
    eje.boxplot(grupos, tick_labels=sorted(explorar[col].unique()))
    eje.set_title(f"Precio según {col}"); eje.set_ylabel("Miles de USD")
    eje.tick_params(axis="x", rotation=15)
plt.tight_layout(); plt.show()
```

Las casas frente al agua y con aire central son, en mediana, más caras. Estas variables aportarán información al modelo.

### Experimentar con combinaciones de atributos

Antes de preparar los datos, conviene probar **combinaciones de atributos** que podrían ser más informativas que los atributos originales. Por ejemplo, el número de cuartos por sí solo dice poco; lo que importa podría ser **la superficie por cuarto** o la proporción de recámaras:

```python
explorar["superficie_por_cuarto"] = explorar["livingArea"] / explorar["rooms"]
explorar["recamaras_por_cuarto"] = explorar["bedrooms"] / explorar["rooms"]
explorar["log_lotSize"] = np.log1p(explorar["lotSize"])
explorar.corr(numeric_only=True)["price"].sort_values(ascending=False).round(3)
```

La nueva variable `superficie_por_cuarto` está más correlacionada con el precio que `rooms` o `bedrooms` por separado. Esta etapa de exploración no tiene que ser exhaustiva: lo importante es empezar con buen pie y volver a ella cuando tengamos un prototipo funcionando.

## 2.4 Preparar los datos para los algoritmos

En vez de transformar los datos "a mano", escribiremos **funciones y transformadores reutilizables**:

* para reproducir las transformaciones fácilmente sobre cualquier conjunto (por ejemplo, datos nuevos);
* para ir construyendo una biblioteca de transformaciones reutilizable;
* para aplicarlas en el sistema en producción;
* para probar fácilmente distintas combinaciones de transformaciones.

Primero separamos las características de la etiqueta:

```python
X_train = train_set.drop(columns="price")
y_train = train_set["price"].copy()
X_test = test_set.drop(columns="price")
y_test = test_set["price"].copy()
```

### Limpieza

Nuestro conjunto no tiene faltantes, pero un sistema robusto debe estar preparado para ellos (¿qué pasa si mañana llega una casa sin el dato de antigüedad?). Las opciones son: eliminar las filas, eliminar la columna o **imputar** un valor (la mediana, por ejemplo). Scikit-learn ofrece `SimpleImputer` (cap. 6):

```python
from sklearn.impute import SimpleImputer

imputador = SimpleImputer(strategy="median")
imputador.fit(X_train.select_dtypes("number"))
print(dict(zip(imputador.feature_names_in_, imputador.statistics_)))
```

### Variables categóricas

Los algoritmos trabajan con números. Las variables como `heating` no tienen un orden natural, así que se codifican con **one-hot encoding**: una columna binaria por categoría (cap. 5):

```python
from sklearn.preprocessing import OneHotEncoder

codificador = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
muestra = codificador.fit_transform(X_train[["heating"]])
print(codificador.categories_)
print(muestra[:5])
```

### Escalado de características

Con pocas excepciones, los algoritmos funcionan mal cuando las variables numéricas tienen escalas muy distintas. Las dos técnicas básicas son la **normalización min-max** (llevar a [0, 1]) y la **estandarización** (restar la media y dividir entre la desviación estándar). Las veremos a fondo en el cap. 4.

> **Advertencia.** Como cualquier transformación, el escalador debe ajustarse (**`fit`**) **solo con el conjunto de entrenamiento**, y luego usarse (**`transform`**) en entrenamiento, validación, prueba y datos nuevos. Ajustarlo con todos los datos filtra información del conjunto de prueba: es la **fuga de datos** (*data leakage*).

### Transformadores personalizados

Para añadir nuestras características combinadas al flujo, podemos crear un transformador. La forma más sencilla es `FunctionTransformer`:

```python
from sklearn.preprocessing import FunctionTransformer

def agregar_combinaciones(X):
    X = X.copy()
    X["superficie_por_cuarto"] = X["livingArea"] / X["rooms"]
    X["recamaras_por_cuarto"] = X["bedrooms"] / X["rooms"]
    return X

combinador = FunctionTransformer(agregar_combinaciones)
combinador.fit_transform(X_train.head(3))[["livingArea", "rooms", "superficie_por_cuarto"]]
```

### *Pipelines* de transformación

Hay muchas transformaciones que deben ejecutarse en el orden correcto. La clase `Pipeline` encadena pasos; `ColumnTransformer` aplica transformaciones distintas a columnas distintas. Juntas permiten describir **todo el preprocesamiento en un solo objeto** (cap. 7):

```python
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import StandardScaler

from functools import partial

def cociente(X):
    return X[:, [0]] / X[:, [1]]

def nombre_salida(transformador, nombres_entrada, nombre):
    return [nombre]

def pipeline_cociente(nombre):
    # Usamos funciones definidas con def (no lambdas) para poder guardar el modelo con joblib
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(cociente, feature_names_out=partial(nombre_salida, nombre=nombre)),
        StandardScaler())

pipeline_log = make_pipeline(SimpleImputer(strategy="median"),
                             FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                             StandardScaler())
pipeline_num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
pipeline_cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                             OneHotEncoder(handle_unknown="ignore"))

preprocesamiento = ColumnTransformer([
        ("sup_cuarto", pipeline_cociente("superficie_por_cuarto"), ["livingArea", "rooms"]),
        ("rec_cuarto", pipeline_cociente("recamaras_por_cuarto"), ["bedrooms", "rooms"]),
        ("log", pipeline_log, ["lotSize", "landValue", "age"]),
        ("cat", pipeline_cat, make_column_selector(dtype_include=object)),
    ],
    remainder=pipeline_num)   # el resto de columnas numéricas: imputar + estandarizar

X_train_preparado = preprocesamiento.fit_transform(X_train)
print(X_train_preparado.shape)
preprocesamiento.get_feature_names_out()
```

```python
preprocesamiento
```

Con una sola llamada a `fit_transform`, el `ColumnTransformer` aplica cada *pipeline* a sus columnas y concatena los resultados. Y lo más importante: aprendió todos sus parámetros (medianas, medias, desviaciones, categorías) **solo con el conjunto de entrenamiento**.

## 2.5 Seleccionar y entrenar un modelo

¡Por fin! Enmarcamos el problema, obtuvimos y exploramos los datos, apartamos un conjunto de prueba y escribimos un *pipeline* de preprocesamiento. Ahora es fácil probar modelos.

### Una línea base

Todo proyecto debe tener una **línea base** que cualquier modelo debe superar. La más tonta posible: predecir siempre la mediana del precio.

```python
from sklearn.dummy import DummyRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

linea_base = DummyRegressor(strategy="median").fit(X_train, y_train)
rmse_base = root_mean_squared_error(y_train, linea_base.predict(X_train))
print(f"RMSE de la línea base: {rmse_base:,.0f} USD")
```

### Regresión lineal

```python
from sklearn.linear_model import LinearRegression

reg_lineal = make_pipeline(preprocesamiento, LinearRegression())
reg_lineal.fit(X_train, y_train)

predicciones = reg_lineal.predict(X_train)
print("Predicciones:", (predicciones[:5] / 1000).round(1))
print("Reales:      ", (y_train.iloc[:5].values / 1000).round(1))
rmse_lineal = root_mean_squared_error(y_train, predicciones)
print(f"RMSE en entrenamiento: {rmse_lineal:,.0f} USD")
```

Mejoramos mucho la línea base, pero un error típico de ~66,000 USD en casas que valen en promedio ~210,000 no es una maravilla. El modelo **subajusta**: las características no bastan o el modelo es demasiado simple. Probemos un modelo más poderoso, un **árbol de decisión** (cap. 13), capaz de encontrar relaciones no lineales:

```python
from sklearn.tree import DecisionTreeRegressor

arbol = make_pipeline(preprocesamiento, DecisionTreeRegressor(random_state=42))
arbol.fit(X_train, y_train)
rmse_arbol = root_mean_squared_error(y_train, arbol.predict(X_train))
print(f"RMSE del árbol en entrenamiento: {rmse_arbol:,.0f} USD")
```

¿Un error de apenas unos cientos de dólares? ¿Un modelo perfecto? Es mucho más probable que el árbol haya **sobreajustado** gravemente. No queremos tocar el conjunto de prueba hasta el final, así que necesitamos otra forma de evaluar.

### Evaluación con validación cruzada

La **validación cruzada de k pliegues** (*k-fold cross-validation*) divide el conjunto de entrenamiento en $k$ subconjuntos no traslapados llamados **pliegues**. Luego entrena y evalúa el modelo $k$ veces: en cada una usa un pliegue distinto para evaluar y los $k-1$ restantes para entrenar.

```text
pliegue:      1      2      3      4      5
ronda 1:   [eval] [ent ] [ent ] [ent ] [ent ]
ronda 2:   [ent ] [eval] [ent ] [ent ] [ent ]
ronda 3:   [ent ] [ent ] [eval] [ent ] [ent ]
ronda 4:   [ent ] [ent ] [ent ] [eval] [ent ]
ronda 5:   [ent ] [ent ] [ent ] [ent ] [eval]
```

Obtenemos $k$ puntuaciones: su media estima el desempeño y su desviación estándar indica qué tan **precisa** es esa estimación.

```python
from sklearn.model_selection import cross_val_score

def evaluar_cv(modelo, nombre, cv=10):
    # scikit-learn maximiza puntuaciones, por eso el RMSE viene con signo negativo
    rmses = -cross_val_score(modelo, X_train, y_train, scoring="neg_root_mean_squared_error", cv=cv)
    print(f"{nombre:<22} RMSE validación cruzada: {rmses.mean():>8,.0f} ± {rmses.std():,.0f}")
    return rmses

rmse_cv_lineal = evaluar_cv(reg_lineal, "Regresión lineal")
rmse_cv_arbol = evaluar_cv(arbol, "Árbol de decisión")
```

Ahora el árbol ya no luce tan bien: ¡es **peor** que la regresión lineal! Su error de entrenamiento (casi 0) frente a su error de validación (~86,000) confirma un sobreajuste severo.

Probemos un último modelo: un **bosque aleatorio** (`RandomForestRegressor`, cap. 15), que entrena muchos árboles sobre subconjuntos aleatorios de los datos y promedia sus predicciones. Construir un modelo sobre otros modelos se llama **aprendizaje por ensambles**.

```python
from sklearn.ensemble import RandomForestRegressor

bosque = make_pipeline(preprocesamiento, RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
rmse_cv_bosque = evaluar_cv(bosque, "Bosque aleatorio")

bosque.fit(X_train, y_train)
print(f"RMSE del bosque en entrenamiento: {root_mean_squared_error(y_train, bosque.predict(X_train)):,.0f}")
```

```python
resultados = pd.DataFrame({"Regresión lineal": rmse_cv_lineal, "Árbol": rmse_cv_arbol,
                           "Bosque aleatorio": rmse_cv_bosque}) / 1000
resultados.boxplot(); plt.ylabel("RMSE (miles de USD) en cada pliegue")
plt.title("Comparación de modelos con validación cruzada (10 pliegues)"); plt.show()
```

El bosque es el mejor de los tres, y además el más estable entre pliegues que el árbol solo. Aun así, todavía sobreajusta: su error de entrenamiento (~22,000) es mucho menor que el de validación (~60,000). Las opciones serían simplificarlo, regularizarlo o conseguir más datos. Antes de afinar un modelo, lo ideal es probar varios de distintas familias (SVM, vecinos, *boosting*…) sin pasar demasiado tiempo ajustando hiperparámetros: la meta es **preseleccionar** dos a cinco modelos prometedores.

## 2.6 Afinar el modelo

### Búsqueda en malla (*grid search*)

En lugar de probar combinaciones de hiperparámetros a mano, `GridSearchCV` evalúa todas las combinaciones de una malla usando validación cruzada. Observa que podemos ajustar **hiperparámetros del preprocesamiento** y del modelo a la vez, usando la sintaxis `paso__subpaso__parametro`:

```python
from sklearn.model_selection import GridSearchCV

pipeline_completo = Pipeline([
    ("preprocesamiento", preprocesamiento),
    ("bosque", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
])
malla = {
    "bosque__max_features": [3, 6, 10],
    "bosque__min_samples_leaf": [1, 5, 10],
}
busqueda = GridSearchCV(pipeline_completo, malla, cv=5, scoring="neg_root_mean_squared_error")
busqueda.fit(X_train, y_train)
print("Mejores hiperparámetros:", busqueda.best_params_)
print(f"Mejor RMSE (validación cruzada): {-busqueda.best_score_:,.0f}")
```

```python
cv_res = pd.DataFrame(busqueda.cv_results_)
cv_res = cv_res.sort_values("mean_test_score", ascending=False)
cv_res[["param_bosque__max_features", "param_bosque__min_samples_leaf", "mean_test_score"]] \
    .assign(mean_test_score=lambda d: (-d["mean_test_score"]).round(0)).head(9)
```

### Búsqueda aleatoria

Cuando el espacio de hiperparámetros es grande, `RandomizedSearchCV` es preferible: evalúa un número fijo de combinaciones elegidas al azar de distribuciones que tú especificas. Con 50 iteraciones explora 50 valores distintos de cada hiperparámetro, y controlas el presupuesto de cómputo:

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint

distribuciones = {"bosque__max_features": randint(2, 20),
                  "bosque__min_samples_leaf": randint(1, 20)}
busqueda_aleatoria = RandomizedSearchCV(pipeline_completo, distribuciones, n_iter=15, cv=5,
                                        scoring="neg_root_mean_squared_error", random_state=42)
busqueda_aleatoria.fit(X_train, y_train)
print("Mejores hiperparámetros:", busqueda_aleatoria.best_params_)
print(f"Mejor RMSE (validación cruzada): {-busqueda_aleatoria.best_score_:,.0f}")
```

### Analizar el mejor modelo y sus errores

Los modelos suelen darnos pistas de qué tan importante es cada característica:

```python
# Nos quedamos con el mejor resultado de las dos búsquedas
mejor = max([busqueda, busqueda_aleatoria], key=lambda b: b.best_score_)
modelo_final = mejor.best_estimator_
print("Hiperparámetros elegidos:", mejor.best_params_)
importancias = modelo_final["bosque"].feature_importances_
nombres = modelo_final["preprocesamiento"].get_feature_names_out()
pd.Series(importancias, index=nombres).sort_values().plot.barh(figsize=(7, 7))
plt.title("Importancia de las características (bosque aleatorio)"); plt.show()
```

`livingArea` y `landValue` dominan; varias categorías aportan casi nada. Con esta información podríamos eliminar características poco útiles. También conviene revisar **los errores específicos** del sistema, entender por qué los comete y qué podría solucionarlos (agregar características, limpiar atípicos, etc.).

## 2.7 Evaluar el sistema en el conjunto de prueba

Después de afinar, tenemos un sistema que funciona suficientemente bien. Es hora de evaluarlo **una sola vez** en el conjunto de prueba. No hay nada especial: aplicamos el *pipeline* completo (solo `predict`, ¡nunca `fit`!):

```python
predicciones_finales = modelo_final.predict(X_test)
rmse_final = root_mean_squared_error(y_test, predicciones_finales)
mae_final = mean_absolute_error(y_test, predicciones_finales)
print(f"RMSE en prueba: {rmse_final:,.0f} USD")
print(f"MAE en prueba:  {mae_final:,.0f} USD")
```

Una estimación puntual no basta: ¿qué tan precisa es? Podemos construir un **intervalo de confianza del 95%** para el error de generalización usando *bootstrap* (remuestrear con reemplazo el conjunto de prueba muchas veces):

```python
rng = np.random.default_rng(42)
errores_cuadrados = (predicciones_finales - y_test.values) ** 2
rmses_boot = [np.sqrt(rng.choice(errores_cuadrados, size=len(errores_cuadrados)).mean()) for _ in range(2000)]
print("IC 95% del RMSE: [{:,.0f}, {:,.0f}] USD".format(*np.percentile(rmses_boot, [2.5, 97.5])))
```

```python
plt.figure(figsize=(6, 6))
plt.scatter(y_test / 1000, predicciones_finales / 1000, s=10, alpha=0.5)
lim = [0, max(y_test.max(), predicciones_finales.max()) / 1000]
plt.plot(lim, lim, "r--", label="predicción perfecta")
plt.xlabel("Precio real (miles USD)"); plt.ylabel("Precio predicho (miles USD)")
plt.title("Conjunto de prueba: predicho frente a real"); plt.legend(); plt.show()

errores_relativos = np.abs(predicciones_finales - y_test.values) / y_test.values
print(f"Mediana del error relativo: {np.median(errores_relativos):.1%}")
print(f"Casas con error relativo < 20%: {(errores_relativos < 0.2).mean():.1%}")
```

Si en este punto el desempeño fuera mucho peor que el de la validación cruzada, **resiste la tentación** de ajustar hiperparámetros para mejorar los números de prueba: las mejoras no generalizarían.

> **¿Cumplimos el objetivo?** Recordemos que los valuadores se equivocaban "frecuentemente en más de 20%". Nuestro modelo tiene una mediana de error relativo considerablemente menor y acierta dentro del 20% en la mayoría de las casas. Es un buen **punto de partida para el valuador**, que era lo que pedía el negocio.

## 2.8 Presentar, desplegar, monitorear y mantener

### Guardar el modelo

Un *pipeline* entrenado se guarda en un solo archivo con `joblib`, incluido todo el preprocesamiento:

```python
import joblib

joblib.dump(modelo_final, "modelo_precios_saratoga.pkl")
modelo_cargado = joblib.load("modelo_precios_saratoga.pkl")

casa_nueva = pd.DataFrame([{
    "lotSize": 0.5, "age": 15, "landValue": 40000, "livingArea": 2100, "pctCollege": 60,
    "bedrooms": 3, "fireplaces": 1, "bathrooms": 2.5, "rooms": 8, "heating": "hot air",
    "fuel": "gas", "sewer": "public/commercial", "waterfront": "No", "newConstruction": "No",
    "centralAir": "Yes"}])
print(f"Precio estimado: {modelo_cargado.predict(casa_nueva)[0]:,.0f} USD")
```

> **Advertencia.** `joblib`/`pickle` pueden ejecutar código arbitrario al cargar. Nunca cargues archivos `.pkl` de fuentes no confiables.

### Desplegar y monitorear

El modelo puede servirse dentro de una aplicación web, como un servicio REST independiente o en la nube. Pero desplegar no es el final:

* **Monitorear el desempeño en vivo.** Los modelos se degradan porque el mundo cambia (**deriva de datos**). Hay que medir el desempeño con datos nuevos (por ejemplo, comparando con precios reales de venta) y disparar alertas.
* **Monitorear la calidad de los datos de entrada.** Un sensor descompuesto o un cambio de formato en la fuente puede producir entradas absurdas antes de que el desempeño caiga visiblemente.
* **Automatizar el reentrenamiento** con datos frescos, evaluar el nuevo modelo y desplegarlo solo si es mejor.
* **Versionar** modelos y datos para poder regresar a una versión anterior.

## 2.9 Lista de verificación de un proyecto de ML

Esta lista resume el capítulo y sirve como guía para tus propios proyectos:

1. **Enmarcar el problema.** Definir el objetivo de negocio, cómo se usará la solución, la solución actual, el tipo de problema (supervisado, regresión…), la métrica de desempeño, el desempeño mínimo necesario y las suposiciones.
2. **Obtener los datos.** Documentar fuentes, tamaño, permisos y aspectos legales; crear un espacio de trabajo; **apartar un conjunto de prueba**.
3. **Explorar los datos.** Copia de trabajo; estudiar cada atributo (tipo, faltantes, ruido, distribución); identificar la variable objetivo; visualizar; correlaciones; posibles transformaciones y combinaciones; documentar lo aprendido.
4. **Preparar los datos.** Funciones reutilizables para: limpieza, imputación, selección de características, ingeniería de características, escalado.
5. **Preseleccionar modelos.** Entrenar varios modelos rápidos de distintas familias con parámetros estándar; compararlos con validación cruzada; analizar sus errores y las variables más importantes; preseleccionar 2–5.
6. **Afinar.** Búsqueda de hiperparámetros con validación cruzada (incluyendo opciones de preprocesamiento); probar ensambles; **evaluar una sola vez en prueba**.
7. **Presentar la solución.** Documentar, mostrar resultados con visualizaciones claras, explicar por qué la solución cumple el objetivo, limitaciones y suposiciones.
8. **Lanzar.** Preparar para producción, monitorear, reentrenar regularmente.

## Resumen

* Un proyecto de ML empieza con preguntas de **negocio**, no con algoritmos.
* El conjunto de prueba se aparta **al inicio** (de preferencia estratificado) y no se mira hasta el final.
* La exploración (histogramas, correlaciones, dispersión, cajas) revela escalas, sesgos y combinaciones útiles de variables.
* El preprocesamiento debe vivir dentro de un `Pipeline`/`ColumnTransformer` para evitar fugas de datos y facilitar el despliegue.
* La **validación cruzada** permite comparar modelos sin tocar el conjunto de prueba y detectar sobreajuste.
* `GridSearchCV` y `RandomizedSearchCV` automatizan el ajuste de hiperparámetros.
* El modelo final se evalúa una vez en prueba, se guarda con `joblib`, se despliega y se monitorea.

## Ejercicios

1. Prueba una regresión con máquina de soporte vectorial (`sklearn.svm.SVR`) dentro del mismo *pipeline*, con `kernel="linear"` y `kernel="rbf"` y varios valores de `C`. ¿Cómo se compara con el bosque?
2. Sustituye `GridSearchCV` por `RandomizedSearchCV` con más iteraciones (50) y un rango mayor de hiperparámetros. ¿Mejora el resultado?
3. Agrega al *pipeline* un paso `SelectFromModel` que conserve solo las características más importantes. ¿Cambia el error?
4. Entrena el modelo para predecir `log(price)` en vez de `price` (pista: `TransformedTargetRegressor`). ¿Mejora el MAE en la escala original?
5. Cambia la estratificación para que use la variable `waterfront`. ¿Por qué podría ser una mala idea? (Pista: ¿cuántas casas frente al agua hay?)
6. Construye una tabla con los 10 errores más grandes del conjunto de **entrenamiento** (validación cruzada con `cross_val_predict`). ¿Qué tienen en común esas casas?

<details>
<summary><b>Pistas</b></summary>

1. `make_pipeline(preprocesamiento, SVR(kernel="rbf", C=100000, gamma=0.1))`; SVR necesita valores de `C` grandes cuando el objetivo está en dólares.
3. `SelectFromModel(RandomForestRegressor(...), threshold="median")` como paso intermedio.
4. `TransformedTargetRegressor(regressor=pipeline, func=np.log, inverse_func=np.exp)`.
5. Hay muy pocas casas frente al agua: los estratos pequeños hacen muy variable la partición; además, el atributo más importante es la superficie.
6. `cross_val_predict(modelo, X_train, y_train, cv=5)` y ordena por el error absoluto.
</details>
