# Capítulo 7. *Pipelines*: preprocesamiento reproducible

En los capítulos anteriores aprendimos a escalar, codificar e imputar, y repetimos una y otra vez la misma regla: **ajustar las transformaciones solo con el conjunto de entrenamiento y aplicarlas a todo lo demás**. Hacerlo a mano es tedioso y propenso a errores: basta con olvidar un `transform`, o llamar `fit_transform` sobre el conjunto de prueba, para contaminar la evaluación.

Un ***pipeline*** (tubería) encapsula una secuencia de pasos —transformaciones y un modelo final— en **un solo objeto** que se comporta como un estimador más. Con él:

* el preprocesamiento se ajusta automáticamente solo con los datos de entrenamiento, incluso dentro de cada pliegue de la validación cruzada;
* se pueden ajustar **hiperparámetros del preprocesamiento** con `GridSearchCV`;
* el modelo completo (preprocesamiento + predictor) se guarda en un solo archivo y se despliega sin reescribir código.

En este capítulo construiremos *pipelines* de complejidad creciente, aprenderemos a escribir transformadores propios y terminaremos con un **predictor universal** reutilizable.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import set_config

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
set_config(display="diagram")   # los pipelines se muestran como diagramas interactivos en Jupyter
np.random.seed(42)
```

## 7.1 Anatomía de un `Pipeline`

Un `Pipeline` recibe una lista de pasos `(nombre, estimador)`. Todos los pasos excepto el último deben ser **transformadores** (tener `fit` y `transform`); el último puede ser cualquier estimador.

Cuando llamas `pipeline.fit(X, y)`:

1. El primer paso hace `fit_transform(X, y)` y pasa su salida al segundo.
2. Cada paso intermedio hace `fit_transform` sobre la salida del anterior.
3. El último paso hace solo `fit`.

Cuando llamas `pipeline.predict(X_nuevo)`, cada transformador hace **solo `transform`** (con lo que aprendió) y el último paso hace `predict`.

```python
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pipe = Pipeline([
    ("imputar", SimpleImputer(strategy="median")),
    ("escalar", StandardScaler()),
    ("modelo", LogisticRegression(max_iter=1000)),
])
pipe.fit(X_ent, y_ent)
print(f"Exactitud en prueba: {pipe.score(X_pru, y_pru):.3f}")
pipe
```

`make_pipeline` hace lo mismo pero asigna los nombres automáticamente (el nombre de la clase en minúsculas):

```python
pipe2 = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
print([nombre for nombre, _ in pipe2.steps])
```

### Acceder a los pasos

```python
print(pipe.named_steps["escalar"].mean_[:3].round(2))   # por nombre
print(pipe["modelo"].coef_[0, :3].round(3))              # indexado por nombre
print(pipe[-1])                                          # por posición
sub = pipe[:-1]                                          # un sub-pipeline: solo el preprocesamiento
print(sub.transform(X_pru.head(2)).round(2)[:, :4])
```

### Hiperparámetros con doble guion bajo

Los hiperparámetros de los pasos internos se leen y modifican con la sintaxis `paso__parametro`. Es la misma sintaxis que usa `GridSearchCV`:

```python
pipe.set_params(modelo__C=0.1, imputar__strategy="mean")
print(pipe.get_params()["modelo__C"], pipe.get_params()["imputar__strategy"])
```

## 7.2 Por qué el *pipeline* evita la fuga de datos

Cuando pasas un *pipeline* a `cross_val_score`, en cada pliegue se clona el *pipeline* completo y se ajusta **solo** con los $k-1$ pliegues de entrenamiento. El escalador nunca ve el pliegue de validación. Compáralo con escalar antes de la validación cruzada:

```python
from sklearn.neighbors import KNeighborsClassifier

# Incorrecto: el escalador "ve" todos los datos antes de la validación cruzada
X_esc_todo = StandardScaler().fit_transform(X_ent)
incorrecto = cross_val_score(KNeighborsClassifier(), X_esc_todo, y_ent, cv=10)

# Correcto: el escalador se reajusta dentro de cada pliegue
correcto = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier()), X_ent, y_ent, cv=10)
print(f"Escalado fuera del pipeline: {incorrecto.mean():.4f}")
print(f"Escalado dentro del pipeline: {correcto.mean():.4f}")
```

Con un simple escalador la diferencia es pequeña o incluso nula (los estadísticos de media y desviación cambian poco). Pero ya vimos en el capítulo 3 que con selección de características o codificación por objetivo puede ser enorme. La disciplina del *pipeline* te protege **siempre**, sin tener que pensar caso por caso.

## 7.3 `ColumnTransformer`: tratamientos distintos por columna

Las tablas reales mezclan tipos de columnas. `ColumnTransformer` aplica a cada grupo su propio *pipeline* y concatena los resultados horizontalmente. Usaremos una tabla deliberadamente desordenada del repositorio:

```python
sucios = pd.read_csv("data/datos_preproc_demo.csv")
print(sucios.shape)
sucios.head()
```

```python
pd.DataFrame({"tipo": sucios.dtypes.astype(str), "faltantes_%": (sucios.isna().mean() * 100).round(1),
              "valores_distintos": sucios.nunique()})
```

Decisiones de diseño, columna por columna:

* `edad`, `ingreso_mensual`, `peso_kg`, `frecuencia_cardiaca`: numéricas sin atípicos marcados → mediana + estandarizar.
* `talla_cm`, `temperatura_c`: escalas grandes y posibles atípicos → mediana + escalado robusto.
* `ciudad`, `tipo_servicio`, `codigo_serie`: nominales → moda o "Desconocido" + one-hot.
* `nivel`: ordinal (bajo < medio < alto) → moda + ordinal.
* `referencia`: parece un identificador de etiqueta (`tagA`…`tagD`); a falta de contexto la trataremos como nominal.
* `sensor_defectuoso`: 90% faltante → eliminar.

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, OneHotEncoder, OrdinalEncoder

num_std = ["edad", "ingreso_mensual", "peso_kg", "frecuencia_cardiaca"]
num_rob = ["talla_cm", "temperatura_c"]
nominales = ["ciudad", "tipo_servicio", "codigo_serie", "referencia"]
ordinales = ["nivel"]

preprocesador = ColumnTransformer(
    transformers=[
        ("num_std", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num_std),
        ("num_rob", make_pipeline(SimpleImputer(strategy="median"), RobustScaler()), num_rob),
        ("nom", make_pipeline(SimpleImputer(strategy="constant", fill_value="Desconocido"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), nominales),
        ("ord", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OrdinalEncoder(categories=[["bajo", "medio", "alto"]])), ordinales),
        ("fuera", "drop", ["sensor_defectuoso"]),
    ],
    remainder="drop",
    verbose_feature_names_out=False,
).set_output(transform="pandas")

limpios = preprocesador.fit_transform(sucios)
print(limpios.shape, "| faltantes:", int(limpios.isna().sum().sum()))
limpios.head().round(2)
```

```python
preprocesador
```

### Seleccionar columnas por tipo

En lugar de listar columnas a mano, `make_column_selector` las elige por tipo de dato o por patrón de nombre. Así el mismo preprocesador funciona con otras tablas:

```python
from sklearn.compose import make_column_selector, make_column_transformer

generico = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), make_column_selector(dtype_include="number")),
    (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
     make_column_selector(dtype_exclude="number")),
)
print(generico.fit_transform(sucios).shape)
```

### `remainder`: ¿qué pasa con las columnas no mencionadas?

* `remainder="drop"` (por defecto): se descartan.
* `remainder="passthrough"`: pasan sin cambios.
* `remainder=<transformador>`: se les aplica ese transformador.

> **Consejo.** Prefiere listar explícitamente todas las columnas (incluidas las que se eliminan) o usar selectores. Un `remainder="passthrough"` puede dejar pasar silenciosamente un identificador o, peor, una columna con información de la etiqueta.

## 7.4 Escribir transformadores propios

Cuando necesitas una transformación que scikit-learn no trae, tienes dos opciones.

### Opción 1: `FunctionTransformer`

Para transformaciones **sin estado** (que no aprenden nada de los datos), basta una función:

```python
from sklearn.preprocessing import FunctionTransformer

log_transformer = FunctionTransformer(np.log1p, inverse_func=np.expm1, feature_names_out="one-to-one")
print(log_transformer.fit_transform(pd.DataFrame({"x": [0, 9, 99, 999]})).to_numpy().round(3).ravel())
```

### Opción 2: una clase con `fit` y `transform`

Para transformaciones **con estado** (que aprenden parámetros en `fit`), se escribe una clase que herede de `BaseEstimator` y `TransformerMixin`:

* `BaseEstimator` aporta `get_params`/`set_params` (necesarios para `GridSearchCV` y `clone`), siempre que el constructor **solo guarde** sus argumentos con el mismo nombre, sin lógica.
* `TransformerMixin` aporta `fit_transform` gratis.
* Por convención, lo aprendido en `fit` se guarda en atributos que terminan en guion bajo, y `fit` devuelve `self`.

Construyamos un transformador que **recorta valores atípicos** a percentiles aprendidos en entrenamiento (*winsorización*):

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

class RecortadorPercentiles(BaseEstimator, TransformerMixin):
    """Recorta cada columna al intervalo [percentil inferior, percentil superior] visto en entrenamiento."""

    def __init__(self, inferior=1.0, superior=99.0):
        self.inferior = inferior
        self.superior = superior

    def fit(self, X, y=None):
        X = validate_data(self, X, ensure_all_finite="allow-nan")        # valida y registra n_features_in_
        self.limites_inf_ = np.nanpercentile(X, self.inferior, axis=0)
        self.limites_sup_ = np.nanpercentile(X, self.superior, axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, ensure_all_finite="allow-nan")
        return np.clip(X, self.limites_inf_, self.limites_sup_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else
                          [f"x{i}" for i in range(self.n_features_in_)], dtype=object)

rec = RecortadorPercentiles(inferior=5, superior=95)
datos_demo = np.array([[1.0], [2.0], [3.0], [4.0], [100.0]])
print("Límites aprendidos:", rec.fit(datos_demo).limites_inf_, rec.limites_sup_)
print("Transformado:", rec.transform(datos_demo).ravel())
print("Parámetros:", rec.get_params())
```

Ahora el transformador se integra como cualquier otro, y sus hiperparámetros se pueden ajustar:

```python
pipe_rec = make_pipeline(RecortadorPercentiles(), StandardScaler(), LogisticRegression(max_iter=1000))
print(f"Exactitud (VC): {cross_val_score(pipe_rec, X_ent, y_ent, cv=10).mean():.4f}")
```

Un segundo ejemplo, más ambicioso: un transformador que **crea características nuevas** midiendo la similitud de cada punto con centros de grupos encontrados por K-medias (una idea que funciona muy bien con coordenadas geográficas):

```python
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel

class SimilitudConGrupos(BaseEstimator, TransformerMixin):
    def __init__(self, n_grupos=10, gamma=1.0, random_state=None):
        self.n_grupos = n_grupos
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(self.n_grupos, n_init=10, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"similitud_grupo_{i}" for i in range(self.n_grupos)]

ciudades = pd.read_csv("data/ciudades_mex/municipios_extendido.csv", encoding="utf-8-sig")
coords = ciudades[["LONGITUD_DECIMAL", "LATITUD_DECIMAL"]]
sim = SimilitudConGrupos(n_grupos=8, gamma=0.3, random_state=0)
similitudes = sim.fit_transform(coords)

plt.figure(figsize=(8, 5.5))
plt.scatter(coords["LONGITUD_DECIMAL"], coords["LATITUD_DECIMAL"], c=similitudes.max(axis=1), cmap="jet", s=4)
centros = sim.kmeans_.cluster_centers_
plt.plot(centros[:, 0], centros[:, 1], "k*", ms=14, label="centros de grupo")
plt.colorbar(label="similitud con el centro más cercano")
plt.xlabel("Longitud"); plt.ylabel("Latitud"); plt.title("Municipios de México: similitud con 8 centros"); plt.legend(); plt.show()
```

## 7.5 Combinar transformaciones en paralelo: `FeatureUnion`

`ColumnTransformer` aplica transformaciones distintas a **columnas distintas**. `FeatureUnion` aplica varias transformaciones a **las mismas columnas** y concatena sus salidas. Por ejemplo, conservar las variables originales escaladas y añadir sus dos primeras componentes principales:

```python
from sklearn.pipeline import FeatureUnion, make_union
from sklearn.decomposition import PCA

union = make_union(StandardScaler(), make_pipeline(StandardScaler(), PCA(n_components=2)))
print("Forma original:", X_ent.shape, "→ con la unión:", union.fit_transform(X_ent).shape)
```

## 7.6 Ajustar hiperparámetros del preprocesamiento

Una de las mayores ventajas de los *pipelines* es tratar las **decisiones de preprocesamiento como hiperparámetros**. ¿Media o mediana? ¿Qué escalador? ¿Cuántas componentes de PCA? ¿PCA o nada? `GridSearchCV` puede decidirlo con validación cruzada. Se puede incluso **reemplazar un paso completo**, o desactivarlo con `"passthrough"`:

```python
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

pipe_busqueda = Pipeline([
    ("escalar", StandardScaler()),
    ("reducir", PCA()),
    ("modelo", SVC()),
])
malla = [
    {"escalar": [StandardScaler(), MinMaxScaler(), RobustScaler()],
     "reducir": ["passthrough"],
     "modelo__C": [0.1, 1, 10]},
    {"escalar": [StandardScaler()],
     "reducir": [PCA()], "reducir__n_components": [2, 5, 10],
     "modelo__C": [0.1, 1, 10]},
]
busqueda = GridSearchCV(pipe_busqueda, malla, cv=5, n_jobs=-1)
busqueda.fit(X_ent, y_ent)
print("Mejor configuración:", busqueda.best_params_)
print(f"Mejor exactitud (VC): {busqueda.best_score_:.4f}  |  en prueba: {busqueda.score(X_pru, y_pru):.4f}")
```

```python
resultados = pd.DataFrame(busqueda.cv_results_)
resultados["config"] = resultados["params"].apply(lambda p: f"{type(p['escalar']).__name__} | "
    f"{'PCA(' + str(p.get('reducir__n_components')) + ')' if p.get('reducir__n_components') else 'sin PCA'} | C={p['modelo__C']}")
resultados.sort_values("rank_test_score")[["config", "mean_test_score", "std_test_score"]].head(8).round(4)
```

### Caché de pasos costosos

Durante una búsqueda en malla, los pasos iniciales se recalculan con los mismos datos una y otra vez. El argumento `memory` guarda en disco los transformadores ya ajustados para reutilizarlos:

```python
from tempfile import mkdtemp
from shutil import rmtree

cache = mkdtemp()
pipe_cache = Pipeline([("escalar", StandardScaler()), ("pca", PCA(n_components=10)), ("modelo", SVC())], memory=cache)
pipe_cache.fit(X_ent, y_ent)
rmtree(cache)   # limpieza
```

## 7.7 Transformar también la variable objetivo

En regresión, a veces conviene modelar una transformación del objetivo (por ejemplo, $\log(\text{precio})$ cuando los precios tienen cola larga) y regresar las predicciones a la escala original. `TransformedTargetRegressor` lo hace de forma transparente:

```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import RidgeCV

casas = pd.read_csv("data/Saratoga/Saratoga.csv")
X_c, y_c = casas.drop(columns="price"), casas["price"]
prep_casas = make_column_transformer(
    (StandardScaler(), make_column_selector(dtype_include="number")),
    (OneHotEncoder(handle_unknown="ignore", drop="if_binary"), make_column_selector(dtype_exclude="number")),
)
directo = make_pipeline(prep_casas, RidgeCV())
con_log = TransformedTargetRegressor(regressor=make_pipeline(prep_casas, RidgeCV()), func=np.log, inverse_func=np.exp)

for nombre, m in [("precio directo", directo), ("log(precio)", con_log)]:
    mae = -cross_val_score(m, X_c, y_c, cv=10, scoring="neg_mean_absolute_error").mean()
    print(f"{nombre:<15} MAE = {mae:,.0f} USD")
```

En este caso el logaritmo **no** mejora el MAE. No es una receta mágica: es una opción más que se prueba con validación cruzada, igual que cualquier hiperparámetro.

## 7.8 Del cuaderno a producción: un predictor universal

Un *pipeline* entrenado contiene **todo** lo necesario para predecir a partir de datos crudos. Construyamos una función genérica que, dada una tabla con una columna objetivo, arme el preprocesamiento automáticamente, entrene, evalúe y guarde el modelo; y otra que lo cargue y prediga sobre datos nuevos.

```python
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import classification_report, mean_absolute_error

def construir_preprocesador():
    return make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
         make_column_selector(dtype_include="number")),
        (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
         make_column_selector(dtype_exclude="number")),
    )

def entrenar_y_guardar(ruta_csv, objetivo, archivo_modelo, tipo="clasificacion", **kwargs_csv):
    tabla = pd.read_csv(ruta_csv, **kwargs_csv).dropna(subset=[objetivo])
    X, y = tabla.drop(columns=objetivo), tabla[objetivo]
    estimador = HistGradientBoostingClassifier(random_state=0) if tipo == "clasificacion" \
        else HistGradientBoostingRegressor(random_state=0)
    modelo = make_pipeline(construir_preprocesador(), estimador)
    estrat = y if tipo == "clasificacion" else None
    X_e, X_p, y_e, y_p = train_test_split(X, y, test_size=0.2, random_state=0, stratify=estrat)
    modelo.fit(X_e, y_e)
    if tipo == "clasificacion":
        print(classification_report(y_p, modelo.predict(X_p), digits=3))
    else:
        print(f"MAE en prueba: {mean_absolute_error(y_p, modelo.predict(X_p)):,.2f}")
    modelo.fit(X, y)                      # reentrenamos con todos los datos antes de guardar
    joblib.dump(modelo, archivo_modelo)
    return modelo

def predecir(archivo_modelo, ruta_csv_nuevos, **kwargs_csv):
    modelo = joblib.load(archivo_modelo)
    nuevos = pd.read_csv(ruta_csv_nuevos, **kwargs_csv)
    columnas = modelo.feature_names_in_                   # las columnas con las que se entrenó
    nuevos = nuevos[columnas]
    salida = nuevos.copy()
    salida["prediccion"] = modelo.predict(nuevos)
    if hasattr(modelo, "predict_proba"):
        salida["confianza"] = modelo.predict_proba(nuevos).max(axis=1).round(3)
    return salida
```

Probémoslo con dos problemas distintos, **sin cambiar una sola línea** de las funciones. Primero, clasificación de especies de pingüinos:

```python
entrenar_y_guardar("data/pinguinos/pinguinos.csv", "species", "modelo_pinguinos.pkl")
```

Después, la regresión de precios de casas, y la predicción para casas cuyo precio se desconoce:

```python
entrenar_y_guardar("data/Saratoga/Saratoga.csv", "price", "modelo_casas.pkl", tipo="regresion")
predecir("modelo_casas.pkl", "data/Saratoga/Saratoga_desconocidos.csv", encoding="utf-8-sig") \
    [["livingArea", "bedrooms", "bathrooms", "waterfront", "prediccion"]].round(0)
```

Y la clasificación de tumores de mama, donde los datos nuevos incluso traen columnas extra que el modelo ignora:

```python
cancer = pd.read_csv("data/cancer/breast_cancer_dataset.csv")
print("Columnas de la tabla de entrenamiento:", cancer.shape[1], "| objetivo:", cancer.columns[-1])
entrenar_y_guardar("data/cancer/breast_cancer_dataset.csv", cancer.columns[-1], "modelo_cancer.pkl")
predecir("modelo_cancer.pkl", "data/cancer_desconocido.csv", encoding="utf-8-sig")[["mean radius", "mean area", "prediccion", "confianza"]]
```

```python
import os
for archivo in ["modelo_pinguinos.pkl", "modelo_casas.pkl", "modelo_cancer.pkl"]:
    os.remove(archivo)   # limpiamos los archivos de ejemplo
```

> **Buenas prácticas de despliegue.** Guarda junto al modelo: la versión de scikit-learn (los archivos `.pkl` no son portables entre versiones), la lista de columnas esperadas y sus tipos, la fecha y los datos de entrenamiento, y las métricas de validación. Y recuerda: nunca cargues un `.pkl` de origen desconocido.

## Resumen

* Un `Pipeline` encadena transformadores y un estimador final en un solo objeto con `fit`/`predict`.
* Dentro de la validación cruzada o de `GridSearchCV`, el *pipeline* se reajusta en cada pliegue: **elimina la fuga de datos** por diseño.
* `ColumnTransformer` aplica *pipelines* distintos a grupos de columnas; `make_column_selector` los elige por tipo. `FeatureUnion` combina transformaciones en paralelo.
* Los transformadores propios se escriben con `FunctionTransformer` (sin estado) o heredando de `BaseEstimator` y `TransformerMixin` (con estado).
* Las decisiones de preprocesamiento son **hiperparámetros**: se eligen con validación cruzada usando `paso__parametro`.
* `TransformedTargetRegressor` transforma el objetivo; `joblib` guarda el *pipeline* completo para producción.

## Ejercicios

1. ¿Qué método se llama sobre cada paso de un *pipeline* de tres pasos durante `fit`? ¿Y durante `predict`?
2. ¿Por qué el constructor de un transformador propio no debe contener lógica (validaciones, cálculos)?
3. **Práctica.** Agrega al `RecortadorPercentiles` un parámetro `por_columna` que permita usar percentiles distintos para cada columna. Comprueba que funciona con `GridSearchCV`.
4. **Práctica.** Usa `GridSearchCV` para decidir, en el problema de cáncer de mama, entre `SimpleImputer(strategy="mean")`, `"median"` y `KNNImputer()` (después de quitar aleatoriamente un 10% de los valores).
5. **Práctica.** Modifica `entrenar_y_guardar` para que también guarde un diccionario con la versión de scikit-learn, las columnas y las métricas, y para que `predecir` verifique la versión al cargar.
6. ¿Qué riesgo tiene usar `remainder="passthrough"` en un predictor universal?

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. Durante `fit`: `fit_transform` en los dos primeros pasos y `fit` en el último. Durante `predict`: `transform` en los dos primeros y `predict` en el último.
2. Porque `clone` y `set_params` crean y modifican estimadores asignando atributos directamente; si el constructor transforma los argumentos, `get_params` devuelve valores distintos a los recibidos y las copias no son equivalentes.
3. Recibe listas en `inferior` y `superior`; NumPy aplica percentiles por columna.
4. Malla: `{"imputar": [SimpleImputer(strategy="mean"), SimpleImputer(strategy="median"), KNNImputer()]}`.
5. `joblib.dump({"modelo": modelo, "sklearn": sklearn.__version__, ...}, archivo)`.
6. Podría dejar pasar identificadores, texto libre o columnas con información de la etiqueta, y fallar si los datos nuevos traen columnas distintas.
</details>
