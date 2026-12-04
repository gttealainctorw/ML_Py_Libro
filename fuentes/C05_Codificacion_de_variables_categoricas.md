# Capítulo 5. Codificación de variables categóricas

En casi cualquier tabla real aparecen columnas que no son números: **color**, **ciudad**, **tipo de cliente**, **nivel educativo**, **especie**. Son variables **categóricas**. El problema es que la gran mayoría de los algoritmos solo entienden números: multiplican, suman y calculan distancias.

La tentación inmediata es sustituir cada categoría por un número cualquiera (rojo = 1, azul = 2, verde = 3). Pero eso inventa una información que no existe: para el modelo, "verde" sería "mayor" que "rojo", y la "distancia" entre rojo y verde sería el doble que entre rojo y azul. Codificar bien consiste en traducir las categorías a números **sin inventar relaciones** y **sin perder las que sí existen**.

En este capítulo veremos:

* los tipos de variables categóricas y por qué importa distinguirlos;
* la codificación **one-hot** (con sus trampas: multicolinealidad, categorías nuevas, alta cardinalidad);
* la codificación **ordinal** respetando el orden correcto;
* codificaciones para alta cardinalidad: **frecuencia** y **por objetivo** (*target encoding*), con su riesgo de fuga;
* la codificación **cíclica** para variables como el mes o la hora;
* cómo integrar todo en un `ColumnTransformer`.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 5.1 Tipos de variables categóricas

| Tipo | Definición | Ejemplos | Codificación típica |
|---|---|---|---|
| **Nominal** | Categorías sin orden | color, ciudad, especie, método de pago | One-hot |
| **Ordinal** | Categorías con un orden natural | talla (S < M < L), nivel educativo, satisfacción (baja < media < alta) | Ordinal (enteros en orden) |
| **Binaria** | Solo dos valores | sí/no, tiene aire acondicionado | 0/1 |
| **Alta cardinalidad** | Muchísimas categorías | código postal, ID de producto, nombre de municipio | Frecuencia, objetivo, *hashing*, *embeddings* |
| **Cíclica** | Categorías que "dan la vuelta" | mes, día de la semana, hora | Seno y coseno |

> **Cuidado con los números disfrazados.** Una columna puede ser numérica en el archivo y categórica en la realidad: un código postal (`06700`), un código de producto o la variable `Genre` del conjunto de películas (1 = acción, 2 = comedia…). Sumar o promediar códigos postales no tiene sentido. Antes de modelar, revisa el **significado** de cada columna, no solo su `dtype`.

Usaremos una tabla pequeña del repositorio para los ejemplos:

```python
datos = pd.read_csv("data/datos_para_codificar.csv")
datos
```

```python
datos.dtypes
```

`color` y `ciudad` son nominales; `nivel_educativo`, `satisfaccion` y `talla` son ordinales.

## 5.2 El error de numerar categorías nominales

Para ver el daño que hace numerar arbitrariamente, construyamos un ejemplo donde el precio de un producto depende del color de forma **no monótona**: el azul es caro y el rojo y el verde baratos.

```python
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
colores = rng.choice(["rojo", "azul", "verde"], size=300)
precio = pd.Series(colores).map({"rojo": 100, "azul": 180, "verde": 110}).values + rng.normal(0, 5, 300)

# Codificación "ingenua": rojo=1, azul=2, verde=3
x_ingenuo = pd.Series(colores).map({"rojo": 1, "azul": 2, "verde": 3}).values.reshape(-1, 1)
# Codificación one-hot
x_onehot = pd.get_dummies(colores, dtype=float).values

r2_ingenuo = LinearRegression().fit(x_ingenuo, precio).score(x_ingenuo, precio)
r2_onehot = LinearRegression().fit(x_onehot, precio).score(x_onehot, precio)
print(f"R² con números arbitrarios: {r2_ingenuo:.3f}")
print(f"R² con one-hot:            {r2_onehot:.3f}")
```

Con números arbitrarios, el modelo lineal está obligado a suponer que el precio crece (o decrece) **en línea recta** de rojo a azul a verde, y no puede capturar que azul es el más caro. Con one-hot, cada color recibe su propio coeficiente libre.

> Los **árboles de decisión** sí pueden "trocear" una codificación arbitraria con varias preguntas sucesivas, por lo que sufren menos con ella; aun así, necesitan más divisiones y generalizan peor.

## 5.3 Codificación one-hot

Se crea una columna binaria por categoría: vale 1 si la instancia pertenece a esa categoría y 0 en caso contrario. Si `color` toma los valores rojo, azul y verde:

| color | color_azul | color_rojo | color_verde |
|---|---|---|---|
| rojo | 0 | 1 | 0 |
| azul | 1 | 0 | 0 |
| verde | 0 | 0 | 1 |

Geométricamente, cada categoría se convierte en un **vértice de un símplex**: todas las categorías están a la **misma distancia** entre sí ($\sqrt 2$). No hay órdenes ni distancias inventadas.

### `pd.get_dummies` frente a `OneHotEncoder`

pandas ofrece una forma rápida:

```python
pd.get_dummies(datos[["color", "ciudad"]], dtype=int)
```

Es cómoda para explorar, pero **peligrosa en producción**: `get_dummies` crea columnas según las categorías que *ve en ese momento*. Si mañana llega un lote sin ninguna casa en "Puebla", la columna `ciudad_Puebla` simplemente no existirá y el modelo recibirá una tabla con otra forma. `OneHotEncoder` **memoriza** las categorías vistas en `fit` y siempre produce las mismas columnas:

```python
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
ohe.fit(datos[["color", "ciudad"]])
print("Categorías aprendidas:", ohe.categories_)

nuevo = pd.DataFrame({"color": ["azul", "morado"], "ciudad": ["CDMX", "Tijuana"]})
pd.DataFrame(ohe.transform(nuevo), columns=ohe.get_feature_names_out())
```

La fila con "morado" y "Tijuana" (categorías **nunca vistas**) queda con ceros en todas las columnas de esas variables, gracias a `handle_unknown="ignore"`. Sin esa opción, `transform` lanzaría un error. Es una decisión de diseño: ¿prefieres que el sistema falle ruidosamente ante algo inesperado o que lo trate como "ninguna categoría conocida"?

### Matrices dispersas

Por defecto `OneHotEncoder` devuelve una **matriz dispersa** (*sparse*): solo guarda las posiciones de los unos. Con miles de categorías ahorra muchísima memoria. Usamos `sparse_output=False` solo para poder mirar el resultado.

```python
ohe_sparse = OneHotEncoder().fit(datos[["ciudad"]])
m = ohe_sparse.transform(datos[["ciudad"]])
print(type(m), "| forma:", m.shape, "| elementos no nulos guardados:", m.nnz)
```

### La trampa de las variables *dummy*

Las columnas one-hot de una variable **siempre suman 1**. Si el modelo tiene intercepto (una columna de unos), esa columna es combinación lineal exacta de las dummies: hay **multicolinealidad perfecta**. En una regresión lineal sin regularizar, la matriz $X^TX$ deja de ser invertible y los coeficientes no son únicos (lo demostraremos en el cap. 9).

```python
X_dummy = np.c_[np.ones(300), x_onehot]                  # intercepto + 3 dummies
print("Rango de X:", np.linalg.matrix_rank(X_dummy), "de", X_dummy.shape[1], "columnas")
print("Determinante de XᵀX:", np.linalg.det(X_dummy.T @ X_dummy).round(6))
```

La solución clásica es **eliminar una categoría** (que se convierte en la *categoría de referencia*) con `drop="first"`; los coeficientes de las demás se interpretan como la diferencia respecto a la referencia. Para variables binarias, `drop="if_binary"` deja una sola columna:

```python
ohe_drop = OneHotEncoder(drop="first", sparse_output=False).fit(datos[["color"]])
print(ohe_drop.get_feature_names_out())

modelo = LinearRegression().fit(OneHotEncoder(drop="first", sparse_output=False).fit_transform(colores.reshape(-1, 1)), precio)
print(f"Intercepto (precio medio de 'azul', la referencia): {modelo.intercept_:.1f}")
print(f"Coeficientes (diferencia de rojo y verde respecto a azul): {modelo.coef_.round(1)}")
```

¿Cuándo eliminar una categoría?

* **Regresión lineal sin regularizar** o cuando se quieren interpretar coeficientes: sí.
* **Modelos regularizados** (Ridge, Lasso, logística con penalización): no es necesario; la penalización ya hace única la solución y conservar todas las categorías trata a todas por igual.
* **Árboles y redes neuronales**: no es necesario.

### Categorías poco frecuentes

Las categorías rarísimas aportan poca información y aumentan el riesgo de sobreajuste. `OneHotEncoder` puede agruparlas en una sola columna "infrecuente" con `min_frequency` o `max_categories`:

```python
peliculas = pd.read_csv("data/peliculas/peliculas_2014_2015.csv", encoding="utf-8-sig")
# Algunas columnas numéricas traen basura de captura (por ejemplo, "|"); la convertimos en faltante
for c in ["Budget", "Screens", "Sequel", "Gross"]:
    peliculas[c] = pd.to_numeric(peliculas[c], errors="coerce")
generos = peliculas[["Genre"]].astype(str)        # el género viene codificado como número: es nominal
print(generos["Genre"].value_counts().to_dict())

ohe_raras = OneHotEncoder(min_frequency=10, sparse_output=False).fit(generos)
print(ohe_raras.get_feature_names_out())
```

## 5.4 Codificación ordinal

Cuando las categorías tienen un **orden natural**, conviene conservarlo con un solo número entero por categoría. El punto crítico es **especificar el orden**: por defecto, `OrdinalEncoder` ordena alfabéticamente, ¡y "Alta" < "Baja" < "Media" no es el orden que queremos!

```python
from sklearn.preprocessing import OrdinalEncoder

print("Orden alfabético (incorrecto):",
      OrdinalEncoder().fit(datos[["satisfaccion"]]).categories_)

orden = [
    ["Primaria", "Secundaria", "Preparatoria", "Universidad", "Posgrado"],   # nivel_educativo
    ["Baja", "Media", "Alta"],                                               # satisfaccion
    ["S", "M", "L", "XL"],                                                   # talla
]
ord_enc = OrdinalEncoder(categories=orden, handle_unknown="use_encoded_value", unknown_value=-1)
cods = ord_enc.fit_transform(datos[["nivel_educativo", "satisfaccion", "talla"]])
pd.concat([datos[["nivel_educativo", "satisfaccion", "talla"]],
           pd.DataFrame(cods, columns=["niv_cod", "sat_cod", "talla_cod"])], axis=1)
```

Con `handle_unknown="use_encoded_value"` y `unknown_value=-1`, una categoría desconocida (por ejemplo, una talla "XXL" no vista) se codifica como −1 en lugar de provocar un error, lo que permite detectarla fácilmente.

> **La suposición oculta.** La codificación ordinal supone que los "saltos" entre categorías son **iguales**: pasar de Primaria a Secundaria vale lo mismo que pasar de Universidad a Posgrado. Si esa suposición no es razonable, se puede usar one-hot (perdiendo el orden), asignar valores a mano (por ejemplo, años de escolaridad: 6, 9, 12, 16, 18) o usar modelos de árboles, a los que solo les importa el orden.

> **`LabelEncoder` es para la etiqueta.** Scikit-learn tiene también `LabelEncoder`, pero está diseñado para codificar la **variable objetivo** `y` (una sola columna), no las características. Para las características, usa `OrdinalEncoder`.

## 5.5 Variables de alta cardinalidad

Una columna con 2,000 municipios produciría 2,000 columnas one-hot, casi todas con muy pocos unos. Hay varias alternativas.

### Codificación por frecuencia

Sustituir cada categoría por su **frecuencia** (o proporción) en el conjunto de entrenamiento. Es simple y a veces sorprendentemente útil (la popularidad de una categoría suele ser informativa), pero categorías distintas con la misma frecuencia se vuelven indistinguibles.

```python
municipios = pd.read_csv("data/ciudades_mex/municipios_extendido.csv", encoding="utf-8-sig")
print(municipios.shape)
municipios.head()
```

```python
col = "NOM_ENT"   # entidad federativa a la que pertenece cada municipio
frecuencias = municipios[col].value_counts(normalize=True)
print(f"La columna '{col}' tiene {municipios[col].nunique()} categorías distintas")
municipios[col].map(frecuencias).head()
```

### Codificación por objetivo (*target encoding*)

Sustituye cada categoría por el **promedio de la variable objetivo** en esa categoría (en clasificación binaria, la proporción de positivos). Captura directamente la relación entre la categoría y lo que queremos predecir, en una sola columna.

Para categorías con pocas observaciones, el promedio es muy ruidoso. Por eso se usa un promedio **suavizado** que encoge hacia la media global $\bar y$:

$$\text{TE}(c) = \frac{n_c\, \bar y_c + m\, \bar y}{n_c + m},$$

donde $n_c$ es el número de observaciones de la categoría $c$, $\bar y_c$ su media y $m$ controla la fuerza del encogimiento. Con pocas observaciones, $\text{TE}(c)\approx \bar y$; con muchas, $\text{TE}(c) \approx \bar y_c$. (Es exactamente un estimador bayesiano empírico).

**El peligro: fuga de datos.** Si calculamos el promedio de $y$ incluyendo la propia fila, la codificación contiene información de su propia etiqueta. Para una categoría con una sola observación, ¡la codificación *es* la etiqueta! El modelo aprende a confiar en ella ciegamente y fracasa con datos nuevos. Veámoslo con categorías **completamente aleatorias**, sin ninguna relación con la etiqueta:

```python
from sklearn.preprocessing import TargetEncoder
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(1)
n = 2000
cat_aleatoria = rng.integers(0, 800, n).astype(str).reshape(-1, 1)   # 800 categorías sin información
y_aleat = rng.integers(0, 2, n)
c_ent, c_pru, y_ent, y_pru = train_test_split(cat_aleatoria, y_aleat, test_size=0.3, random_state=0)

# MAL: promedio de y por categoría calculado "a mano" sobre el entrenamiento, incluyendo la propia fila
medias = pd.Series(y_ent).groupby(c_ent.ravel()).mean()
x_ent_mal = pd.Series(c_ent.ravel()).map(medias).values.reshape(-1, 1)
x_pru_mal = pd.Series(c_pru.ravel()).map(medias).fillna(y_ent.mean()).values.reshape(-1, 1)
clf = LogisticRegression().fit(x_ent_mal, y_ent)
print(f"Codificación ingenua → exactitud entrenamiento: {clf.score(x_ent_mal, y_ent):.3f}, prueba: {clf.score(x_pru_mal, y_pru):.3f}")

# BIEN: TargetEncoder usa validación cruzada interna (cross fitting) en fit_transform
te = TargetEncoder(target_type="binary", random_state=0)
x_ent_bien = te.fit_transform(c_ent, y_ent)
x_pru_bien = te.transform(c_pru)
clf = LogisticRegression().fit(x_ent_bien, y_ent)
print(f"TargetEncoder        → exactitud entrenamiento: {clf.score(x_ent_bien, y_ent):.3f}, prueba: {clf.score(x_pru_bien, y_pru):.3f}")
```

La codificación ingenua "aprende" una relación que no existe (exactitud alta en entrenamiento, azar en prueba). `TargetEncoder` de scikit-learn evita la fuga con **ajuste cruzado** (*cross fitting*): durante `fit_transform`, la codificación de cada fila se calcula con un modelo ajustado en los **otros** pliegues, de modo que ninguna fila ve su propia etiqueta. Después, `transform` usa la codificación aprendida con todo el entrenamiento.

> **Importante.** Por ese mecanismo, en `TargetEncoder` **`fit(X, y).transform(X)` no es lo mismo que `fit_transform(X, y)`**. Usa siempre `fit_transform` con los datos de entrenamiento (o, mejor aún, ponlo dentro de un `Pipeline`, que lo hace automáticamente).

### Otras opciones

* **Hashing** (`FeatureHasher`): aplica una función *hash* a la categoría para mandarla a un número fijo de columnas. No requiere memorizar las categorías, pero distintas categorías pueden colisionar.
* **Embeddings**: representaciones vectoriales densas aprendidas por una red neuronal (cap. 18 y libro de Deep Learning).
* **Agrupar por conocimiento del dominio**: municipio → estado → región.
* **Modelos con soporte nativo**: `HistGradientBoostingClassifier(categorical_features=...)`, CatBoost, LightGBM manejan categorías internamente.

## 5.6 Variables cíclicas

El mes 12 (diciembre) y el mes 1 (enero) son vecinos, pero como números están a distancia 11. Para variables cíclicas con periodo $P$ (12 meses, 7 días, 24 horas), se usan dos columnas:

$$x_{\sin} = \sin\left(\frac{2\pi x}{P}\right), \qquad x_{\cos} = \cos\left(\frac{2\pi x}{P}\right).$$

Cada valor se convierte en un punto sobre un círculo; la distancia entre diciembre y enero vuelve a ser pequeña.

```python
meses = np.arange(1, 13)
seno, coseno = np.sin(2 * np.pi * meses / 12), np.cos(2 * np.pi * meses / 12)

fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2))
ejes[0].scatter(meses, np.zeros(12)); ejes[0].set_yticks([])
for m in meses: ejes[0].annotate(str(m), (m, 0.002), ha="center")
ejes[0].set_title("Mes como número: 12 y 1 quedan lejos")
ejes[1].scatter(seno, coseno)
for m, s, c in zip(meses, seno, coseno): ejes[1].annotate(str(m), (s * 1.1, c * 1.1), ha="center", va="center")
ejes[1].set_aspect("equal"); ejes[1].set_title("Codificación seno/coseno: 12 y 1 son vecinos")
plt.tight_layout(); plt.show()

dist = lambda a, b: np.hypot(seno[a - 1] - seno[b - 1], coseno[a - 1] - coseno[b - 1])
print(f"Distancia dic–ene: {dist(12, 1):.3f}   |   distancia ene–jul: {dist(1, 7):.3f}")
```

¿Por qué no basta con el seno solo? Porque $\sin$ toma el mismo valor en dos meses distintos: febrero y abril tienen ambos $\sin = 0.866$. Con las dos coordenadas, cada mes tiene una posición única en el círculo.

## 5.7 Todo junto: un `ColumnTransformer` completo

Usemos el conjunto de **pingüinos** del archipiélago Palmer: queremos predecir la especie a partir de la isla, el sexo y las medidas corporales.

```python
ping = pd.read_csv("data/pinguinos/pinguinos.csv")
print(ping.shape)
print(ping.isna().sum().to_dict())
ping.head()
```

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ping = ping.dropna(subset=["bill_length_mm"])           # 2 filas sin ninguna medida
X = ping.drop(columns="species")
y = ping["species"]
X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

numericas = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
nominales = ["island", "sex"]

preprocesador = ColumnTransformer([
    ("num", StandardScaler(), numericas),
    ("cat", Pipeline([("imputar", SimpleImputer(strategy="most_frequent")),     # 'sex' tiene faltantes
                      ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), nominales),
], verbose_feature_names_out=False)

modelo = make_pipeline(preprocesador, LogisticRegression(max_iter=1000))
modelo.fit(X_ent, y_ent)
print(f"Exactitud en prueba: {modelo.score(X_pru, y_pru):.3f}")
pd.DataFrame(preprocesador.transform(X_ent.head()), columns=preprocesador.get_feature_names_out()).round(2)
```

¿Ayuda la isla a predecir la especie? Comparemos con y sin las variables categóricas:

```python
solo_num = make_pipeline(ColumnTransformer([("num", StandardScaler(), numericas)]), LogisticRegression(max_iter=1000))
print(f"Solo numéricas:         {cross_val_score(solo_num, X_ent, y_ent, cv=10).mean():.3f}")
print(f"Numéricas + categóricas: {cross_val_score(modelo, X_ent, y_ent, cv=10).mean():.3f}")
pd.crosstab(ping["island"], ping["species"])
```

La tabla cruzada lo explica: la especie *Gentoo* solo vive en Biscoe y *Chinstrap* solo en Dream. La isla es muy informativa.

## 5.8 Comparación de estrategias

Para cerrar, comparemos varias codificaciones en un mismo problema, con la variable categórica de alta cardinalidad del conjunto de películas:

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import FunctionTransformer

pel = peliculas.dropna(subset=["Genre", "Budget", "Screens", "Sequel", "Gross"]).copy()
pel["Genre"] = pel["Genre"].astype(str)
pel["log_gross"] = np.log1p(pel["Gross"])
X_p = pel[["Genre", "Budget", "Screens", "Sequel"]]
y_p = pel["log_gross"]

def con(codificador):
    return make_pipeline(ColumnTransformer([("cat", codificador, ["Genre"])], remainder="passthrough"),
                         HistGradientBoostingRegressor(random_state=0))

estrategias = {
    "Sin la variable": make_pipeline(ColumnTransformer([("drop", "drop", ["Genre"])], remainder="passthrough"),
                                     HistGradientBoostingRegressor(random_state=0)),
    "Ordinal (arbitrario)": con(OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    "One-hot": con(OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    "Target encoding": con(TargetEncoder(random_state=0)),
}
for nombre, m in estrategias.items():
    r2 = cross_val_score(m, X_p, y_p, cv=5, scoring="r2")
    print(f"{nombre:<22} R² = {r2.mean():.3f} ± {r2.std():.3f}")
```

Dos lecciones. Primera: con tan pocos datos (~200 películas) la incertidumbre es enorme (mira las desviaciones) y **el género no ayuda**: ninguna codificación supera claramente a eliminar la variable. No toda columna categórica merece estar en el modelo; la validación cruzada es la que decide. Segunda: no hay un ganador universal entre codificaciones; depende del modelo, de la cardinalidad y de la cantidad de datos. Con modelos de árboles, la codificación ordinal arbitraria suele funcionar razonablemente; con modelos lineales y basados en distancias, one-hot es más seguro.

## Resumen

* Distingue variables **nominales**, **ordinales**, **binarias**, de **alta cardinalidad** y **cíclicas**: cada una pide una codificación distinta.
* **One-hot** para nominales: no inventa órdenes. Usa `OneHotEncoder` (no `get_dummies`) en modelos que irán a producción; controla las categorías nuevas con `handle_unknown`, y las raras con `min_frequency`.
* La **trampa de las dummies**: con intercepto y sin regularización, elimina una categoría (`drop="first"`).
* **Ordinal** para variables con orden, **especificando el orden** explícitamente.
* Para **alta cardinalidad**: frecuencia, *target encoding* con ajuste cruzado (`TargetEncoder`), *hashing* o *embeddings*.
* Variables **cíclicas**: seno y coseno.
* Como cualquier transformación, los codificadores se ajustan **solo con entrenamiento**; el *target encoding* es el caso más peligroso de fuga.

## Ejercicios

1. Clasifica cada variable como nominal, ordinal, binaria, cíclica o de alta cardinalidad: tipo de sangre, mes de nacimiento, CURP, calificación en estrellas (1–5), tiene seguro médico, marca de automóvil, día de la semana.
2. ¿Por qué `pd.get_dummies` puede romper un modelo en producción? Escribe un ejemplo con dos lotes de datos que lo demuestre.
3. En la regresión de precios por color, interpreta el intercepto y los coeficientes cuando la categoría de referencia es "rojo" en lugar de "azul".
4. ¿Por qué la codificación por objetivo sin ajuste cruzado produce fuga de datos? ¿Qué sucede en el caso extremo de categorías con una sola observación?
5. **Práctica.** Con `data/Saratoga/Saratoga.csv`, compara el RMSE (validación cruzada) de una regresión `Ridge` que use `heating`, `fuel` y `sewer` codificadas con: (a) `OrdinalEncoder`, (b) `OneHotEncoder`. Incluye las variables numéricas estandarizadas.
6. **Práctica.** Crea una variable "hora del día" (0–23) y una etiqueta que dependa de si es de noche (22–5 h). Compara un k-NN usando la hora como número y usando seno/coseno.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. Tipo de sangre: nominal; mes: cíclica; CURP: alta cardinalidad (en realidad un identificador, no debería usarse); estrellas: ordinal; seguro: binaria; marca: nominal (posiblemente alta cardinalidad); día de la semana: cíclica.
2. Si un lote no contiene alguna categoría, la columna correspondiente no se crea y la matriz tiene otra forma o columnas en otro orden.
3. El intercepto sería el precio medio del rojo (~100) y los coeficientes, las diferencias de azul (~+80) y verde (~+10) respecto al rojo.
4. Porque la codificación de una fila usa su propia etiqueta. Con una sola observación, la codificación es exactamente la etiqueta: el modelo obtiene la respuesta "gratis" en entrenamiento.
5. One-hot suele ser igual o mejor para un modelo lineal, porque no impone un orden arbitrario.
6. Seno/coseno debería ganar cerca de la medianoche, donde 23 y 0 son vecinos.
</details>
