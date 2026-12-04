# Capítulo 6. Tratamiento de valores faltantes

Tarde o temprano, todo conjunto de datos real tiene huecos: celdas vacías, registros incompletos, sensores que fallaron, encuestados que no respondieron, sistemas que no capturaron un campo. En Python se representan con `NaN` (*Not a Number*) o `None`; en R, con `NA`. Todos significan lo mismo: **información que no está disponible**.

La mayoría de los estimadores de scikit-learn no aceptan `NaN`: lanzan un error. Pero el problema de fondo no es técnico sino estadístico: **la forma en que tratemos los faltantes puede sesgar el modelo**. Un profesor que encuentra preguntas en blanco en un examen puede ignorarlas, calificarlas con cero o intentar deducir qué habría contestado el alumno; cada decisión cuenta una historia distinta sobre lo que el alumno sabe.

En este capítulo veremos:

* cómo diagnosticar los faltantes (cuántos, dónde, con qué patrón);
* los **mecanismos** de pérdida de datos (MCAR, MAR, MNAR) y por qué determinan qué estrategia es válida;
* la eliminación de filas y columnas, y sus riesgos;
* la imputación simple, con **indicadores** de faltante;
* la imputación por **vecinos** y la **iterativa** (multivariada);
* una comparación experimental de estrategias;
* cómo hacerlo todo sin fuga de datos.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 6.1 Diagnosticar los faltantes

```python
datos = pd.read_csv("data/datos_con_faltantes.csv")
print(datos.shape)
datos.head(8)
```

El primer paso siempre es una **radiografía** de los faltantes:

```python
resumen = pd.DataFrame({
    "faltantes": datos.isna().sum(),
    "porcentaje": (datos.isna().mean() * 100).round(1),
    "tipo": datos.dtypes.astype(str),
}).sort_values("faltantes", ascending=False)
resumen
```

Además del conteo, importa el **patrón**: ¿faltan valores en las mismas filas? ¿Hay columnas casi vacías? Un mapa de calor de `isna()` lo muestra de un vistazo:

```python
fig, eje = plt.subplots(figsize=(8, 4))
eje.imshow(datos.isna().T, aspect="auto", cmap="Greys", interpolation="nearest")
eje.set_yticks(range(datos.shape[1]), datos.columns); eje.set_xlabel("Fila"); eje.grid(False)
eje.set_title("Mapa de faltantes (negro = faltante)"); plt.show()

print("Filas completas:", datos.dropna().shape[0], "de", len(datos))
print("Combinaciones de faltantes más comunes:")
print(datos.isna().value_counts().head())
```

`sensor_z` tiene una proporción muy alta de faltantes. Cuando una columna está casi vacía, a menudo lo más sensato es **eliminarla**: imputar el 80% de una variable es, en esencia, inventarla.

## 6.2 Mecanismos de pérdida de datos

Donald Rubin (1976) clasificó los mecanismos por los que se pierden datos. Es la teoría más importante del capítulo, porque **la validez de cada estrategia depende del mecanismo**.

Sea $R$ el indicador de que un valor falta y $Y_{\text{obs}}$, $Y_{\text{falt}}$ las partes observada y faltante de los datos.

* **MCAR** (*Missing Completely At Random*, completamente al azar): la probabilidad de que un dato falte no depende de nada: $P(R \mid Y_{\text{obs}}, Y_{\text{falt}}) = P(R)$. Ejemplo: un tubo de ensayo se cae al azar. Es el caso más benigno: eliminar filas pierde información, pero **no sesga**.
* **MAR** (*Missing At Random*, al azar condicional): la probabilidad de faltar depende de **otras variables observadas**, pero no del valor faltante en sí: $P(R \mid Y_{\text{obs}}, Y_{\text{falt}}) = P(R\mid Y_{\text{obs}})$. Ejemplo: los jóvenes responden menos la pregunta del ingreso, pero, *dada la edad*, que alguien responda o no es independiente de cuánto gana. La imputación que **usa las otras variables** (vecinos, iterativa) puede corregir el sesgo.
* **MNAR** (*Missing Not At Random*, no al azar): la probabilidad de faltar depende **del propio valor faltante**. Ejemplo: las personas con ingresos muy altos tienden a no declararlos; un sensor de temperatura deja de registrar cuando hace demasiado calor. Ninguna imputación basada solo en los datos observados lo corrige del todo; ayuda conocer el dominio y añadir **indicadores** de faltante.

Simulemos los tres mecanismos sobre una variable de ingreso relacionada con la edad, y observemos qué pasa con la media si simplemente eliminamos los faltantes:

```python
rng = np.random.default_rng(0)
n = 5000
edad = rng.uniform(20, 65, n)
ingreso = 8000 + 600 * edad + rng.normal(0, 6000, n)       # el ingreso crece con la edad

mascaras = {
    "MCAR": rng.uniform(size=n) < 0.3,                                     # 30% al azar
    "MAR (depende de la edad)": rng.uniform(size=n) < np.where(edad < 35, 0.6, 0.1),
    "MNAR (depende del ingreso)": rng.uniform(size=n) < np.where(ingreso > np.quantile(ingreso, 0.7), 0.7, 0.1),
}
print(f"Media verdadera del ingreso: {ingreso.mean():,.0f}")
fig, ejes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for eje, (nombre, falta) in zip(ejes, mascaras.items()):
    eje.scatter(edad[~falta], ingreso[~falta], s=3, alpha=0.3, label="observado")
    eje.scatter(edad[falta], ingreso[falta], s=3, alpha=0.3, c="r", label="faltante")
    eje.set_title(f"{nombre}\nmedia sin faltantes = {ingreso[~falta].mean():,.0f}")
    eje.set_xlabel("Edad")
ejes[0].set_ylabel("Ingreso"); ejes[0].legend(markerscale=4); plt.tight_layout(); plt.show()
```

* En **MCAR**, la media de los datos observados coincide con la verdadera.
* En **MAR**, faltan sobre todo los jóvenes (que ganan menos): la media observada se **sobreestima**. Pero como el faltante depende de la edad, que sí observamos, un modelo que use la edad puede corregirlo.
* En **MNAR**, faltan sobre todo los ingresos altos: la media observada se **subestima**, y la edad solo corrige una parte.

> **¿Cómo saber cuál es el mecanismo?** No se puede probar con certeza a partir de los datos (justamente porque no vemos lo que falta). Pero se puede investigar: comparar las demás variables entre filas con y sin faltante (si difieren, no es MCAR), preguntar cómo se recogieron los datos y usar el conocimiento del dominio.

```python
falta = mascaras["MAR (depende de la edad)"]
print(f"Edad media de quienes SÍ reportan ingreso: {edad[~falta].mean():.1f}")
print(f"Edad media de quienes NO reportan ingreso: {edad[falta].mean():.1f}  → evidencia contra MCAR")
```

## 6.3 Eliminar

### Eliminar filas (*listwise deletion*)

`dropna()` elimina toda fila con al menos un faltante. Es válido si los datos son MCAR y quedan suficientes filas. Pero tiene dos problemas:

1. **Pérdida de información:** con 10 columnas y 5% de faltantes independientes en cada una, solo el $0.95^{10}\approx 60\%$ de las filas queda completo.
2. **Sesgo** si el mecanismo no es MCAR (como acabamos de ver).
3. **En producción no sirve:** si llega una casa sin el dato de antigüedad, no podemos "eliminarla"; hay que predecir algo.

```python
p, k = 0.05, np.arange(1, 31)
plt.plot(k, (1 - p) ** k * 100, "o-")
plt.xlabel("Número de columnas con 5% de faltantes (independientes)"); plt.ylabel("% de filas completas")
plt.title("La eliminación de filas desperdicia datos muy rápido"); plt.show()
```

### Eliminar columnas

Si una variable tiene una proporción altísima de faltantes (digamos, más de 50–70%) y no es crucial, eliminarla suele ser lo más honesto. Pero antes pregúntate si **el hecho de que falte es informativo** (sección 6.5).

## 6.4 Imputación simple

**Imputar** es rellenar los huecos con un valor plausible. `SimpleImputer` ofrece cuatro estrategias por columna:

| Estrategia | Valor imputado | Cuándo usarla |
|---|---|---|
| `"mean"` | media de la columna | variables numéricas simétricas |
| `"median"` | mediana | numéricas sesgadas o con atípicos |
| `"most_frequent"` | moda | categóricas (y numéricas discretas) |
| `"constant"` | un valor fijo (`fill_value`) | categóricas ("Desconocido"), o cuando el faltante significa 0 |

```python
from sklearn.impute import SimpleImputer

num = datos[["edad", "ingreso", "gasto"]]
for estrategia in ["mean", "median"]:
    imp = SimpleImputer(strategy=estrategia).fit(num)
    print(f"{estrategia:>7}: {dict(zip(num.columns, imp.statistics_.round(1)))}")
```

### El costo oculto de la imputación simple

Rellenar con la media es rápido, pero **distorsiona la distribución**: todos los valores imputados son idénticos, así que la **varianza se reduce** y las **correlaciones se debilitan** (los valores imputados no "siguen" a las demás variables).

```python
x_mar = ingreso.copy(); x_mar[mascaras["MCAR"]] = np.nan
imputado = SimpleImputer(strategy="mean").fit_transform(x_mar.reshape(-1, 1)).ravel()

fig, ejes = plt.subplots(1, 2, figsize=(12, 4))
ejes[0].hist(ingreso, bins=60, alpha=0.5, label="verdadero"); ejes[0].hist(imputado, bins=60, alpha=0.5, label="imputado con la media")
ejes[0].legend(); ejes[0].set_title("Un pico artificial en la media")
ejes[1].scatter(edad, imputado, s=3, alpha=0.3); ejes[1].set_xlabel("Edad"); ejes[1].set_ylabel("Ingreso imputado")
ejes[1].set_title("Los imputados ignoran la relación con la edad"); plt.tight_layout(); plt.show()

print(f"Desviación estándar verdadera: {ingreso.std():,.0f}  |  tras imputar con la media: {imputado.std():,.0f}")
print(f"Correlación edad-ingreso verdadera: {np.corrcoef(edad, ingreso)[0,1]:.3f}  |  tras imputar: {np.corrcoef(edad, imputado)[0,1]:.3f}")
```

Para modelos predictivos esto suele ser tolerable (sobre todo con pocos faltantes), pero conviene saberlo, y para análisis estadísticos (intervalos de confianza, pruebas de hipótesis) puede ser grave.

### Variables categóricas

Para categóricas, la moda o una categoría nueva `"Desconocido"`. Esta última suele ser mejor: no finge saber algo que no sabemos y deja que el modelo aprenda si "no se sabe" es informativo.

```python
ping = pd.read_csv("data/pinguinos/pinguinos.csv")
print("Faltantes en sex:", ping["sex"].isna().sum())
imp_const = SimpleImputer(strategy="constant", fill_value="Desconocido")
print(pd.Series(imp_const.fit_transform(ping[["sex"]]).ravel()).value_counts())
```

## 6.5 Indicadores de faltante: cuando la ausencia es información

En muchos problemas, **que un dato falte dice algo**. Un cliente que no declara ingresos, un paciente sin cierto análisis de laboratorio (quizá el médico no lo consideró necesario), una casa sin dato de "año de remodelación" (quizá nunca se remodeló). Agregar una columna binaria "¿estaba faltante?" permite que el modelo lo aprenda. `SimpleImputer(add_indicator=True)` y `MissingIndicator` lo hacen automáticamente:

```python
imp_ind = SimpleImputer(strategy="median", add_indicator=True).set_output(transform="pandas")
imp_ind.fit_transform(num).head(8)
```

Veamos su efecto en un problema MNAR, donde faltar está relacionado con la etiqueta:

```python
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(3)
n = 3000
X_sim = rng.normal(size=(n, 3))
y_sim = (X_sim[:, 0] + X_sim[:, 1] + rng.normal(0, 1, n) > 0).astype(int)
# La variable 3 falta mucho más cuando y = 1 (por ejemplo, pacientes graves sin cierto análisis)
falta = rng.uniform(size=n) < np.where(y_sim == 1, 0.6, 0.1)
X_sim[falta, 2] = np.nan

sin_ind = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), LogisticRegression())
con_ind = make_pipeline(SimpleImputer(strategy="mean", add_indicator=True), StandardScaler(), LogisticRegression())
print(f"Sin indicador: {cross_val_score(sin_ind, X_sim, y_sim, cv=5).mean():.3f}")
print(f"Con indicador: {cross_val_score(con_ind, X_sim, y_sim, cv=5).mean():.3f}")
```

> **Ojo con la fuga.** Si el patrón de faltantes existe en entrenamiento pero **no existirá en producción** (por ejemplo, porque el análisis se registra *después* del diagnóstico), el indicador es una fuga de información del futuro. Pregúntate siempre si el faltante se producirá de la misma manera cuando el modelo esté en uso.

## 6.6 Imputación multivariada

La imputación simple mira **una columna a la vez**. Las técnicas multivariadas usan **las demás columnas** para estimar el valor faltante, lo que preserva mejor las relaciones entre variables y corrige sesgos de tipo MAR.

### Imputación por vecinos más cercanos (`KNNImputer`)

Para cada fila con faltantes, busca las $k$ filas más parecidas (según las columnas que sí están observadas) y promedia sus valores en la columna faltante. La distancia usada ignora las coordenadas faltantes y reescala el resultado:

$$d(\mathbf{a},\mathbf{b}) = \sqrt{\frac{\text{n.º total de coordenadas}}{\text{n.º de coordenadas presentes en ambas}} \sum_{j\ \text{presentes}} (a_j - b_j)^2}.$$

Como usa distancias, **hay que escalar antes**.

```python
from sklearn.impute import KNNImputer

x_mar2 = ingreso.copy(); x_mar2[mascaras["MAR (depende de la edad)"]] = np.nan
X_dos = np.c_[edad, x_mar2]
falta_mar = mascaras["MAR (depende de la edad)"]

imp_media = SimpleImputer().fit_transform(X_dos)[:, 1]
esc = StandardScaler().fit(X_dos)                     # StandardScaler ignora los NaN al ajustar
imp_knn = esc.inverse_transform(KNNImputer(n_neighbors=10).fit_transform(esc.transform(X_dos)))[:, 1]

print(f"Media verdadera:                 {ingreso.mean():,.0f}")
print(f"Media tras imputar con la media: {imp_media.mean():,.0f}")
print(f"Media tras imputar con KNN:      {imp_knn.mean():,.0f}")
```

En este escenario MAR, la imputación por vecinos recupera la media verdadera: como los faltantes dependen de la edad, y KNN imputa usando gente de la misma edad, el sesgo desaparece.

### Imputación iterativa (`IterativeImputer`)

Modela **cada columna con faltantes como función de las demás**, en rondas:

1. Inicializa los faltantes con una imputación simple (la media).
2. Para cada columna $j$ con faltantes: entrena un regresor (por defecto, `BayesianRidge`) que predice $x_j$ a partir de las otras columnas, usando las filas donde $x_j$ está observada; reemplaza los faltantes de $x_j$ con sus predicciones.
3. Repite el paso 2 varias veces (`max_iter`) hasta que las imputaciones se estabilicen.

Es la idea detrás de **MICE** (*Multivariate Imputation by Chained Equations*), el estándar en estadística. Scikit-learn la ofrece como característica experimental, por lo que hay que habilitarla explícitamente:

```python
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

imp_iter = IterativeImputer(max_iter=10, random_state=0).fit_transform(X_dos)[:, 1]
print(f"Media tras imputación iterativa: {imp_iter.mean():,.0f}")
print(f"Correlación edad-ingreso → verdadera: {np.corrcoef(edad, ingreso)[0,1]:.3f}, "
      f"media: {np.corrcoef(edad, imp_media)[0,1]:.3f}, iterativa: {np.corrcoef(edad, imp_iter)[0,1]:.3f}")
```

Observa un detalle: la imputación iterativa recupera la media, pero **exagera** la correlación (queda por encima de la verdadera). Los valores imputados caen exactamente sobre la recta de regresión, sin el ruido que tienen los datos reales. Es el defecto opuesto al de la imputación con la media.

> **Nota.** En estadística inferencial se usa **imputación múltiple**: se generan varias imputaciones distintas (con ruido, `sample_posterior=True`) y se combinan los resultados para reflejar la incertidumbre de no conocer el valor real. Para modelos predictivos, una sola imputación suele bastar.

## 6.7 Modelos que aceptan faltantes de forma nativa

Algunos modelos manejan `NaN` directamente, sin imputar: `HistGradientBoostingClassifier/Regressor`, `DecisionTreeClassifier/Regressor` y `RandomForestClassifier/Regressor` (en versiones recientes de scikit-learn). En cada división, el árbol aprende **hacia qué lado mandar los faltantes** (el que más reduce la impureza), lo que equivale a tratar "faltante" como información.

```python
from sklearn.ensemble import HistGradientBoostingClassifier

print(f"HistGradientBoosting con NaN, sin imputar: "
      f"{cross_val_score(HistGradientBoostingClassifier(random_state=0), X_sim, y_sim, cv=5).mean():.3f}")
```

## 6.8 Comparación experimental de estrategias

Usemos el conjunto de **diabetes** (442 pacientes, 10 variables, objetivo: progresión de la enfermedad un año después). Le quitaremos artificialmente valores con un mecanismo MAR y compararemos estrategias según el error del modelo final:

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor

X_d, y_d = load_diabetes(return_X_y=True)
rng = np.random.default_rng(0)
X_falt = X_d.copy()
# MAR: las columnas 2..9 faltan con mayor probabilidad cuando la edad (columna 0) es alta
p_falta = np.where(X_d[:, [0]] > np.median(X_d[:, 0]), 0.35, 0.05)
mascara = rng.uniform(size=(len(X_d), 8)) < p_falta
X_falt[:, 2:][mascara] = np.nan
print(f"Proporción de celdas faltantes: {np.isnan(X_falt).mean():.1%};  filas completas: {(~np.isnan(X_falt).any(axis=1)).mean():.1%}")

def rmse_cv(modelo, X, y):
    return -cross_val_score(modelo, X, y, cv=10, scoring="neg_root_mean_squared_error").mean()

estrategias = {
    "Datos completos (referencia)": (make_pipeline(StandardScaler(), RidgeCV()), X_d, y_d),
    "Eliminar filas": None,
    "Media": (make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), RidgeCV()), X_falt, y_d),
    "Media + indicador": (make_pipeline(SimpleImputer(strategy="mean", add_indicator=True), StandardScaler(), RidgeCV()), X_falt, y_d),
    "KNN (k=10)": (make_pipeline(StandardScaler(), KNNImputer(n_neighbors=10), RidgeCV()), X_falt, y_d),
    "Iterativa": (make_pipeline(StandardScaler(), IterativeImputer(random_state=0), RidgeCV()), X_falt, y_d),
}
completas = ~np.isnan(X_falt).any(axis=1)
estrategias["Eliminar filas"] = (make_pipeline(StandardScaler(), RidgeCV()), X_falt[completas], y_d[completas])

res = {nombre: rmse_cv(*args) for nombre, args in estrategias.items()}
serie = pd.Series(res).sort_values()
serie.plot.barh(); plt.xlabel("RMSE (validación cruzada, 10 pliegues)")
plt.xlim(serie.min() * 0.95, serie.max() * 1.02); plt.title("Regresión Ridge sobre diabetes con faltantes MAR"); plt.show()
serie.round(2)
```

> **Cuidado al comparar "eliminar filas".** Su RMSE se mide sobre un subconjunto distinto (y más fácil o más difícil) de pacientes, así que no es directamente comparable; además, en producción no podríamos usarlo con pacientes incompletos.

Lecciones típicas de este tipo de experimentos:

* Las imputaciones multivariadas (KNN, iterativa) suelen acercarse más a la referencia cuando las variables están correlacionadas.
* Los indicadores ayudan cuando el patrón de faltantes es informativo.
* Las diferencias pueden ser pequeñas: **valida siempre** con tus datos; no hay una estrategia universalmente mejor.

## 6.9 Sin fuga de datos: el imputador dentro del pipeline

Las estadísticas de imputación (medias, medianas, vecinos, modelos de la imputación iterativa) **se aprenden de los datos**, así que deben ajustarse **solo con entrenamiento**. Si calculas la media con todos los datos, el conjunto de prueba influye en los valores imputados del entrenamiento. Es la misma regla de siempre:

1. Separar entrenamiento y prueba.
2. `fit` del imputador con entrenamiento.
3. `transform` de entrenamiento, prueba y datos nuevos.

Apliquémoslo a nuestra tabla inicial con un `ColumnTransformer` que trata cada grupo de columnas de forma distinta:

```python
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

ent, prueba = train_test_split(datos, test_size=0.25, random_state=0)

imputador = ColumnTransformer(
    transformers=[
        ("media", SimpleImputer(strategy="mean", add_indicator=True), ["ingreso"]),          # aprox. simétrica
        ("mediana", SimpleImputer(strategy="median", add_indicator=True), ["gasto", "edad"]),  # sesgadas
        ("eliminar", "drop", ["sensor_z"]),                                                  # casi vacía
    ],
    remainder="passthrough",
    verbose_feature_names_out=False,
).set_output(transform="pandas")

ent_imp = imputador.fit_transform(ent)          # aprende SOLO de entrenamiento
prueba_imp = imputador.transform(prueba)        # aplica lo aprendido
print("Faltantes restantes en entrenamiento:", int(ent_imp.isna().sum().sum()),
      "| en prueba:", int(prueba_imp.isna().sum().sum()))
ent_imp.head()
```

```python
for nombre in ["media", "mediana"]:
    t = imputador.named_transformers_[nombre]
    print(nombre, dict(zip(t.feature_names_in_, t.statistics_.round(2))))
```

## 6.10 Guía de decisión

1. **Diagnostica**: proporción y patrón de faltantes por columna; compara filas con y sin faltantes.
2. **Piensa en el mecanismo** (MCAR/MAR/MNAR) y en si el faltante ocurrirá igual en producción.
3. Columnas con faltantes masivos y poco valor → **elimínalas**.
4. Pocas filas con faltantes y datos MCAR → **eliminar filas** es aceptable para análisis, nunca para predecir datos nuevos.
5. Línea base: **mediana/moda + indicador**, dentro del *pipeline*.
6. Si las variables están correlacionadas → prueba **KNN** o **iterativa**.
7. Si usas árboles con *boosting* → considera dejar los `NaN` y usar el **soporte nativo**.
8. Elige con **validación cruzada**.

## Resumen

* Los faltantes deben diagnosticarse antes de tratarse: cuántos, dónde y con qué patrón.
* El **mecanismo** (MCAR, MAR, MNAR) determina qué estrategias producen sesgo.
* Eliminar filas desperdicia datos, sesga si no hay MCAR y no sirve en producción.
* La imputación simple reduce la varianza y debilita correlaciones; los **indicadores** recuperan la información contenida en la ausencia.
* `KNNImputer` e `IterativeImputer` usan las demás variables y preservan mejor la estructura de los datos.
* Algunos modelos de árboles aceptan `NaN` de forma nativa.
* Los imputadores se ajustan **solo con entrenamiento**, idealmente dentro de un *pipeline*.

## Ejercicios

1. Da un ejemplo propio de cada mecanismo: MCAR, MAR y MNAR.
2. ¿Por qué imputar con la media reduce la varianza de una variable? Calcula la nueva varianza si una fracción $f$ de los valores se imputa con la media (supón que los observados tienen varianza $\sigma^2$).
3. ¿Por qué `KNNImputer` requiere escalar las variables antes?
4. **Práctica.** Repite el experimento de la sección 6.8 con un mecanismo **MCAR** (probabilidad constante de 20%). ¿Cambia el ranking de estrategias?
5. **Práctica.** Repite el experimento con `RandomForestRegressor` en lugar de `RidgeCV` y compáralo con `HistGradientBoostingRegressor` sin imputar.
6. Un hospital registra el resultado de un análisis especial solo para pacientes que el médico considera graves. Quieres predecir la gravedad. ¿Es buena idea usar un indicador de faltante de ese análisis? Discute.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. MCAR: se pierde una muestra al azar en el laboratorio. MAR: los hombres responden menos una encuesta de salud, pero dentro de cada sexo la falta es aleatoria. MNAR: las personas con depresión severa abandonan un estudio sobre depresión.
2. Si la fracción $1-f$ observada tiene varianza $\sigma^2$ y la fracción $f$ se fija en la media, la varianza resultante es $(1-f)\sigma^2$.
3. Porque usa distancias euclidianas entre filas; sin escalar, las variables con números grandes dominan la elección de vecinos.
4. Con MCAR las diferencias entre estrategias suelen reducirse.
5. Los modelos de árboles son menos sensibles a la estrategia; el soporte nativo de `HistGradientBoosting` suele ser competitivo.
6. Es una **fuga de datos**: el faltante refleja una decisión basada en la gravedad, que es lo que queremos predecir. Funcionaría muy bien en la validación y engañosamente en producción si el análisis se decide después.
</details>
