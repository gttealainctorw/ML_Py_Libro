# Capítulo 12. K vecinos más cercanos

"Dime con quién andas y te diré quién eres". El algoritmo de los **$k$ vecinos más cercanos** (*k-nearest neighbors*, KNN) lleva este refrán a la práctica: para clasificar una instancia nueva, busca las $k$ instancias de entrenamiento **más parecidas** y hace que voten. Es quizá el algoritmo de aprendizaje más intuitivo que existe y, a pesar de su sencillez, sigue siendo competitivo en muchos problemas de baja dimensión, además de ser la base de los sistemas de recomendación y de la búsqueda por similitud.

En este capítulo:

* distinguiremos el aprendizaje **basado en instancias** del basado en modelos;
* estudiaremos las **distancias** y por qué el escalado es obligatorio;
* veremos cómo $k$ controla el compromiso **sesgo-varianza**;
* usaremos KNN para **regresión**;
* entenderemos la **maldición de la dimensionalidad**, el gran enemigo de KNN;
* conoceremos las estructuras de datos (**árboles KD y *ball trees***) que hacen la búsqueda eficiente;
* y haremos búsqueda por similitud geográfica con municipios de México.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 12.1 Aprendizaje basado en instancias

En el capítulo 1 distinguimos dos formas de generalizar:

* **Basado en modelos**: se ajusta un modelo con parámetros (una recta, un hiperplano) y luego se descartan los datos. La regresión lineal y la logística son así.
* **Basado en instancias**: el sistema **memoriza** los ejemplos y, para predecir, compara la instancia nueva con ellos mediante una **medida de similitud**.

KNN es el ejemplo canónico del segundo tipo. Se le llama también **aprendiz perezoso** (*lazy learner*): el "entrenamiento" consiste solo en guardar los datos (y quizá construir un índice), y todo el trabajo ocurre al predecir.

### El algoritmo

Dado un conjunto de entrenamiento $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$, un entero $k$ y una distancia $d$, para predecir en $\mathbf{x}$:

1. Calcula $d(\mathbf{x}, \mathbf{x}_i)$ para todo $i$.
2. Sea $N_k(\mathbf{x})$ el conjunto de los $k$ índices con distancia más pequeña.
3. **Clasificación**: predice la clase más frecuente en $N_k(\mathbf{x})$. La probabilidad estimada de la clase $c$ es la fracción de vecinos de esa clase:
$$\hat P(y = c\mid\mathbf{x}) = \frac1k\sum_{i\in N_k(\mathbf{x})}\mathbb{1}[y_i = c].$$
4. **Regresión**: predice el promedio de los valores de los vecinos: $\hat y = \frac1k\sum_{i\in N_k(\mathbf{x})} y_i$.

Implementémoslo en unas cuantas líneas:

```python
from collections import Counter

class KNNDesdeCero:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X, float), np.asarray(y)   # "entrenar" = memorizar
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        # matriz de distancias euclidianas (n_nuevas × n_entrenamiento) usando ||a-b||² = ||a||² + ||b||² − 2a·b
        D2 = (X**2).sum(1)[:, None] + (self.X_**2).sum(1)[None, :] - 2 * X @ self.X_.T
        vecinos = np.argsort(D2, axis=1)[:, :self.k]
        return np.array([Counter(self.y_[fila]).most_common(1)[0][0] for fila in vecinos])
```

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

iris = pd.read_csv("data/iris_dataset.csv")
X_iris = iris[["SepalLength", "SepalWidth", "PetalLength", "PetalWidth"]]
y_iris = iris["Class"]
Xi_ent, Xi_pru, yi_ent, yi_pru = train_test_split(X_iris, y_iris, test_size=0.3, stratify=y_iris, random_state=3)

mio = KNNDesdeCero(k=5).fit(Xi_ent, yi_ent)
sk = KNeighborsClassifier(n_neighbors=5).fit(Xi_ent, yi_ent)
print(f"Exactitud (desde cero):   {(mio.predict(Xi_pru) == yi_pru).mean():.4f}")
print(f"Exactitud (scikit-learn): {sk.score(Xi_pru, yi_pru):.4f}")
print("¿Predicciones idénticas?", (mio.predict(Xi_pru) == sk.predict(Xi_pru)).all())
```

## 12.2 Distancias

La elección de la distancia **define** qué significa "parecido". La familia más usada es la **distancia de Minkowski** de orden $p$:

$$d_p(\mathbf{x}, \mathbf{z}) = \Big(\sum_{j=1}^m |x_j - z_j|^p\Big)^{1/p}.$$

* $p = 2$: distancia **euclidiana** (la de la regla). Es el valor por defecto en scikit-learn.
* $p = 1$: distancia **Manhattan** o "de taxi": la suma de diferencias absolutas, como si solo pudieras moverte por calles en cuadrícula. Es menos sensible a una sola coordenada con diferencia grande.
* $p\to\infty$: distancia de **Chebyshev**, la máxima diferencia en una coordenada.

```python
t = np.linspace(0, 2 * np.pi, 400)
fig, eje = plt.subplots(figsize=(5.5, 5.5))
for p, color in [(1, "C0"), (2, "C1"), (4, "C2"), (np.inf, "C3")]:
    u = np.c_[np.cos(t), np.sin(t)]
    norma = np.abs(u).max(1) if p == np.inf else (np.abs(u) ** p).sum(1) ** (1 / p)
    bola = u / norma[:, None]
    eje.plot(bola[:, 0], bola[:, 1], color=color, label=f"p = {p}")
eje.set_aspect("equal"); eje.legend(); eje.set_title("Bolas unitarias de Minkowski: puntos a distancia 1 del origen")
plt.show()
```

Otras distancias útiles:

* **Coseno**: $1 - \frac{\mathbf{x}\cdot\mathbf{z}}{\|\mathbf{x}\|\|\mathbf{z}\|}$. Solo mira el **ángulo**, no la magnitud. Es la estándar para textos y *embeddings*.
* **Haversine**: distancia sobre la superficie de una esfera, para coordenadas de latitud y longitud (la usaremos en la sección 12.8).
* **Hamming**: número de coordenadas distintas, para vectores binarios o categóricos.

### El escalado no es opcional

Una distancia suma diferencias de **todas** las variables. Si una se mide en miles (el valor de un terreno en dólares) y otra en unidades (el número de baños), la primera domina por completo la distancia y la segunda es, en la práctica, ignorada. Veámoslo con los vinos: la variable `proline` está en cientos, y las demás en unidades o décimas.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import cross_val_score

vino = pd.read_csv("data/vinos/vino.csv")
X_vino, y_vino = vino.drop(columns="target"), vino["target"]
print(X_vino.describe().T[["mean", "std"]].round(2).sort_values("std", ascending=False).head(5))

for nombre, modelo in [("sin escalar", KNeighborsClassifier()),
                       ("MinMaxScaler", make_pipeline(MinMaxScaler(), KNeighborsClassifier())),
                       ("StandardScaler", make_pipeline(StandardScaler(), KNeighborsClassifier()))]:
    print(f"{nombre:<15} exactitud (VC 10) = {cross_val_score(modelo, X_vino, y_vino, cv=10).mean():.3f}")
```

Escalar las variables sube la exactitud de cerca de 71% a más de 96%. Con KNN (y con cualquier método basado en distancias: SVM, K-medias, PCA…), **escalar es parte del modelo**, y por tanto va dentro del *pipeline*.

> **Escalar también es decidir importancias.** Al estandarizar, damos a cada variable el mismo peso en la distancia. Si sabemos que una variable es más relevante, podemos multiplicarla por un factor mayor después de escalar. Y si incluimos variables irrelevantes, estas añaden ruido a la distancia: KNN **no** hace selección de variables por sí solo.

## 12.3 El papel de $k$: sesgo y varianza

* Con $k = 1$, cada punto de entrenamiento es su propio vecino: el error de entrenamiento es 0 y la frontera rodea cada punto aislado. **Alta varianza**: sobreajuste.
* Con $k = n$, todos los puntos votan siempre: el modelo predice la clase mayoritaria en todas partes. **Alto sesgo**: subajuste.

Entre ambos extremos está el valor adecuado. El número de vecinos actúa como el **inverso de la complejidad**: un modelo KNN tiene, aproximadamente, $n/k$ "grados de libertad efectivos".

```python
from sklearn.datasets import make_moons
from sklearn.inspection import DecisionBoundaryDisplay

X_lunas, y_lunas = make_moons(n_samples=400, noise=0.3, random_state=0)
Xl_ent, Xl_pru, yl_ent, yl_pru = train_test_split(X_lunas, y_lunas, test_size=0.5, random_state=0)

fig, ejes = plt.subplots(1, 4, figsize=(18, 4.2))
for eje, k in zip(ejes, [1, 5, 25, 150]):
    m = KNeighborsClassifier(n_neighbors=k).fit(Xl_ent, yl_ent)
    DecisionBoundaryDisplay.from_estimator(m, X_lunas, response_method="predict", cmap="RdBu_r", alpha=0.35, ax=eje)
    eje.scatter(Xl_ent[:, 0], Xl_ent[:, 1], c=yl_ent, cmap="RdBu_r", edgecolor="k", s=14)
    eje.set_title(f"k = {k}\nent. {m.score(Xl_ent, yl_ent):.2f} | prueba {m.score(Xl_pru, yl_pru):.2f}")
plt.tight_layout(); plt.show()
```

La **curva de validación** muestra el compromiso de forma cuantitativa. Observa que el eje horizontal va de "complejo" (izquierda, $k$ pequeño) a "simple" (derecha):

```python
from sklearn.model_selection import validation_curve

ks = np.arange(1, 101, 2)
ent, val = validation_curve(KNeighborsClassifier(), X_lunas, y_lunas, param_name="n_neighbors",
                            param_range=ks, cv=10)
plt.plot(ks, 1 - ent.mean(1), "o-", ms=3, label="error de entrenamiento")
plt.plot(ks, 1 - val.mean(1), "o-", ms=3, label="error de validación")
plt.xlabel("k (número de vecinos)"); plt.ylabel("Error"); plt.legend()
plt.title(f"Mejor k ≈ {ks[val.mean(1).argmax()]}"); plt.show()
```

Consejos prácticos:

* En clasificación binaria, usa $k$ **impar** para evitar empates.
* Un punto de partida razonable es $k\approx\sqrt n$, pero siempre conviene ajustarlo por validación cruzada.

### Un resultado teórico notable

Cover y Hart demostraron en 1967 que, cuando $n\to\infty$, el error del clasificador **1-NN** es a lo más el **doble del error de Bayes** (el mínimo error alcanzable por cualquier clasificador). Y si $k\to\infty$ con $k/n\to0$, el error de KNN converge al de Bayes: KNN es **universalmente consistente**. ¡Un algoritmo trivial con garantías fuertes! El problema, como veremos, es que "$n\to\infty$" puede significar una cantidad astronómica de datos cuando hay muchas dimensiones.

## 12.4 Ponderación por distancia

Con `weights="uniform"` (por defecto) todos los vecinos votan igual. Con `weights="distance"`, cada vecino vota con peso $1/d(\mathbf{x},\mathbf{x}_i)$: los más cercanos pesan más. Esto suaviza la dependencia de $k$ y suele ayudar cuando $k$ es grande. (Efecto secundario: con pesos por distancia, el error de entrenamiento siempre es 0, porque cada punto es su propio vecino a distancia 0).

```python
for pesos in ["uniform", "distance"]:
    _, val_p = validation_curve(KNeighborsClassifier(weights=pesos), X_lunas, y_lunas,
                                param_name="n_neighbors", param_range=ks, cv=10)
    plt.plot(ks, val_p.mean(1), label=f"weights = '{pesos}'")
plt.xlabel("k"); plt.ylabel("Exactitud de validación"); plt.legend(); plt.show()
```

## 12.5 KNN para regresión

En regresión, la predicción es el promedio (o promedio ponderado) de los valores de los vecinos. El resultado es una función **escalonada** que se adapta a cualquier forma, sin suponer linealidad.

```python
from sklearn.neighbors import KNeighborsRegressor

rng = np.random.default_rng(1)
x = np.sort(rng.uniform(0, 10, 80)).reshape(-1, 1)
y = np.sin(x).ravel() + 0.3 * rng.normal(size=80)
malla = np.linspace(0, 10, 500).reshape(-1, 1)

fig, ejes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
for eje, (k, w) in zip(ejes, [(1, "uniform"), (10, "uniform"), (10, "distance")]):
    m = KNeighborsRegressor(n_neighbors=k, weights=w).fit(x, y)
    eje.scatter(x, y, s=12, color="gray"); eje.plot(malla, np.sin(malla), "g--", label="función real")
    eje.plot(malla, m.predict(malla), "C3", label="KNN"); eje.set_title(f"k = {k}, weights = '{w}'"); eje.legend()
plt.tight_layout(); plt.show()
```

Comparemos KNN con la regresión lineal en los precios de las casas de Saratoga (capítulo 2):

```python
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV

casas = pd.read_csv("data/Saratoga/Saratoga.csv")
X_casas, y_casas = casas.drop(columns="price"), casas["price"]
prep = make_column_transformer(
    (StandardScaler(), make_column_selector(dtype_include="number")),
    (OneHotEncoder(drop="if_binary", handle_unknown="ignore"), make_column_selector(dtype_exclude="number")))

busqueda = GridSearchCV(make_pipeline(prep, KNeighborsRegressor()),
                        {"kneighborsregressor__n_neighbors": [5, 10, 15, 20, 30, 50],
                         "kneighborsregressor__weights": ["uniform", "distance"],
                         "kneighborsregressor__p": [1, 2]},
                        cv=5, scoring="neg_root_mean_squared_error").fit(X_casas, y_casas)
rmse_lin = -cross_val_score(make_pipeline(prep, LinearRegression()), X_casas, y_casas, cv=5,
                            scoring="neg_root_mean_squared_error").mean()
print("Mejores hiperparámetros KNN:", busqueda.best_params_)
print(f"RMSE KNN:    {-busqueda.best_score_:,.0f}")
print(f"RMSE lineal: {rmse_lin:,.0f}")
```

Aquí la regresión lineal gana: la relación entre las características y el precio es aproximadamente lineal, y KNN, al promediar casas "parecidas" en 15 dimensiones, sufre por las variables poco relevantes y por la dimensionalidad. KNN brilla cuando la relación es muy no lineal y hay pocas variables relevantes.

## 12.6 La maldición de la dimensionalidad

KNN funciona porque supone que **puntos cercanos tienen etiquetas parecidas**. Pero en alta dimensión, la intuición de "cercanía" se rompe de varias maneras.

**1. Los vecinos dejan de ser locales.** Supón datos uniformes en el hipercubo $[0,1]^m$. Para capturar una fracción $r$ de los datos con un subcubo, su lado debe ser $r^{1/m}$. Con $m=10$, para capturar el 1% de los datos el lado necesario es $0.01^{1/10}\approx0.63$: ¡el "vecindario" abarca 63% del rango de cada variable!

```python
r = np.linspace(0.001, 1, 400)
for m in [1, 2, 3, 10, 100]:
    plt.plot(r, r ** (1 / m), label=f"m = {m}")
plt.xlabel("Fracción de los datos que queremos capturar"); plt.ylabel("Lado necesario del subcubo")
plt.title("En alta dimensión, ningún vecindario es pequeño"); plt.legend(); plt.show()
```

**2. Todas las distancias se parecen.** En alta dimensión, la distancia al vecino más cercano y al más lejano se vuelven casi iguales: el contraste relativo $\frac{d_{\max}-d_{\min}}{d_{\min}}$ tiende a cero.

```python
dims = [1, 2, 5, 10, 50, 100, 500, 1000]
contraste = []
for m in dims:
    X = rng.uniform(size=(1000, m)); q = rng.uniform(size=m)
    d = np.linalg.norm(X - q, axis=1)
    contraste.append((d.max() - d.min()) / d.min())
plt.loglog(dims, contraste, "o-"); plt.xlabel("Dimensión m"); plt.ylabel("(d_max − d_min) / d_min")
plt.title("Las distancias se concentran al aumentar la dimensión"); plt.show()
```

**3. Los datos son ralos.** Para mantener la misma densidad de puntos que 100 puntos en una recta, se necesitan $100^m$ puntos en dimensión $m$. Con $m=10$, eso es $10^{20}$.

Consecuencias prácticas: KNN rinde bien con pocas variables (digamos, menos de 20) o cuando los datos viven en una **variedad de baja dimensión** dentro del espacio grande (como las imágenes de dígitos). Reducir la dimensión antes (PCA, capítulo 8) o seleccionar variables relevantes suele ayudar mucho. Veamos cómo variables irrelevantes destruyen el desempeño:

```python
from sklearn.datasets import load_breast_cancer

Xc, yc = load_breast_cancer(return_X_y=True)
for extra in [0, 10, 50, 200, 1000]:
    X_ruido = np.c_[Xc, rng.normal(size=(len(Xc), extra))]
    acc = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier()), X_ruido, yc, cv=5).mean()
    print(f"{extra:>5} variables de ruido añadidas: exactitud = {acc:.3f}")
```

## 12.7 Búsqueda eficiente: árboles KD y *ball trees*

La implementación ingenua (fuerza bruta) calcula $n$ distancias por consulta: $O(nm)$. Con millones de puntos y miles de consultas, eso es lento. scikit-learn ofrece tres algoritmos (`algorithm=`):

* **`brute`**: fuerza bruta, muy optimizada con álgebra lineal. Gana en alta dimensión o con pocos datos.
* **`kd_tree`**: el **árbol KD** parte el espacio recursivamente con cortes perpendiculares a los ejes (como un árbol de decisión). Al buscar, descarta regiones enteras que no pueden contener vecinos más cercanos que los ya encontrados. Búsqueda $\approx O(\log n)$ en baja dimensión, pero degrada hacia fuerza bruta cuando $m\gtrsim20$.
* **`ball_tree`**: agrupa los puntos en hiperesferas anidadas. Funciona con más distancias (incluida haversine) y aguanta mejor algo más de dimensión.
* **`auto`** (por defecto) elige según los datos.

```python
import time

X_grande = rng.normal(size=(200_000, 3)); y_grande = (X_grande[:, 0] > 0).astype(int)
consultas = rng.normal(size=(2_000, 3))
for alg in ["brute", "kd_tree", "ball_tree"]:
    m = KNeighborsClassifier(n_neighbors=5, algorithm=alg).fit(X_grande, y_grande)
    t0 = time.perf_counter(); m.predict(consultas); dt = time.perf_counter() - t0
    print(f"{alg:<10} {dt * 1000:7.1f} ms para 2 000 consultas sobre 200 000 puntos (3D)")
```

Para conjuntos realmente enormes (millones de vectores en cientos de dimensiones, como en buscadores de imágenes o sistemas RAG) se usan métodos de vecinos **aproximados** (ANN): HNSW, índices invertidos, cuantización de productos (bibliotecas como FAISS o Annoy), que sacrifican un poco de exactitud a cambio de órdenes de magnitud en velocidad.

## 12.8 Búsqueda por similitud: municipios cercanos

`NearestNeighbors` resuelve el problema "encuentra los $k$ puntos más cercanos" sin clasificar ni hacer regresión. Usemos las coordenadas de los municipios de México con la distancia **haversine**, que mide la distancia sobre la superficie terrestre (requiere coordenadas en radianes y devuelve ángulos; multiplicando por el radio de la Tierra, 6 371 km, obtenemos kilómetros).

```python
from sklearn.neighbors import NearestNeighbors

muni = pd.read_csv("data/ciudades_mex/municipios_extendido.csv", encoding="utf-8-sig")
coords = np.radians(muni[["LATITUD_DECIMAL", "LONGITUD_DECIMAL"]].to_numpy())
indice = NearestNeighbors(n_neighbors=6, metric="haversine", algorithm="ball_tree").fit(coords)

ciudades = pd.read_csv("data/ciudades_mex/mx_top100.csv", encoding="utf-8-sig").head(4)
dist, idx = indice.kneighbors(np.radians(ciudades[["latitude", "longitude"]].to_numpy()))
for (_, c), d, i in zip(ciudades.iterrows(), dist, idx):
    estados = muni.iloc[i]["NOM_ENT"].tolist()
    print(f"{c['state']:<17} vecinos en: {estados}; distancias (km): {np.round(d * 6371, 1).tolist()}")
```

Este mismo patrón ("encuentra lo más parecido") está detrás de los sistemas de recomendación ("clientes que compraron esto…"), la detección de duplicados, la búsqueda de imágenes y la recuperación de documentos para modelos de lenguaje.

### Detección de anomalías con distancias a vecinos

Un punto cuya distancia a sus $k$ vecinos es inusualmente grande está "solo": puede ser una **anomalía**.

```python
X_anom = np.r_[rng.normal(0, 1, (300, 2)), rng.uniform(-6, 6, (12, 2))]
d_k = NearestNeighbors(n_neighbors=6).fit(X_anom).kneighbors(X_anom)[0][:, -1]   # distancia al 5º vecino (el 1º es él mismo)
umbral = np.quantile(d_k, 0.96)
plt.scatter(X_anom[:, 0], X_anom[:, 1], c=d_k, cmap="viridis", s=18)
plt.scatter(*X_anom[d_k > umbral].T, facecolor="none", edgecolor="r", s=120, label="posibles anomalías")
plt.colorbar(label="distancia al 5º vecino"); plt.legend(); plt.axis("equal"); plt.show()
```

## 12.9 Ejemplo completo: diagnóstico de cáncer de mama

Reunamos todo: *pipeline* con escalado, búsqueda en malla de $k$, pesos y métrica, y evaluación final en un conjunto de prueba nunca visto.

```python
from sklearn.metrics import classification_report

cancer = pd.read_csv("data/cancer/breast_cancer_dataset.csv")
Xk, yk = cancer.iloc[:, :-1], cancer.iloc[:, -1]
Xk_ent, Xk_pru, yk_ent, yk_pru = train_test_split(Xk, yk, test_size=0.25, stratify=yk, random_state=42)

pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
malla_param = {"kneighborsclassifier__n_neighbors": range(1, 31, 2),
               "kneighborsclassifier__weights": ["uniform", "distance"],
               "kneighborsclassifier__p": [1, 2]}
gs = GridSearchCV(pipe, malla_param, cv=10, scoring="f1").fit(Xk_ent, yk_ent)
print("Mejores hiperparámetros:", gs.best_params_)
print(f"F1 de validación cruzada: {gs.best_score_:.4f}\n")
print(classification_report(yk_pru, gs.predict(Xk_pru), digits=3))
```

```python
resultados = pd.DataFrame(gs.cv_results_)
for (w, p), grupo in resultados.groupby(["param_kneighborsclassifier__weights", "param_kneighborsclassifier__p"]):
    plt.plot(grupo["param_kneighborsclassifier__n_neighbors"], grupo["mean_test_score"], "o-", ms=3,
             label=f"weights={w}, p={p}")
plt.xlabel("k"); plt.ylabel("F1 (validación cruzada)"); plt.legend(); plt.show()
```

### Ventajas y desventajas de KNN

| Ventajas | Desventajas |
|---|---|
| Sencillo, sin supuestos sobre la forma de la frontera | Predicción lenta con muchos datos ($O(n)$ por consulta sin índice) |
| Se adapta naturalmente a varias clases | Necesita guardar todo el conjunto de entrenamiento |
| "Entrenamiento" instantáneo; incorporar datos nuevos es trivial | Muy sensible al escalado y a variables irrelevantes |
| Pocas decisiones: $k$, distancia, pesos | Sufre la maldición de la dimensionalidad |
| Interpretable a nivel de caso ("se parece a estos 5 pacientes") | No da un modelo global interpretable |

## Resumen

* KNN es un método **basado en instancias**: memoriza los datos y predice por voto (clasificación) o promedio (regresión) de los $k$ vecinos más cercanos.
* La distancia define la similitud; la de **Minkowski** incluye la euclidiana ($p=2$) y la Manhattan ($p=1$). El **escalado** es imprescindible.
* $k$ controla el compromiso sesgo-varianza: $k$ pequeño sobreajusta, $k$ grande subajusta. Se elige por validación cruzada. `weights="distance"` da más peso a los vecinos cercanos.
* Teóricamente, 1-NN tiene a lo más el doble del error de Bayes con datos infinitos.
* La **maldición de la dimensionalidad** hace que los vecindarios dejen de ser locales y las distancias pierdan contraste: KNN funciona mejor con pocas variables relevantes.
* Los **árboles KD** y **ball trees** aceleran la búsqueda en baja dimensión; para escalas masivas se usan vecinos aproximados.
* `NearestNeighbors` sirve para búsqueda por similitud, recomendación y detección de anomalías.

## Ejercicios

1. ¿Cuál es el error de entrenamiento de 1-NN si no hay instancias repetidas con etiquetas distintas? ¿Por qué no es una buena estimación del error de generalización?
2. Calcula a mano las distancias euclidiana, Manhattan y de Chebyshev entre $(1, 5, -2)$ y $(4, 1, 0)$.
3. En un problema binario, ¿por qué conviene usar $k$ impar? ¿Ocurre lo mismo con tres clases?
4. Con datos uniformes en $[0,1]^{20}$, ¿qué lado debe tener un subcubo que contenga el 10% de los datos?
5. **Práctica.** Con el conjunto de vinos, compara la exactitud por validación cruzada de KNN usando todas las variables, las 2 primeras componentes principales y las 5 primeras (pon PCA dentro del *pipeline*).
6. **Práctica.** Agrega a tu clase `KNNDesdeCero` un método `predict_proba` y la opción de ponderar por distancia.
7. **Práctica.** Usa `KNeighborsRegressor` para predecir la progresión de la diabetes (`data/diabetes/diabetes.csv`, columna `target`) y compárala con la regresión lineal y Ridge.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. Es 0: cada punto es su propio vecino más cercano. El modelo memorizó los datos, así que el error de entrenamiento no dice nada sobre datos nuevos.
2. Diferencias: $(3, 4, 2)$. Euclidiana: $\sqrt{29}\approx5.39$; Manhattan: 9; Chebyshev: 4.
3. Para que no haya empates en la votación. Con tres clases puede haber empates aun con $k$ impar (p. ej., 1-1-1 con $k=3$); scikit-learn rompe los empates eligiendo la clase que aparece primero.
4. $0.1^{1/20}\approx0.89$: el 89% del rango de cada variable.
5. Usa `make_pipeline(StandardScaler(), PCA(n_components=c), KNeighborsClassifier())`.
6. `predict_proba` cuenta la fracción de vecinos de cada clase; con pesos, suma $1/d$ por clase y normaliza.
7. Como en la sección 12.5, con `GridSearchCV` sobre `n_neighbors`.
</details>
