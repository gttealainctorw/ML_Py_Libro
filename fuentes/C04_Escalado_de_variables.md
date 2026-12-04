# Capítulo 4. Escalado y transformación de variables numéricas

En un conjunto de datos, no todas las variables hablan el mismo "idioma numérico". La edad de una persona se mueve entre 0 y 100; su ingreso anual, entre 0 y varios millones. Si ambas entran juntas a un algoritmo sin ajuste alguno, la segunda dominará a la primera **no porque sea más importante, sino porque sus números son más grandes**.

Piensa en una orquesta donde la trompeta suena a todo volumen y el violín apenas se oye: el director no puede juzgar el balance real de la obra. Escalar es ajustar el volumen de cada instrumento para que todos se escuchen; después, es el algoritmo el que decide cuáles importan.

En este capítulo aprenderás:

* por qué el escalado importa (y para qué algoritmos no);
* los escaladores clásicos —estandarización, min-max, robusto, máximo absoluto— con sus fórmulas, ejemplos numéricos resueltos a mano y su comportamiento ante valores atípicos;
* transformaciones que cambian la **forma** de la distribución: logaritmo, Box-Cox, Yeo-Johnson y cuantiles;
* la normalización por filas;
* cómo aplicar escaladores distintos a columnas distintas con `ColumnTransformer`, sin fuga de datos.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 4.1 ¿Por qué escalar?

### Razón 1: los algoritmos basados en distancias

Muchos algoritmos (k vecinos, K-medias, SVM con kernel RBF, DBSCAN) dependen de la **distancia euclidiana**:

$$d(\mathbf{a}, \mathbf{b}) = \sqrt{\sum_{j=1}^p (a_j - b_j)^2}.$$

Si una variable se mide en miles y otra en unidades, la primera aporta prácticamente toda la distancia. Considera tres personas:

| Persona | Edad (años) | Ingreso (MXN/mes) |
|---|---|---|
| A | 25 | 30,000 |
| B | 60 | 30,500 |
| C | 26 | 34,000 |

¿Quién se parece más a A? Intuitivamente C (casi la misma edad, ingreso parecido). Pero:

```python
personas = np.array([[25, 30_000], [60, 30_500], [26, 34_000]], dtype=float)
d_AB = np.linalg.norm(personas[0] - personas[1])
d_AC = np.linalg.norm(personas[0] - personas[2])
print(f"Sin escalar:  d(A,B) = {d_AB:,.1f}   d(A,C) = {d_AC:,.1f}  → el vecino de A es {'B' if d_AB < d_AC else 'C'}")

from sklearn.preprocessing import StandardScaler
# Supongamos que en la población la edad tiene desviación ≈ 15 años y el ingreso ≈ 12,000 MXN
z = (personas - personas.mean(axis=0)) / np.array([15, 12_000])
d_AB, d_AC = np.linalg.norm(z[0] - z[1]), np.linalg.norm(z[0] - z[2])
print(f"Escalado:     d(A,B) = {d_AB:.3f}       d(A,C) = {d_AC:.3f}    → el vecino de A es {'B' if d_AB < d_AC else 'C'}")
```

Sin escalar, una diferencia de 35 años "pesa" menos que una de 500 pesos. Con escalado, la distancia refleja diferencias **relativas** a la variabilidad típica de cada variable.

Veámoslo en un problema real: clasificar vinos (13 variables químicas con escalas muy distintas, desde ~0.1 hasta ~1,600):

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

X_vino, y_vino = load_wine(return_X_y=True, as_frame=True)
print(X_vino.describe().loc[["min", "max", "std"]].T.round(2).sort_values("std"))

knn = KNeighborsClassifier(n_neighbors=5)
sin = cross_val_score(knn, X_vino, y_vino, cv=10).mean()
con = cross_val_score(make_pipeline(StandardScaler(), knn), X_vino, y_vino, cv=10).mean()
print(f"\nk-NN sin escalar: {sin:.3f}   |   k-NN con escalado: {con:.3f}")
```

¡De ~70% a ~97% de exactitud solo por escalar! Sin escalado, la variable `proline` (desviación ~315) decide prácticamente sola quién es vecino de quién.

### Razón 2: la optimización por descenso de gradiente

Los modelos que se entrenan con **descenso de gradiente** (regresión lineal y logística con SGD, redes neuronales) también sufren. Cuando las variables tienen escalas distintas, la función de costo tiene forma de **valle alargado**: el gradiente apunta casi perpendicular al mínimo, y el algoritmo zigzaguea durante muchas iteraciones. Con variables escaladas, las curvas de nivel son casi circulares y el descenso va directo al mínimo:

```python
def descenso(X, y, eta, pasos=60):
    w = np.zeros(2); trayectoria = [w.copy()]
    for _ in range(pasos):
        w -= eta * 2 / len(y) * X.T @ (X @ w - y)
        trayectoria.append(w.copy())
    return np.array(trayectoria)

rng = np.random.default_rng(1)
x1 = rng.normal(0, 1, 200); x2 = rng.normal(0, 5, 200)          # x2 tiene 5 veces más escala
X_mal = np.c_[x1, x2]; y_g = 2 * x1 + 0.4 * x2 + rng.normal(0, 0.1, 200)
X_bien = X_mal / X_mal.std(axis=0)
y_bien = y_g

fig, ejes = plt.subplots(1, 2, figsize=(12, 4.8))
for eje, X_, eta, titulo in [(ejes[0], X_mal, 0.019, "Sin escalar: zigzag"), (ejes[1], X_bien, 0.3, "Escalado: camino directo")]:
    w_opt = np.linalg.lstsq(X_, y_bien, rcond=None)[0]
    a, b = np.meshgrid(np.linspace(w_opt[0] - 3, w_opt[0] + 3, 200), np.linspace(w_opt[1] - 3, w_opt[1] + 3, 200))
    W = np.c_[a.ravel(), b.ravel()]
    costo = ((X_ @ W.T - y_bien[:, None]) ** 2).mean(axis=0).reshape(a.shape)
    eje.contour(a, b, costo, levels=30, cmap="viridis")
    t = descenso(X_, y_bien, eta)
    eje.plot(t[:, 0], t[:, 1], "r.-", ms=4); eje.plot(*w_opt, "k*", ms=14)
    eje.set_title(titulo); eje.set_xlabel("w₁"); eje.set_ylabel("w₂"); eje.set_aspect("equal")
plt.tight_layout(); plt.show()
```

### Razón 3: la regularización

Las penalizaciones como Ridge y Lasso (cap. 9) castigan el **tamaño de los coeficientes**. Si una variable está en metros y otra en milímetros, sus coeficientes tienen tamaños incomparables y la penalización actúa de forma injusta. Con regularización, **escalar es obligatorio**.

### ¿Cuándo NO hace falta?

Los **árboles de decisión** y sus ensambles (bosques aleatorios, *gradient boosting*) dividen el espacio con preguntas del tipo "¿$x_j \le c$?". Cualquier transformación **monótona** de $x_j$ conserva el orden de los valores y, por tanto, las mismas particiones posibles. Escalar no les cambia nada:

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

modelos = {
    "k-NN": KNeighborsClassifier(),
    "SVM (RBF)": SVC(),
    "Regresión logística": LogisticRegression(max_iter=5000),
    "Árbol de decisión": DecisionTreeClassifier(random_state=0),
    "Bosque aleatorio": RandomForestClassifier(random_state=0),
}
filas = []
for nombre, m in modelos.items():
    filas.append({"modelo": nombre,
                  "sin escalar": cross_val_score(m, X_vino, y_vino, cv=10).mean(),
                  "estandarizado": cross_val_score(make_pipeline(StandardScaler(), m), X_vino, y_vino, cv=10).mean()})
pd.DataFrame(filas).set_index("modelo").round(3)
```

| Sensibles al escalado | Insensibles al escalado |
|---|---|
| k-NN, K-medias, DBSCAN | Árboles de decisión |
| SVM (sobre todo con kernel RBF) | Bosques aleatorios, *Extra Trees* |
| Regresión lineal/logística **regularizada** o con descenso de gradiente | *Gradient boosting* (XGBoost, LightGBM, HistGradientBoosting) |
| PCA | Naive Bayes (en gran medida) |
| Redes neuronales | |

## 4.2 Un ejemplo para comparar: ingresos con un valor atípico

Trabajaremos con los ingresos mensuales (MXN) de siete personas. Seis se concentran entre 15,000 y 35,000; una gana 200,000:

$$15{,}000 \quad 22{,}000 \quad 18{,}000 \quad 28{,}000 \quad 200{,}000 \quad 35{,}000 \quad 25{,}000$$

```python
ingresos = np.array([15_000, 22_000, 18_000, 28_000, 200_000, 35_000, 25_000], dtype=float).reshape(-1, 1)
```

Veremos cómo responde cada método a ese valor extremo.

## 4.3 Estandarización (`StandardScaler`)

Transforma cada variable para que tenga **media 0 y desviación estándar 1**:

$$z = \frac{x - \mu}{\sigma}, \qquad \mu = \frac{1}{n}\sum_i x_i, \qquad \sigma = \sqrt{\frac{1}{n}\sum_i (x_i-\mu)^2}.$$

El valor transformado se interpreta como **cuántas desviaciones estándar está $x$ por encima o por debajo de la media** (el famoso *z-score*).

**Cálculo a mano.** $\mu = 343{,}000/7 = 49{,}000$. Las desviaciones al cuadrado suman $\sum (x_i-\mu)^2 \approx 2.686\times 10^{10}$, así que $\sigma = \sqrt{2.686\times10^{10}/7} \approx 61{,}945$. Entonces, por ejemplo, para 15,000: $z = (15{,}000 - 49{,}000)/61{,}945 \approx -0.55$; para 200,000: $z \approx +2.44$.

```python
esc = StandardScaler()
z = esc.fit_transform(ingresos)
print(f"media aprendida = {esc.mean_[0]:,.0f}   desviación aprendida = {esc.scale_[0]:,.0f}")
print(pd.DataFrame({"ingreso": ingresos.ravel(), "z": z.ravel().round(2)}))
```

> **Nota.** `StandardScaler` usa la desviación estándar **poblacional** (divide entre $n$), no la muestral ($n-1$). Con conjuntos de datos de tamaño razonable la diferencia es despreciable.

**Propiedades:**

* No acota los valores a un intervalo fijo.
* **Conserva la forma** de la distribución: si era asimétrica, lo sigue siendo.
* Es **sensible a atípicos**: el 200,000 infló la media (de ~24,000 a 49,000) y la desviación, y comprimió a los otros seis valores alrededor de −0.5.
* Es la opción por defecto para regresión logística, SVM, PCA y redes neuronales.

## 4.4 Normalización min-max (`MinMaxScaler`)

Lleva cada variable al intervalo $[0, 1]$ (o a otro intervalo $[a, b]$):

$$x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}, \qquad x'' = a + x'(b - a).$$

**Cálculo a mano.** $x_{\min}=15{,}000$, $x_{\max}=200{,}000$, rango $=185{,}000$. Para 22,000: $x' = 7{,}000/185{,}000 \approx 0.038$; para 35,000: $x'\approx 0.108$.

```python
from sklearn.preprocessing import MinMaxScaler

mm = MinMaxScaler()
print(pd.DataFrame({"ingreso": ingresos.ravel(), "min-max": mm.fit_transform(ingresos).ravel().round(3)}))
```

**Propiedades:**

* Garantiza un rango acotado, útil para redes neuronales y para variables con **límites naturales** (porcentajes, calificaciones de 0 a 10, intensidad de píxeles de 0 a 255).
* **Muy sensible a atípicos**: un solo valor extremo "aplasta" a los demás cerca de 0 (seis de siete personas quedaron por debajo de 0.11).
* Un valor nuevo fuera del rango de entrenamiento produce resultados fuera de $[0,1]$ (se puede usar `clip=True` para recortarlos):

```python
print("Ingreso nuevo de 250,000 →", mm.transform([[250_000]]).ravel().round(3))
print("Con clip=True →", MinMaxScaler(clip=True).fit(ingresos).transform([[250_000]]).ravel())
```

## 4.5 Escalado robusto (`RobustScaler`)

Usa estadísticos **resistentes a atípicos**: la mediana y el rango intercuartílico (IQR):

$$x' = \frac{x - \text{mediana}}{Q_3 - Q_1}.$$

**Cálculo a mano.** Ordenados: 15, 18, 22, **25**, 28, 35, 200 (miles). Mediana = 25,000. Con la interpolación lineal que usa NumPy, $Q_1 = 20{,}000$ y $Q_3 = 31{,}500$, así que IQR = 11,500. Para 35,000: $x' = 10{,}000/11{,}500 \approx 0.87$; para 200,000: $x' \approx 15.2$.

```python
from sklearn.preprocessing import RobustScaler

rb = RobustScaler()
print(f"mediana = {rb.fit(ingresos).center_[0]:,.0f}   IQR = {rb.scale_[0]:,.0f}")
print(pd.DataFrame({"ingreso": ingresos.ravel(), "robusto": rb.transform(ingresos).ravel().round(2)}))
```

**Propiedades:** los seis valores "normales" quedan bien repartidos entre −0.9 y +0.9, mientras que el atípico se va lejos (15.2) **sin arrastrar a los demás**. Es la elección natural cuando hay valores extremos legítimos que no queremos eliminar. Ojo: no elimina los atípicos ni acota los valores.

## 4.6 Escalado por máximo absoluto (`MaxAbsScaler`)

Divide entre el máximo valor absoluto: $x' = x / \max_i |x_i|$, de modo que los valores quedan en $[-1, 1]$. **No centra** los datos, por lo que conserva los ceros. Es el adecuado para **matrices dispersas** (*sparse*), como las de conteo de palabras: centrar convertiría millones de ceros en valores distintos de cero y la matriz dejaría de ser dispersa.

## 4.7 Comparación visual

```python
from sklearn.preprocessing import MaxAbsScaler

escaladores = {"Original": None, "StandardScaler": StandardScaler(), "MinMaxScaler": MinMaxScaler(),
               "RobustScaler": RobustScaler(), "MaxAbsScaler": MaxAbsScaler()}
fig, ejes = plt.subplots(1, 5, figsize=(16, 3.2))
for eje, (nombre, e) in zip(ejes, escaladores.items()):
    valores = ingresos.ravel() if e is None else e.fit_transform(ingresos).ravel()
    eje.scatter(valores[:4].tolist() + valores[5:].tolist(), np.zeros(6), s=60, label="normales")
    eje.scatter(valores[4], 0, s=90, c="r", marker="X", label="atípico")
    eje.set_yticks([]); eje.set_title(nombre)
ejes[0].legend(fontsize=8); plt.tight_layout(); plt.show()
```

Un experimento más completo, con una variable de dos dimensiones con atípicos:

```python
rng = np.random.default_rng(0)
datos2d = np.r_[rng.multivariate_normal([50, 3000], [[100, 5000], [5000, 4e5]], size=300),
                [[160, 3500], [55, 9000], [140, 8500]]]          # tres atípicos
fig, ejes = plt.subplots(1, 4, figsize=(16, 3.8))
for eje, (nombre, e) in zip(ejes, [("Original", None), ("StandardScaler", StandardScaler()),
                                   ("MinMaxScaler", MinMaxScaler()), ("RobustScaler", RobustScaler())]):
    D = datos2d if e is None else e.fit_transform(datos2d)
    eje.scatter(D[:-3, 0], D[:-3, 1], s=8, alpha=0.6); eje.scatter(D[-3:, 0], D[-3:, 1], c="r", marker="X", s=60)
    eje.set_title(nombre)
plt.tight_layout(); plt.show()
```

Observa los ejes: en Min-Max la nube principal queda comprimida en una esquina; en Robusto, la nube principal queda centrada en (0, 0) con dispersión unitaria aproximada, y los atípicos simplemente quedan lejos.

## 4.8 Transformaciones que cambian la forma de la distribución

Los escaladores anteriores son **transformaciones afines** ($ax + b$): cambian la escala, pero **no la forma**. Si una variable tiene una cola larga a la derecha (ingresos, precios, poblaciones, tiempos de espera), seguirá teniéndola. Muchos modelos (en especial los lineales y los basados en distancias) funcionan mejor cuando las variables son aproximadamente **simétricas**.

### Logaritmo

La transformación más común para variables positivas con sesgo a la derecha es $x' = \log(x)$, o $x' = \log(1 + x)$ si hay ceros (`np.log1p`). El logaritmo convierte diferencias **multiplicativas** en **aditivas**: pasar de 10,000 a 20,000 equivale a pasar de 100,000 a 200,000.

### Box-Cox y Yeo-Johnson

Generalizan el logaritmo con un parámetro $\lambda$ que se **estima por máxima verosimilitud** para que el resultado se parezca lo más posible a una normal:

* **Box-Cox** (solo para $x > 0$):
$$x^{(\lambda)} = \begin{cases} \dfrac{x^\lambda - 1}{\lambda} & \lambda \neq 0 \\[2mm] \log x & \lambda = 0\end{cases}$$
* **Yeo-Johnson**: extensión que admite ceros y negativos. Es la opción por defecto de `PowerTransformer`.

### Transformación por cuantiles

`QuantileTransformer` mapea cada valor a su **percentil** en los datos de entrenamiento y luego a la distribución deseada (uniforme o normal). Es la transformación más agresiva: cualquier distribución termina siendo uniforme o normal, y los atípicos quedan "domados". El costo es que distorsiona distancias y relaciones lineales.

```python
from sklearn.preprocessing import PowerTransformer, QuantileTransformer

casas = pd.read_csv("data/Saratoga/Saratoga.csv")
v = casas[["lotSize"]].values + 0.01   # tamaño del terreno (acres), muy sesgado a la derecha

transformaciones = {
    "Original": v,
    "log": np.log(v),
    "Box-Cox": PowerTransformer(method="box-cox").fit_transform(v),
    "Yeo-Johnson": PowerTransformer(method="yeo-johnson").fit_transform(v),
    "Cuantiles → normal": QuantileTransformer(output_distribution="normal", n_quantiles=500).fit_transform(v),
}
from scipy.stats import skew
fig, ejes = plt.subplots(1, 5, figsize=(17, 3.3))
for eje, (nombre, valores) in zip(ejes, transformaciones.items()):
    eje.hist(valores.ravel(), bins=40, color="tab:blue", alpha=0.75)
    eje.set_title(f"{nombre}\nasimetría = {skew(valores.ravel()):.2f}")
plt.tight_layout(); plt.show()
print("λ estimado por Box-Cox:", PowerTransformer(method="box-cox").fit(v).lambdas_.round(3))
```

La **asimetría** (*skewness*) pasa de valores grandes a casi 0. `PowerTransformer` además estandariza el resultado por defecto (`standardize=True`).

### Otras técnicas útiles

* **Discretización** (`KBinsDiscretizer`): convertir una variable continua en categorías (por ejemplo, edad → rangos). Permite a un modelo lineal captar relaciones no lineales.
* **Características polinomiales** (`PolynomialFeatures`) y **funciones de base radial**: crean términos nuevos ($x^2$, $x_1x_2$, $e^{-\gamma(x-c)^2}$). Las veremos en el capítulo 9.
* **Recorte** (*clipping* o *winsorizing*): limitar los valores a ciertos percentiles para reducir el efecto de atípicos.

## 4.9 Normalización por filas (`Normalizer`)

¡Cuidado con la terminología! `Normalizer` no trabaja por columnas sino **por filas**: divide cada observación entre su norma para que tenga longitud 1:

$$\mathbf{x}' = \frac{\mathbf{x}}{\|\mathbf{x}\|_2}.$$

Sirve cuando lo importante es la **dirección** del vector y no su magnitud, por ejemplo con vectores de frecuencias de palabras (un documento largo y uno corto sobre el mismo tema deben parecerse). Después de normalizar, el producto punto entre dos filas es su **similitud coseno**.

```python
from sklearn.preprocessing import Normalizer

docs = np.array([[3, 0, 1],      # documento corto
                 [30, 0, 10],    # mismo tema, 10 veces más largo
                 [0, 4, 0]])     # otro tema
print(Normalizer().fit_transform(docs).round(3))
```

## 4.10 ¿Qué columnas escalar, y con qué?

No todo lo que está en una tabla debe pasar por un escalador:

* **Sí:** variables numéricas continuas o discretas con muchos valores (edad, ingreso, temperatura, superficie).
* **No:** variables *dummy* de un one-hot (0/1): ya están en una escala comparable y perderían su interpretación. **Identificadores** (ID de cliente, número de serie): ¡no deberían ni siquiera estar en el modelo! **La variable objetivo** en clasificación.
* **Depende:** variables ordinales codificadas (1, 2, 3…), variables binarias numéricas.

Y no todas las columnas deben escalarse igual. Una guía práctica:

| Situación de la variable | Transformación sugerida |
|---|---|
| Aproximadamente simétrica, sin atípicos fuertes | `StandardScaler` |
| Acotada de forma natural (porcentajes, calificaciones) | `MinMaxScaler` |
| Con atípicos legítimos | `RobustScaler` |
| Positiva con cola larga a la derecha | `log` / `PowerTransformer`, luego estandarizar |
| Matriz dispersa | `MaxAbsScaler` |
| Muy irregular, multimodal | `QuantileTransformer` |

### Detectar atípicos con la regla del IQR

Una regla clásica (Tukey) marca como atípico todo valor fuera de $[Q_1 - 1.5\,\text{IQR},\; Q_3 + 1.5\,\text{IQR}]$. Apliquémosla a la tabla `datos_para_escalado.csv`:

```python
datos = pd.read_csv("data/datos_para_escalado.csv")
datos
```

```python
def resumen_atipicos(df):
    filas = []
    for c in df.select_dtypes("number").columns:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1
        fuera = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
        filas.append({"columna": c, "min": s.min(), "max": s.max(), "asimetría": skew(s), "atípicos (IQR)": fuera})
    return pd.DataFrame(filas).set_index("columna").round(2)

resumen_atipicos(datos)
```

Con este diagnóstico decidimos:

* `edad`, `presion_sistolica`: sin atípicos → **estandarizar**.
* `porcentaje_asistencia`, `calificacion_examen`, `horas_estudio_diarias`: rangos naturales acotados → **min-max**.
* `gasto_medico_anual`: con atípicos → **robusto**.
* `tipo`: categórica → no se escala (se codifica, cap. 5).

## 4.11 Escalado por columnas con `ColumnTransformer` (y sin fuga de datos)

`ColumnTransformer` aplica a cada grupo de columnas su propio transformador y concatena los resultados. Cada transformador se describe con una tupla `(nombre, transformador, columnas)`:

```python
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

cols_std = ["edad", "presion_sistolica"]
cols_minmax = ["porcentaje_asistencia", "calificacion_examen", "horas_estudio_diarias"]
cols_robust = ["gasto_medico_anual"]

escalador_columnas = ColumnTransformer(
    transformers=[
        ("std", StandardScaler(), cols_std),
        ("minmax", MinMaxScaler(), cols_minmax),
        ("robust", RobustScaler(), cols_robust),
    ],
    remainder="passthrough",            # las columnas no listadas ('tipo') pasan sin cambios
    verbose_feature_names_out=False,    # nombres limpios: 'edad' en lugar de 'std__edad'
).set_output(transform="pandas")        # devuelve un DataFrame con nombres de columnas

# 1) PRIMERO se separa entrenamiento y prueba
ent, prueba = train_test_split(datos, test_size=0.25, random_state=0)

# 2) Se ajusta SOLO con entrenamiento…
ent_esc = escalador_columnas.fit_transform(ent)
# 3) …y se aplica lo aprendido a prueba
prueba_esc = escalador_columnas.transform(prueba)
ent_esc.round(3)
```

```python
prueba_esc.round(3)
```

Fíjate en que algunos valores de prueba pueden quedar fuera de $[0, 1]$ en las columnas min-max: es **correcto**. Significa que esos valores están fuera del rango visto en entrenamiento, exactamente lo que ocurrirá con datos nuevos en producción.

### Los parámetros aprendidos

Cada transformador interno guarda lo que aprendió; se accede con `named_transformers_`:

```python
print("Medias:", escalador_columnas.named_transformers_["std"].mean_.round(2))
print("Mínimos:", escalador_columnas.named_transformers_["minmax"].data_min_)
print("Medianas:", escalador_columnas.named_transformers_["robust"].center_)
```

### Revertir la transformación

Todos los escaladores tienen `inverse_transform`, útil para interpretar resultados en las unidades originales (por ejemplo, centroides de K-medias o predicciones de una red neuronal que predice un objetivo escalado):

```python
std = escalador_columnas.named_transformers_["std"]
print(std.inverse_transform(ent_esc[cols_std].head(3)).round(1))
print(ent[cols_std].head(3).values)
```

### La fuga de datos, una vez más

Si ajustamos el escalador con **todos** los datos antes de partir, la media y la desviación incorporan información del conjunto de prueba. El modelo, de manera indirecta, "conoce" algo de los datos con los que será evaluado. Con escaladores el efecto suele ser pequeño, pero con otras transformaciones (selección de variables, codificación por objetivo, imputación) puede ser enorme (cap. 3). La práctica correcta es siempre la misma:

1. Separar entrenamiento y prueba.
2. `fit` del transformador **solo** con entrenamiento.
3. `transform` de entrenamiento, prueba y datos nuevos con los parámetros aprendidos.

Y la forma más segura de cumplirla es meter el escalador dentro de un `Pipeline` (cap. 7).

## Resumen

* Escalar evita que las variables dominen por su magnitud. Es **crítico** para métodos basados en distancias, descenso de gradiente, regularización y PCA, e **irrelevante** para árboles y sus ensambles.
* `StandardScaler` (media 0, desviación 1) es el escalador por defecto; `MinMaxScaler` acota a un rango; `RobustScaler` resiste atípicos; `MaxAbsScaler` preserva la dispersión de matrices *sparse*.
* Las transformaciones afines no cambian la forma de la distribución; el **logaritmo**, **Box-Cox**, **Yeo-Johnson** y los **cuantiles** sí, y ayudan con variables muy sesgadas.
* `Normalizer` trabaja por **filas**, no por columnas.
* Se decide **qué** columnas escalar y **cómo** según su naturaleza; `ColumnTransformer` aplica un tratamiento distinto a cada grupo.
* Siempre `fit` con entrenamiento y `transform` con todo lo demás.

## Ejercicios

1. Calcula a mano la estandarización de los valores 2, 4, 4, 4, 5, 5, 7, 9 y compruébala con `StandardScaler`.
2. ¿Por qué un árbol de decisión no se ve afectado por `StandardScaler`, ni por `np.log`? ¿Le afectaría `PolynomialFeatures`?
3. ¿Qué escalador usarías para: (a) la intensidad de los píxeles de una imagen; (b) el monto de transacciones bancarias; (c) una matriz de conteo de palabras con 50,000 columnas?
4. **Práctica.** Con `data/Saratoga/Saratoga.csv`, compara el RMSE (validación cruzada) de un `KNeighborsRegressor` para predecir `price` con: sin escalar, `StandardScaler`, `MinMaxScaler`, `RobustScaler` y `QuantileTransformer`. Usa solo las columnas numéricas.
5. **Práctica.** Demuestra con código que, en el ejemplo de los ingresos, si la persona de 200,000 desaparece, el `RobustScaler` cambia mucho menos sus parámetros que el `StandardScaler`.
6. ¿Qué pasaría si escalas las variables *dummy* de un one-hot con `StandardScaler` antes de entrenar una regresión Lasso? ¿Es un error grave?

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. Media = 5, desviación poblacional = 2: z = −1.5, −0.5, −0.5, −0.5, 0, 0, 1, 2.
2. Porque solo usa el orden de los valores para elegir umbrales, y ambas transformaciones son monótonas crecientes. `PolynomialFeatures` sí le afectaría porque crea variables nuevas (productos), aunque `x²` sola sobre valores positivos también es monótona.
3. (a) dividir entre 255 o `MinMaxScaler`; (b) logaritmo o `RobustScaler` por los atípicos; (c) `MaxAbsScaler` (o ninguno) para conservar la dispersión.
4. Los escalados superan claramente a no escalar; las diferencias entre escaladores son menores.
5. Compara `scaler.mean_`/`scale_` frente a `center_`/`scale_` con y sin el valor extremo.
6. Las dummies pierden su interpretación 0/1 y su penalización depende de la frecuencia de cada categoría. No es catastrófico, pero suele preferirse dejarlas sin escalar.
</details>
