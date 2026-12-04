# Capítulo 15. Aprendizaje por ensambles y bosques aleatorios

Si le preguntas algo complicado a miles de personas elegidas al azar y combinas sus respuestas, a menudo obtendrás una respuesta mejor que la de un experto. Es la **sabiduría de las multitudes**. Del mismo modo, si combinas las predicciones de un grupo de modelos (un **ensamble**), con frecuencia obtendrás mejores predicciones que con el mejor de ellos por separado.

Los métodos de ensamble ganan una y otra vez las competencias de aprendizaje automático con datos tabulares, y en la industria los ***gradient boosting*** son, junto con las redes neuronales, los modelos más usados.

En este capítulo:

* entenderemos **por qué** funciona combinar modelos (y cuándo no);
* construiremos **clasificadores por votación** (duros y suaves);
* estudiaremos ***bagging***, la evaluación **fuera de la bolsa** y los **bosques aleatorios**;
* veremos ***boosting***: **AdaBoost** y ***gradient boosting***, implementado desde cero;
* combinaremos modelos con ***stacking***;
* y retomaremos los problemas de Saratoga para medir cuánto ganan los ensambles frente a un solo árbol.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 15.1 ¿Por qué funcionan los ensambles?

Imagina una moneda ligeramente cargada que cae águila el 51% de las veces. Si la lanzas 1 000 veces, la probabilidad de que la **mayoría** de los lanzamientos sean águila es cercana a 75%; con 10 000 lanzamientos, supera el 97%. Es la **ley de los grandes números**.

Ahora piensa en 1 000 clasificadores que aciertan, cada uno, el 51% de las veces. Si sus errores fueran **independientes**, la votación mayoritaria acertaría ¡alrededor del 75% de las veces!

```python
from scipy.stats import binom

for n in [1, 11, 101, 1001, 10001]:
    p_mayoria = 1 - binom.cdf(n // 2, n, 0.51)
    print(f"{n:>6} clasificadores independientes con 51% de exactitud → la mayoría acierta con prob. {p_mayoria:.3f}")
```

```python
lanzamientos = (np.random.rand(10_000, 10) < 0.51).astype(int)
proporcion = lanzamientos.cumsum(axis=0) / np.arange(1, 10_001).reshape(-1, 1)
plt.figure(figsize=(8, 4))
plt.plot(proporcion); plt.axhline(0.51, color="k", ls="--", lw=1.5, label="51%"); plt.axhline(0.5, color="k", lw=1)
plt.xscale("log"); plt.xlabel("Número de lanzamientos"); plt.ylabel("Proporción de águilas")
plt.title("Ley de los grandes números: 10 series de lanzamientos de una moneda cargada"); plt.legend(); plt.show()
```

El problema es la **independencia**: si los modelos se entrenan con los mismos datos, tienden a cometer los **mismos errores**, y votar no ayuda tanto. La clave de los ensambles es la **diversidad**. Hay dos formas principales de conseguirla:

1. Usar **algoritmos distintos** (votación, *stacking*).
2. Usar el **mismo algoritmo** con **subconjuntos aleatorios distintos** de los datos o de las características (*bagging*, bosques aleatorios).

### La matemática de promediar

Si promediamos $B$ modelos cuyas predicciones tienen varianza $\sigma^2$ y correlación $\rho$ entre sí, la varianza del promedio es

$$\operatorname{Var}\Big(\frac1B\sum_{b=1}^B\hat f_b\Big) = \rho\,\sigma^2 + \frac{1-\rho}{B}\sigma^2.$$

Al aumentar $B$, el segundo término desaparece, pero el primero no: **la correlación entre modelos pone un piso a la reducción de varianza**. Los bosques aleatorios se diseñaron precisamente para reducir $\rho$.

## 15.2 Clasificadores por votación

La forma más simple: entrenar varios clasificadores distintos y predecir la clase más votada (**votación dura**).

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, random_state=42)

votacion = VotingClassifier(estimators=[
    ("lr", LogisticRegression(random_state=42)),
    ("rf", RandomForestClassifier(random_state=42)),
    ("svc", SVC(random_state=42)),
    ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))),
])
votacion.fit(X_ent, y_ent)
for nombre, clf in votacion.named_estimators_.items():
    print(f"{nombre:<5} {clf.score(X_pru, y_pru):.3f}")
print(f"Votación dura: {votacion.score(X_pru, y_pru):.3f}")
```

¡Sorpresa! Aquí la votación dura no supera al mejor clasificador individual. Con solo cuatro votantes, bastante correlacionados entre sí (todos aciertan y fallan en casi las mismas instancias), y uno de ellos (la regresión logística, lineal) claramente más débil, los votos no se compensan. Es un buen recordatorio de que la "sabiduría de las multitudes" depende de la diversidad y de la calidad de los votantes; un ensamble siempre debe **validarse**, no darse por bueno.

Si todos los clasificadores pueden estimar probabilidades, la **votación suave** promedia las probabilidades y elige la clase con mayor promedio. Suele funcionar mejor, porque da más peso a los votos **seguros**:

```python
votacion.set_params(voting="soft", svc__probability=True).fit(X_ent, y_ent)
print(f"Votación suave: {votacion.score(X_pru, y_pru):.3f}")
```

## 15.3 *Bagging* y *pasting*

En lugar de usar algoritmos distintos, podemos entrenar el **mismo** algoritmo con **muestras aleatorias distintas** del conjunto de entrenamiento:

* ***Bagging*** (*bootstrap aggregating*): muestras **con reemplazo** (*bootstrap*).
* ***Pasting***: muestras **sin reemplazo**.

Cada predictor individual tiene más sesgo que si se entrenara con todos los datos (ve menos datos), pero la agregación reduce **tanto el sesgo como la varianza**; en conjunto, el ensamble suele tener un sesgo similar al de un solo predictor y una **varianza mucho menor**. Además, los predictores se entrenan **en paralelo** (`n_jobs=-1`).

```python
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import DecisionBoundaryDisplay

arbol = DecisionTreeClassifier(random_state=42).fit(X_ent, y_ent)
bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=500, max_samples=100, n_jobs=-1,
                        random_state=42).fit(X_ent, y_ent)

fig, ejes = plt.subplots(1, 2, figsize=(14, 4.5))
for eje, (m, titulo) in zip(ejes, [(arbol, "Un árbol de decisión"), (bag, "Bagging de 500 árboles")]):
    DecisionBoundaryDisplay.from_estimator(m, X, response_method="predict", cmap="RdBu_r", alpha=0.35, ax=eje)
    eje.scatter(X_ent[:, 0], X_ent[:, 1], c=y_ent, cmap="RdBu_r", edgecolor="k", s=14)
    eje.set_title(f"{titulo}: exactitud de prueba {m.score(X_pru, y_pru):.3f}")
plt.tight_layout(); plt.show()
```

La frontera del ensamble es mucho más suave y generaliza mejor: los "caprichos" de cada árbol se cancelan al votar.

### Evaluación fuera de la bolsa (OOB)

Con muestras *bootstrap* de tamaño $n$, ¿qué fracción de las instancias **no** aparece en una muestra dada? Cada instancia tiene probabilidad $(1-\frac1n)^n$ de no ser elegida nunca, y

$$\lim_{n\to\infty}\Big(1-\frac1n\Big)^n = e^{-1}\approx0.368.$$

Así que cada predictor deja fuera, en promedio, el 37% de las instancias: son sus instancias **fuera de la bolsa** (*out-of-bag*, OOB). Podemos evaluar cada predictor en ellas, y combinar esas evaluaciones para estimar el desempeño del ensamble **sin necesidad de un conjunto de validación** aparte:

```python
bag_oob = BaggingClassifier(DecisionTreeClassifier(), n_estimators=500, oob_score=True, n_jobs=-1,
                            random_state=42).fit(X_ent, y_ent)
print(f"Exactitud estimada OOB: {bag_oob.oob_score_:.3f}")
print(f"Exactitud real en prueba: {bag_oob.score(X_pru, y_pru):.3f}")
print(f"Fracción de instancias OOB (teórica {np.exp(-1):.3f}):",
      f"{1 - len(np.unique(bag_oob.estimators_samples_[0])) / len(X_ent):.3f}")
```

### Parches y subespacios aleatorios

`BaggingClassifier` también puede muestrear **características** (`max_features`, `bootstrap_features`). Muestrear instancias y características a la vez se llama **parches aleatorios**; muestrear solo características, **subespacios aleatorios**. Es especialmente útil con muchas variables (por ejemplo, imágenes), y aumenta la diversidad a costa de un poco más de sesgo.

## 15.4 Bosques aleatorios

Un **bosque aleatorio** (*random forest*) es un ensamble de árboles de decisión entrenados con *bagging*, con una aleatoriedad extra: en **cada nodo**, el árbol busca el mejor corte solo entre un **subconjunto aleatorio de características** (por defecto, $\sqrt m$ en clasificación). Esto obliga a los árboles a ser más diferentes entre sí, **reduce la correlación** $\rho$, y por la fórmula de la sección 15.1, reduce más la varianza del promedio.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score

Xc, yc = load_breast_cancer(return_X_y=True, as_frame=True)
for nombre, modelo in [
    ("Un árbol", DecisionTreeClassifier(random_state=0)),
    ("Bagging de árboles (todas las variables)", BaggingClassifier(DecisionTreeClassifier(), n_estimators=300, random_state=0, n_jobs=-1)),
    ("Bosque aleatorio (√m variables por nodo)", RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)),
]:
    print(f"{nombre:<42} exactitud (VC 10) = {cross_val_score(modelo, Xc, yc, cv=10).mean():.4f}")
```

¿Cuántos árboles? Más árboles **nunca empeoran** el desempeño de un bosque aleatorio (no sobreajusta por tener más árboles); simplemente, a partir de cierto punto, deja de mejorar y solo cuesta más tiempo:

```python
rf_creciente = RandomForestClassifier(warm_start=True, oob_score=True, random_state=0, n_jobs=-1)
n_arboles, oob = range(15, 401, 15), []
for n in n_arboles:
    rf_creciente.set_params(n_estimators=n).fit(Xc, yc)
    oob.append(1 - rf_creciente.oob_score_)
plt.plot(list(n_arboles), oob, "o-", ms=3); plt.xlabel("Número de árboles"); plt.ylabel("Error OOB")
plt.title("El error se estabiliza al aumentar el número de árboles"); plt.show()
```

### Hiperparámetros principales

| Hiperparámetro | Papel |
|---|---|
| `n_estimators` | Número de árboles: cuantos más, mejor (hasta estabilizarse) |
| `max_features` | Variables candidatas por nodo: menor → árboles más diversos y más sesgados |
| `max_depth`, `min_samples_leaf`, `max_leaf_nodes` | Regularizan cada árbol (por defecto, árboles completos) |
| `max_samples` | Tamaño de cada muestra *bootstrap* |
| `class_weight` | Para clases desbalanceadas (`"balanced"`, `"balanced_subsample"`) |

Los bosques aleatorios funcionan bastante bien **con los valores por defecto**, lo que los convierte en un excelente primer modelo para cualquier problema tabular.

### *Extra-Trees*

Los **árboles extremadamente aleatorios** (*Extra-Trees*) van un paso más allá: en cada nodo, en lugar de buscar el **mejor** umbral para cada característica candidata, eligen un umbral **al azar** y se quedan con el mejor de esos cortes aleatorios. Esto añade sesgo pero reduce varianza, y los hace mucho más rápidos de entrenar.

```python
from sklearn.ensemble import ExtraTreesClassifier
import time

for modelo in [RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
               ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=-1)]:
    t0 = time.perf_counter(); acc = cross_val_score(modelo, Xc, yc, cv=10).mean()
    print(f"{type(modelo).__name__:<24} exactitud = {acc:.4f}  ({time.perf_counter() - t0:.1f} s)")
```

### Importancia de las variables

Un bosque promedia la importancia MDI de sus árboles, lo que la vuelve mucho más estable que la de un árbol individual. Un ejemplo visual muy ilustrativo: entrenemos un bosque con imágenes de dígitos escritos a mano (8×8 píxeles) y veamos qué píxeles usa.

```python
from sklearn.datasets import load_digits

digitos = load_digits()
rf_dig = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(digitos.data, digitos.target)
fig, ejes = plt.subplots(1, 2, figsize=(10, 4))
ejes[0].imshow(digitos.images[0], cmap="binary"); ejes[0].set_title("Un dígito de ejemplo")
im = ejes[1].imshow(rf_dig.feature_importances_.reshape(8, 8), cmap="hot")
ejes[1].set_title("Importancia de cada píxel"); fig.colorbar(im, ax=ejes[1])
for e in ejes: e.axis("off")
plt.show()
```

Los bordes de la imagen casi no importan (siempre están en blanco); el centro, donde se distinguen los trazos, concentra la importancia.

## 15.5 *Boosting*

El ***boosting*** combina predictores **débiles** (apenas mejores que el azar) en uno **fuerte**, pero a diferencia del *bagging*, los entrena **secuencialmente**: cada predictor intenta **corregir los errores** de los anteriores. Mientras el *bagging* reduce principalmente la **varianza**, el *boosting* reduce principalmente el **sesgo**.

### AdaBoost

**AdaBoost** (*Adaptive Boosting*) presta más atención a las instancias que los predictores anteriores clasificaron mal, **aumentando sus pesos**:

1. Todos los pesos empiezan iguales: $w^{(i)} = 1/n$.
2. Se entrena el predictor $j$ con los pesos actuales y se calcula su error ponderado:
$$r_j = \frac{\sum_{i:\ \hat y_j^{(i)}\ne y^{(i)}}w^{(i)}}{\sum_iw^{(i)}}.$$
3. Se calcula el peso del predictor (cuanto más preciso, mayor; si adivina al azar, cero):
$$\alpha_j = \eta\log\frac{1-r_j}{r_j}.$$
4. Se aumentan los pesos de las instancias mal clasificadas: $w^{(i)}\leftarrow w^{(i)}e^{\alpha_j}$, y se normalizan.
5. Se repite. Para predecir, cada predictor vota con peso $\alpha_j$.

```python
from sklearn.ensemble import AdaBoostClassifier

fig, ejes = plt.subplots(1, 3, figsize=(18, 4.5))
for eje, n in zip(ejes, [1, 10, 200]):
    ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=n, learning_rate=0.5,
                             random_state=42).fit(X_ent, y_ent)
    DecisionBoundaryDisplay.from_estimator(ada, X, response_method="predict", cmap="RdBu_r", alpha=0.35, ax=eje)
    eje.scatter(X_ent[:, 0], X_ent[:, 1], c=y_ent, cmap="RdBu_r", edgecolor="k", s=14)
    eje.set_title(f"AdaBoost con {n} tocón(es): prueba {ada.score(X_pru, y_pru):.3f}")
plt.tight_layout(); plt.show()
```

Un "tocón" (*stump*) es un árbol de profundidad 1: una sola pregunta. Uno solo es muy débil, pero cientos de ellos, cada uno enfocado en los errores de los anteriores, dibujan una frontera compleja.

### *Gradient boosting*

El ***gradient boosting*** también agrega predictores secuencialmente, pero en vez de reponderar instancias, cada predictor nuevo se ajusta a los **errores residuales** del ensamble actual. Implementémoslo desde cero para regresión:

```python
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(42)
x = rng.uniform(-0.5, 0.5, (100, 1))
y_r = 3 * x[:, 0] ** 2 + 0.05 * rng.normal(size=100)

arbol1 = DecisionTreeRegressor(max_depth=2, random_state=42).fit(x, y_r)
res1 = y_r - arbol1.predict(x)                      # lo que el primer árbol no explica
arbol2 = DecisionTreeRegressor(max_depth=2, random_state=43).fit(x, res1)
res2 = res1 - arbol2.predict(x)
arbol3 = DecisionTreeRegressor(max_depth=2, random_state=44).fit(x, res2)

malla = np.linspace(-0.5, 0.5, 500).reshape(-1, 1)
fig, ejes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
objetivos = [y_r, res1, res2]; arboles = [arbol1, arbol2, arbol3]
for i in range(3):
    ejes[i, 0].scatter(x, objetivos[i], s=8, color="gray"); ejes[i, 0].plot(malla, arboles[i].predict(malla), "C2", lw=2)
    ejes[i, 0].set_title(f"Árbol {i + 1} ajustado a {'y' if i == 0 else f'los residuos {i}'}")
    pred_ens = sum(a.predict(malla) for a in arboles[: i + 1])
    ejes[i, 1].scatter(x, y_r, s=8, color="gray"); ejes[i, 1].plot(malla, pred_ens, "C3", lw=2)
    ejes[i, 1].set_title(f"Ensamble = suma de {i + 1} árbol(es)")
plt.tight_layout(); plt.show()
```

¿Por qué "gradiente"? Para el MSE, los residuos $y_i-F(\mathbf{x}_i)$ son exactamente el **gradiente negativo** de la pérdida respecto a la predicción $F(\mathbf{x}_i)$. Así, cada árbol nuevo da un paso de **descenso de gradiente en el espacio de funciones**. Para otras pérdidas (log-loss en clasificación, error absoluto, Huber…) se ajusta cada árbol al gradiente negativo correspondiente (los **pseudo-residuos**).

El modelo final es $F_M(\mathbf{x}) = F_0 + \eta\sum_{m=1}^Mh_m(\mathbf{x})$, donde $\eta$ es la **tasa de aprendizaje** (*shrinkage*): cada árbol contribuye solo una fracción. Una $\eta$ pequeña requiere más árboles, pero casi siempre **generaliza mejor**. Como el *boosting* sí puede sobreajustar al añadir árboles, conviene usar **parada temprana**:

```python
from sklearn.ensemble import GradientBoostingRegressor

fig, ejes = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
for eje, (eta, n) in zip(ejes, [(1.0, 3), (0.05, 92)]):
    gb = GradientBoostingRegressor(max_depth=2, n_estimators=n, learning_rate=eta, random_state=42).fit(x, y_r)
    eje.scatter(x, y_r, s=8, color="gray"); eje.plot(malla, gb.predict(malla), "C3", lw=2)
    eje.set_title(f"learning_rate = {eta}, {n} árboles")
plt.tight_layout(); plt.show()

gb_parada = GradientBoostingRegressor(max_depth=2, learning_rate=0.05, n_estimators=1000, n_iter_no_change=10,
                                      validation_fraction=0.2, random_state=42).fit(x, y_r)
print("Árboles usados con parada temprana:", gb_parada.n_estimators_)
```

### *Gradient boosting* basado en histogramas

Para conjuntos grandes, scikit-learn ofrece `HistGradientBoostingClassifier` y `HistGradientBoostingRegressor`, inspirados en **LightGBM**. Discretizan cada característica en a lo más 255 contenedores, lo que acelera enormemente la búsqueda de cortes (complejidad $O(b\,m)$ por nodo en vez de $O(n\log n\,m)$), y además:

* manejan **valores faltantes** y **variables categóricas** de forma nativa;
* activan la **parada temprana** automáticamente con más de 10 000 instancias;
* son decenas de veces más rápidos que `GradientBoosting*` con datos grandes.

Otras bibliotecas muy populares de *gradient boosting*, optimizadas y con GPU: **XGBoost**, **LightGBM** y **CatBoost**. Sus interfaces son compatibles con scikit-learn.

## 15.6 *Stacking*

En la votación, las predicciones se combinan con una regla fija. El ***stacking*** (apilamiento) **aprende** a combinarlas: entrena un modelo final, el **meta-aprendiz** (*blender*), que recibe como entrada las predicciones de los modelos base. Para evitar fugas de información, esas predicciones se generan con **validación cruzada** (predicciones *out-of-fold*): cada instancia se predice con modelos que no la vieron.

```python
from sklearn.ensemble import StackingClassifier

stack = StackingClassifier(
    estimators=[("lr", LogisticRegression(random_state=42)),
                ("rf", RandomForestClassifier(random_state=42)),
                ("svc", SVC(probability=True, random_state=42)),
                ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)))],
    final_estimator=LogisticRegression(), cv=5)
stack.fit(X_ent, y_ent)
print(f"Stacking: {stack.score(X_pru, y_pru):.3f}")
print("Pesos aprendidos por el meta-aprendiz:", stack.final_estimator_.coef_.round(2))
```

## 15.7 Caso de estudio: Saratoga, revisitado

En el capítulo 13, un árbol de decisión clasificaba las casas de Saratoga en tres categorías de precio con ≈ 65% de exactitud. Veamos qué logran los ensambles, primero en ese problema y después en la regresión del precio del capítulo 2.

```python
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold

casas = pd.read_csv("data/Saratoga/saratoga_classes.csv", encoding="utf-8-sig")
casas["categoria"] = pd.qcut(casas["price"], 3, labels=["económica", "media", "cara"])
X_s, y_s = casas.drop(columns=["price", "categoria"]), casas["categoria"]
categoricas = X_s.select_dtypes(exclude="number").columns

ordinal = make_column_transformer(
    (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), make_column_selector(dtype_exclude="number")),
    remainder="passthrough", verbose_feature_names_out=False)
escalado = make_column_transformer(
    (OneHotEncoder(drop="if_binary", handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
    (StandardScaler(), make_column_selector(dtype_include="number")))

candidatos = {
    "Árbol (max_depth=4)": make_pipeline(ordinal, DecisionTreeClassifier(max_depth=4, random_state=0)),
    "Regresión logística": make_pipeline(escalado, LogisticRegression(max_iter=2000)),
    "Bosque aleatorio": make_pipeline(ordinal, RandomForestClassifier(n_estimators=400, min_samples_leaf=3, random_state=0, n_jobs=-1)),
    "Extra-Trees": make_pipeline(ordinal, ExtraTreesClassifier(n_estimators=400, min_samples_leaf=3, random_state=0, n_jobs=-1)),
    "Gradient boosting": make_pipeline(ordinal, GradientBoostingClassifier(learning_rate=0.05, n_estimators=200, max_depth=3, random_state=0)),
    "HistGradientBoosting": make_pipeline(ordinal, HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                                                                  categorical_features="from_dtype", random_state=0)),
}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
filas = []
for nombre, modelo in candidatos.items():
    r = cross_validate(modelo, X_s, y_s, cv=cv, scoring=["accuracy", "f1_macro"], n_jobs=-1)
    filas.append({"modelo": nombre, "exactitud": r["test_accuracy"].mean(), "F1 macro": r["test_f1_macro"].mean(),
                  "tiempo (s)": r["fit_time"].mean()})
pd.DataFrame(filas).set_index("modelo").sort_values("exactitud", ascending=False).round(3)
```

Los ensambles mejoran notablemente al árbol individual. Observa también que una humilde **regresión logística** es muy competitiva: en este problema, buena parte de la relación es aproximadamente lineal (más superficie → más caro). Los ensambles brillan sobre todo cuando hay **no linealidades e interacciones** complejas.

Ahora la **regresión** del precio. Comparemos con el RMSE de la regresión lineal:

```python
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

y_precio = casas["price"]
kf = KFold(5, shuffle=True, random_state=0)
regresores = {
    "Regresión lineal": make_pipeline(escalado, LinearRegression()),
    "Árbol de regresión": make_pipeline(ordinal, DecisionTreeRegressor(min_samples_leaf=10, random_state=0)),
    "Bosque aleatorio": make_pipeline(ordinal, RandomForestRegressor(n_estimators=400, min_samples_leaf=3, random_state=0, n_jobs=-1)),
    "HistGradientBoosting": make_pipeline(ordinal, HistGradientBoostingRegressor(learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
                                                                                 random_state=0)),
}
for nombre, modelo in regresores.items():
    rmse = -cross_val_score(modelo, X_s, y_precio, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1).mean()
    print(f"{nombre:<22} RMSE (VC 5) = {rmse:,.0f}")
```

Finalmente, una combinación por *stacking* de modelos de naturaleza distinta (uno lineal y dos de árboles), que con frecuencia mejora a cada componente:

```python
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import RidgeCV

apilado = StackingRegressor(
    estimators=[("lineal", regresores["Regresión lineal"]), ("rf", regresores["Bosque aleatorio"]),
                ("hgb", regresores["HistGradientBoosting"])],
    final_estimator=RidgeCV(), cv=5, n_jobs=-1)
rmse = -cross_val_score(apilado, X_s, y_precio, cv=kf, scoring="neg_root_mean_squared_error").mean()
print(f"Stacking               RMSE (VC 5) = {rmse:,.0f}")
```

### ¿Qué ensamble usar?

| Método | Reduce principalmente | Entrenamiento | Ajuste de hiperparámetros | Comentario |
|---|---|---|---|---|
| Votación | varianza | paralelo | poco | Combina modelos ya buenos y distintos |
| Bosque aleatorio | varianza | paralelo | poco (robusto por defecto) | Excelente primer modelo tabular |
| *Extra-Trees* | varianza | paralelo, rápido | poco | Alternativa más rápida al bosque |
| *Gradient boosting* | sesgo | secuencial | importante (`learning_rate`, árboles, profundidad) | Suele ser el más preciso en datos tabulares |
| *Stacking* | ambos | costoso | moderado | Exprime el último punto de desempeño |

## Resumen

* Un ensamble combina varios modelos; funciona si sus errores son poco **correlacionados**. La varianza del promedio es $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$.
* La **votación** combina modelos distintos (dura: votos; suave: probabilidades promedio).
* ***Bagging*** entrena el mismo modelo en muestras *bootstrap*; ≈ 37% de las instancias quedan **fuera de la bolsa** y sirven para evaluar sin un conjunto de validación.
* Los **bosques aleatorios** añaden aleatoriedad en las variables de cada corte; *Extra-Trees* también en los umbrales. Más árboles nunca empeoran el bosque.
* El ***boosting*** entrena secuencialmente: **AdaBoost** repondera instancias; el ***gradient boosting*** ajusta cada árbol a los residuos (gradiente negativo de la pérdida). La tasa de aprendizaje y la parada temprana lo regularizan. `HistGradientBoosting*` es la versión rápida y moderna.
* El ***stacking*** aprende a combinar los modelos con un meta-aprendiz entrenado con predicciones fuera de pliegue.

## Ejercicios

1. Si cinco modelos distintos alcanzan 95% de precisión, ¿es posible combinarlos para obtener mejores resultados? ¿De qué depende?
2. ¿Cuál es la diferencia entre votación dura y suave?
3. ¿Se puede paralelizar el entrenamiento de un ensamble *bagging*? ¿Y de uno *boosting*? ¿Y de un bosque aleatorio? ¿Y de *stacking*?
4. ¿Qué ventaja tiene la evaluación fuera de la bolsa?
5. Si tu ensamble AdaBoost subajusta, ¿qué hiperparámetros ajustarías y cómo?
6. Si tu *gradient boosting* sobreajusta, ¿deberías aumentar o disminuir la tasa de aprendizaje?
7. **Práctica.** Con `load_digits`, entrena un bosque aleatorio, un *Extra-Trees*, un SVM y un `HistGradientBoostingClassifier`. Luego combínalos en un clasificador por votación (prueba dura y suave) y en uno por *stacking*. ¿Superan al mejor modelo individual?
8. **Práctica.** Implementa *gradient boosting* para regresión desde cero (un bucle que ajusta árboles a los residuos con tasa de aprendizaje $\eta$) y compáralo con `GradientBoostingRegressor` en el conjunto de diabetes.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. Sí, si los modelos cometen errores distintos (por ejemplo, porque son de tipos diferentes o se entrenaron con datos distintos). Si todos fallan en las mismas instancias, combinar no ayuda.
2. La dura cuenta votos de clase; la suave promedia las probabilidades, con lo que da más peso a los votos seguros. Requiere que todos los modelos tengan `predict_proba`.
3. *Bagging* y bosques: sí, los predictores son independientes. *Boosting*: no entre predictores (cada uno depende del anterior), aunque sí dentro de cada árbol. *Stacking*: los modelos de una capa sí; las capas, no.
4. Cada predictor se evalúa en instancias que no vio, sin sacrificar datos para un conjunto de validación aparte.
5. Aumentar el número de estimadores, la tasa de aprendizaje o la complejidad del estimador base (p. ej., `max_depth` de 1 a 2 o 3).
6. Disminuirla (y usar parada temprana para elegir el número de árboles).
7. La votación suave y el *stacking* suelen superar ligeramente al mejor modelo individual.
8. `F = y.mean(); for m in range(M): h = DecisionTreeRegressor(max_depth=3).fit(X, y - F); F += eta * h.predict(X)`.
</details>
