# Capítulo 13. Árboles de decisión

Un médico en urgencias decide así: "¿Tiene fiebre? Si sí, ¿tiene más de 65 años? Si sí, ¿su presión es menor que 90?…". Un **árbol de decisión** es exactamente eso: una secuencia de preguntas sencillas sobre las características, organizadas en forma de árbol, que termina en una predicción. Son modelos muy versátiles (clasificación, regresión, salidas múltiples), no requieren escalado, manejan variables de distinta naturaleza y, sobre todo, son **interpretables**: se pueden dibujar y explicar a cualquier persona.

Además, son la pieza fundamental de los **bosques aleatorios** y del ***gradient boosting***, que están entre los algoritmos más poderosos para datos tabulares (capítulo 15).

En este capítulo:

* entrenaremos, visualizaremos e interpretaremos árboles;
* estudiaremos el algoritmo **CART** y las medidas de impureza (**Gini** y **entropía**), implementando la búsqueda del mejor corte desde cero;
* veremos cómo **regularizar** un árbol (profundidad, hojas, poda por complejidad de costo);
* usaremos árboles para **regresión**;
* analizaremos sus debilidades: **inestabilidad** y fronteras ortogonales;
* y calcularemos la **importancia de las variables**.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 13.1 Entrenar y visualizar un árbol

Empecemos con los pingüinos, usando solo dos medidas del pico para poder dibujar las regiones de decisión.

```python
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text

ping = pd.read_csv("data/pinguinos/pinguinos.csv").dropna(subset=["bill_length_mm", "bill_depth_mm"])
X2 = ping[["bill_length_mm", "bill_depth_mm"]]
y = ping["species"]

arbol = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X2, y)

plt.figure(figsize=(12, 6))
plot_tree(arbol, feature_names=X2.columns, class_names=arbol.classes_, filled=True, rounded=True, fontsize=10)
plt.show()
```

Cómo leer el árbol:

* Cada **nodo interno** hace una pregunta del tipo "¿$x_j\le t$?". Si la respuesta es sí, se va a la izquierda; si no, a la derecha.
* `samples` es el número de instancias de entrenamiento que llegan al nodo; `value`, cuántas hay de cada clase; `class`, la clase mayoritaria.
* `gini` es la **impureza** del nodo: 0 si todas sus instancias son de la misma clase.
* Las **hojas** (nodos sin hijos) dan la predicción.

El mismo árbol en forma de texto, útil para documentar o copiar a otro sistema:

```python
print(export_text(arbol, feature_names=list(X2.columns)))
```

### Regiones de decisión

Cada pregunta corta el espacio con una recta **paralela a un eje**. Un árbol de profundidad $d$ divide el plano en a lo más $2^d$ rectángulos, cada uno con una predicción constante.

```python
from sklearn.inspection import DecisionBoundaryDisplay

fig, ejes = plt.subplots(1, 3, figsize=(17, 4.5))
for eje, prof in zip(ejes, [1, 2, None]):
    m = DecisionTreeClassifier(max_depth=prof, random_state=42).fit(X2, y)
    DecisionBoundaryDisplay.from_estimator(m, X2, response_method="predict", alpha=0.3, cmap="viridis", ax=eje,
                                           grid_resolution=400)
    for especie, color in zip(m.classes_, ["C0", "C1", "C2"]):
        s = X2[y == especie]
        eje.scatter(s.iloc[:, 0], s.iloc[:, 1], s=12, edgecolor="k", label=especie)
    eje.set_title(f"max_depth = {prof}  (hojas: {m.get_n_leaves()}, exactitud ent.: {m.score(X2, y):.3f})")
ejes[0].legend(); plt.tight_layout(); plt.show()
```

Sin límite de profundidad (derecha), el árbol sigue cortando hasta que **cada hoja es pura**: memoriza los datos, incluidos los pingüinos "raros", con regiones diminutas y poco creíbles. Es el sobreajuste en su forma más visible.

### Probabilidades

Un árbol estima la probabilidad de cada clase como la **proporción** de instancias de entrenamiento de esa clase en la hoja a la que llega la instancia:

```python
nuevo = pd.DataFrame([[45.0, 16.0]], columns=X2.columns)
print("Clases:", arbol.classes_)
print("Probabilidades:", arbol.predict_proba(nuevo).round(3))
print("Hoja a la que llega:", arbol.apply(nuevo))
```

Todas las instancias que caen en la misma hoja reciben **las mismas** probabilidades, así que estas son "escalonadas" y suelen estar mal calibradas.

## 13.2 El algoritmo CART

scikit-learn usa el algoritmo **CART** (*Classification And Regression Tree*), que construye **árboles binarios** de forma **voraz** (*greedy*):

1. En el nodo actual, para cada característica $j$ y cada umbral $t$ posible, divide las instancias en $\{x_j\le t\}$ (izquierda) y $\{x_j>t\}$ (derecha).
2. Elige el par $(j,t)$ que minimiza la **impureza ponderada** de los hijos:
$$J(j,t) = \frac{n_{\text{izq}}}{n}G_{\text{izq}} + \frac{n_{\text{der}}}{n}G_{\text{der}}.$$
3. Repite recursivamente en cada hijo, hasta alcanzar un criterio de parada (profundidad máxima, nodo puro, pocas instancias…).

"Voraz" significa que en cada paso elige el mejor corte **inmediato**, sin considerar si un corte peor ahora permitiría mejores cortes después. Encontrar el árbol **óptimo** es un problema NP-completo, así que nos conformamos con una solución razonablemente buena.

### Medidas de impureza

Sea $p_k$ la proporción de instancias de la clase $k$ en un nodo.

* **Impureza de Gini**: $G = 1-\sum_k p_k^2$. Es la probabilidad de clasificar mal una instancia elegida al azar si la etiquetamos al azar según las proporciones del nodo.
* **Entropía**: $H = -\sum_k p_k\log_2p_k$ (con $0\log0 = 0$). Mide la incertidumbre, en bits. La reducción de entropía al dividir se llama **ganancia de información**.

Ambas valen 0 en un nodo puro y son máximas cuando las clases están igualmente repartidas.

```python
p = np.linspace(0.001, 0.999, 300)
gini = 1 - p**2 - (1 - p) ** 2
entropia = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
error = 1 - np.maximum(p, 1 - p)
plt.plot(p, gini, label="Gini"); plt.plot(p, entropia / 2, label="Entropía (escalada ×½)")
plt.plot(p, error, label="Tasa de error de clasificación")
plt.xlabel("Proporción de la clase positiva en el nodo"); plt.ylabel("Impureza"); plt.legend()
plt.title("Medidas de impureza para dos clases"); plt.show()
```

En la práctica casi siempre producen árboles muy parecidos. Gini es un poco más rápida de calcular (no tiene logaritmos) y es la opción por defecto; la entropía tiende a producir árboles ligeramente más equilibrados.

> **¿Por qué no usar directamente la tasa de error?** Porque no es **estrictamente cóncava**: muchos cortes útiles no reducen el error inmediato (la clase mayoritaria sigue siendo la misma en ambos hijos) y el algoritmo voraz se quedaría atascado. Gini y la entropía sí premian cortes que vuelven los nodos "más puros" aunque no cambien la predicción.

### El mejor corte, desde cero

Implementemos el paso 2 de CART y comprobemos que coincide con scikit-learn:

```python
def gini_de(y):
    _, cuentas = np.unique(y, return_counts=True)
    p = cuentas / cuentas.sum()
    return 1 - np.sum(p**2)

def mejor_corte(X, y):
    X, y = np.asarray(X), np.asarray(y)
    n, mejor = len(y), (None, None, np.inf)
    for j in range(X.shape[1]):
        valores = np.unique(X[:, j])
        umbrales = (valores[:-1] + valores[1:]) / 2          # puntos medios entre valores consecutivos
        for t in umbrales:
            izq = X[:, j] <= t
            J = izq.sum() / n * gini_de(y[izq]) + (~izq).sum() / n * gini_de(y[~izq])
            if J < mejor[2]:
                mejor = (j, t, J)
    return mejor

j, t, J = mejor_corte(X2, y)
print(f"Desde cero:   corte en '{X2.columns[j]}' <= {t:.3f}, impureza ponderada = {J:.4f}")
raiz = arbol.tree_
print(f"scikit-learn: corte en '{X2.columns[raiz.feature[0]]}' <= {raiz.threshold[0]:.3f}")
```

### Complejidad computacional

Para encontrar el mejor corte en un nodo con $n$ instancias y $m$ características, se ordenan los valores de cada característica: $O(m\,n\log n)$. Sumando sobre todos los niveles, entrenar cuesta del orden de $O(m\,n\log^2 n)$ en un árbol equilibrado. **Predecir** es muy rápido: solo hay que recorrer un camino de la raíz a una hoja, $O(\log n)$ preguntas en un árbol equilibrado, independientemente del número de características.

## 13.3 Regularización

Un árbol es un **modelo no paramétrico**: el número de "parámetros" (cortes) no está fijo de antemano, sino que crece con los datos. Sin restricciones, se adapta a todo, ruido incluido. Los hiperparámetros principales de regularización son:

| Hiperparámetro | Efecto |
|---|---|
| `max_depth` | Profundidad máxima del árbol |
| `min_samples_split` | Mínimo de instancias para poder dividir un nodo |
| `min_samples_leaf` | Mínimo de instancias en cada hoja |
| `max_leaf_nodes` | Número máximo de hojas (crece primero los mejores cortes) |
| `min_impurity_decrease` | Solo divide si la impureza baja al menos esta cantidad |
| `max_features` | Características a evaluar en cada corte (aleatoriza el árbol) |
| `ccp_alpha` | Poda por complejidad de costo (ver abajo) |

Aumentar los `min_*` o reducir los `max_*` (salvo `max_features`) **regulariza** el modelo.

```python
from sklearn.datasets import make_moons

X_lunas, y_lunas = make_moons(n_samples=300, noise=0.25, random_state=53)
X_prueba_l, y_prueba_l = make_moons(n_samples=2000, noise=0.25, random_state=43)

fig, ejes = plt.subplots(1, 2, figsize=(13, 4.5))
for eje, params in zip(ejes, [{}, {"min_samples_leaf": 5}]):
    m = DecisionTreeClassifier(random_state=42, **params).fit(X_lunas, y_lunas)
    DecisionBoundaryDisplay.from_estimator(m, X_lunas, response_method="predict", cmap="RdBu_r", alpha=0.35, ax=eje)
    eje.scatter(X_lunas[:, 0], X_lunas[:, 1], c=y_lunas, cmap="RdBu_r", edgecolor="k", s=14)
    eje.set_title(f"{params or 'sin restricciones'}: prueba = {m.score(X_prueba_l, y_prueba_l):.3f}")
plt.tight_layout(); plt.show()
```

### Poda por complejidad de costo

Otra estrategia es dejar crecer el árbol por completo y luego **podarlo**. La poda de complejidad de costo (*minimal cost-complexity pruning*, la de CART original) busca el subárbol $T$ que minimiza

$$R_\alpha(T) = R(T) + \alpha\,|T|,$$

donde $R(T)$ es la impureza total de las hojas y $|T|$ el número de hojas. Es la misma idea que Ridge o Lasso: un término de ajuste más una penalización por complejidad. Al crecer $\alpha$, se podan primero las ramas que menos aportan. scikit-learn calcula la secuencia completa de valores de $\alpha$ donde el árbol cambia:

```python
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.datasets import load_breast_cancer

Xc, yc = load_breast_cancer(return_X_y=True, as_frame=True)
Xc_ent, Xc_pru, yc_ent, yc_pru = train_test_split(Xc, yc, test_size=0.3, stratify=yc, random_state=0)

ruta = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(Xc_ent, yc_ent)
alphas = ruta.ccp_alphas[:-1]           # el último deja solo la raíz
arboles = [DecisionTreeClassifier(random_state=0, ccp_alpha=a).fit(Xc_ent, yc_ent) for a in alphas]
vc = [cross_val_score(DecisionTreeClassifier(random_state=0, ccp_alpha=a), Xc_ent, yc_ent, cv=10).mean() for a in alphas]

fig, ejes = plt.subplots(1, 2, figsize=(14, 4.2))
ejes[0].plot(alphas, [a.get_n_leaves() for a in arboles], "o-", ms=3)
ejes[0].set_xlabel("ccp_alpha"); ejes[0].set_ylabel("Número de hojas")
ejes[1].plot(alphas, [a.score(Xc_ent, yc_ent) for a in arboles], "o-", ms=3, label="entrenamiento")
ejes[1].plot(alphas, vc, "o-", ms=3, label="validación cruzada")
ejes[1].plot(alphas, [a.score(Xc_pru, yc_pru) for a in arboles], "o-", ms=3, label="prueba")
ejes[1].set_xlabel("ccp_alpha"); ejes[1].set_ylabel("Exactitud"); ejes[1].legend()
plt.tight_layout(); plt.show()

mejor_alpha = alphas[int(np.argmax(vc))]
podado = DecisionTreeClassifier(random_state=0, ccp_alpha=mejor_alpha).fit(Xc_ent, yc_ent)
completo = arboles[0]
print(f"Árbol completo: {completo.get_n_leaves()} hojas, exactitud de prueba {completo.score(Xc_pru, yc_pru):.3f}")
print(f"Árbol podado (α = {mejor_alpha:.4f}): {podado.get_n_leaves()} hojas, exactitud de prueba {podado.score(Xc_pru, yc_pru):.3f}")
```

El árbol podado es mucho más pequeño —y por lo tanto más fácil de interpretar— con un desempeño en prueba similar o mejor.

## 13.4 Árboles de regresión

Para regresión, cada hoja predice el **promedio** de los valores de sus instancias, y CART elige los cortes que minimizan el **MSE ponderado** de los hijos:

$$J(j,t) = \frac{n_{\text{izq}}}{n}\text{MSE}_{\text{izq}} + \frac{n_{\text{der}}}{n}\text{MSE}_{\text{der}},\qquad \text{MSE}_{\text{nodo}} = \frac{1}{n_{\text{nodo}}}\sum_{i\in\text{nodo}}(y_i-\bar y_{\text{nodo}})^2.$$

El resultado es una función **escalonada**.

```python
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(42)
x = np.sort(rng.uniform(-1, 1, 200)).reshape(-1, 1)
y_cuad = x.ravel() ** 2 + 0.05 * rng.normal(size=200)
malla = np.linspace(-1, 1, 500).reshape(-1, 1)

fig, ejes = plt.subplots(1, 3, figsize=(17, 4), sharey=True)
for eje, params in zip(ejes, [{"max_depth": 2}, {"max_depth": 4}, {}]):
    m = DecisionTreeRegressor(random_state=42, **params).fit(x, y_cuad)
    eje.scatter(x, y_cuad, s=8, color="gray"); eje.plot(malla, m.predict(malla), "C3", lw=2)
    eje.set_title(f"{params or 'sin restricciones'} ({m.get_n_leaves()} hojas)")
plt.tight_layout(); plt.show()
```

Una limitación importante: un árbol de regresión **no puede extrapolar**. Fuera del rango de entrenamiento, predice el valor de la hoja del extremo, una constante.

```python
x_ext = np.linspace(-2, 2, 500).reshape(-1, 1)
m = DecisionTreeRegressor(max_depth=4).fit(x, y_cuad)
plt.scatter(x, y_cuad, s=8, color="gray"); plt.plot(x_ext, x_ext**2, "g--", label="función real")
plt.plot(x_ext, m.predict(x_ext), "C3", label="árbol"); plt.axvspan(-2, -1, alpha=0.1); plt.axvspan(1, 2, alpha=0.1)
plt.legend(); plt.title("Fuera del rango de entrenamiento (zonas sombreadas), el árbol es constante"); plt.show()
```

## 13.5 Debilidades: ejes e inestabilidad

### Fronteras ortogonales

Como todos los cortes son perpendiculares a un eje, una frontera **diagonal** se aproxima con una escalera. Si rotamos los datos 45°, un problema trivial se vuelve difícil:

```python
X_cuad = rng.uniform(-1, 1, (300, 2))
y_cuad2 = (X_cuad[:, 0] > 0).astype(int)
R = np.array([[np.cos(np.pi / 4), -np.sin(np.pi / 4)], [np.sin(np.pi / 4), np.cos(np.pi / 4)]])
X_rot = X_cuad @ R

fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
for eje, XX, titulo in [(ejes[0], X_cuad, "Datos originales"), (ejes[1], X_rot, "Datos rotados 45°")]:
    m = DecisionTreeClassifier(random_state=42).fit(XX, y_cuad2)
    DecisionBoundaryDisplay.from_estimator(m, XX, response_method="predict", cmap="RdBu_r", alpha=0.35, ax=eje)
    eje.scatter(XX[:, 0], XX[:, 1], c=y_cuad2, cmap="RdBu_r", edgecolor="k", s=12)
    eje.set_title(f"{titulo}: {m.get_n_leaves()} hojas")
plt.tight_layout(); plt.show()
```

Un remedio es aplicar **PCA** antes del árbol (rotar los datos hacia sus direcciones principales), aunque no siempre la orientación útil coincide con la de máxima varianza.

### Alta varianza

Pequeños cambios en los datos pueden producir árboles **muy diferentes**: si cambia el primer corte, cambia todo lo de abajo. Entrenemos el mismo árbol con distintas muestras *bootstrap* de los pingüinos:

```python
fig, ejes = plt.subplots(1, 4, figsize=(18, 4))
for eje, semilla in zip(ejes, range(4)):
    muestra = ping.sample(frac=1, replace=True, random_state=semilla)
    m = DecisionTreeClassifier(max_depth=3, random_state=0).fit(muestra[X2.columns], muestra["species"])
    DecisionBoundaryDisplay.from_estimator(m, X2, response_method="predict", alpha=0.35, cmap="viridis", ax=eje)
    eje.scatter(X2.iloc[:, 0], X2.iloc[:, 1], c=y.astype("category").cat.codes, s=6, cmap="viridis")
    eje.set_title(f"Muestra bootstrap {semilla}")
plt.tight_layout(); plt.show()
```

Las fronteras cambian notablemente de una muestra a otra. Esta inestabilidad es el talón de Aquiles de los árboles… y a la vez la clave de los **bosques aleatorios**: promediar muchos árboles distintos reduce drásticamente la varianza (capítulo 15).

## 13.6 Importancia de las variables

Un árbol calcula la **importancia de cada variable** como la reducción total de impureza que producen sus cortes, ponderada por el número de instancias que llegan a cada nodo y normalizada para sumar 1 (*mean decrease in impurity*, MDI).

```python
from sklearn.inspection import permutation_importance

importancias = pd.Series(podado.feature_importances_, index=Xc.columns).sort_values(ascending=False)
perm = permutation_importance(podado, Xc_pru, yc_pru, n_repeats=30, random_state=0)
importancia_perm = pd.Series(perm.importances_mean, index=Xc.columns)

tabla = pd.DataFrame({"MDI": importancias, "permutación (prueba)": importancia_perm}).loc[importancias.index]
tabla[tabla["MDI"] > 0].round(3)
```

La **importancia por permutación** mide cuánto empeora el modelo en datos de prueba al **barajar** aleatoriamente una variable (rompiendo su relación con el objetivo). Es más confiable que MDI, que se calcula con los datos de entrenamiento y favorece a las variables con muchos valores distintos. Ambas comparten una limitación: si dos variables están muy correlacionadas, se "reparten" la importancia (y el árbol puede usar solo una de ellas).

## 13.7 Ejemplo completo: precio de las casas por categoría

El archivo `saratoga_classes.csv` contiene las casas de Saratoga. Convirtamos el precio en tres categorías (económica, media, cara) y busquemos un árbol interpretable que las prediga. Los árboles **no necesitan escalado** y, desde la versión 1.3 de scikit-learn, admiten **valores faltantes** de forma nativa; las variables categóricas sí deben codificarse.

```python
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report

casas = pd.read_csv("data/Saratoga/saratoga_classes.csv", encoding="utf-8-sig")
casas["categoria"] = pd.qcut(casas["price"], 3, labels=["económica", "media", "cara"])
X_c = casas.drop(columns=["price", "categoria"]); y_c = casas["categoria"]
X_ent, X_pru, y_ent, y_pru = train_test_split(X_c, y_c, test_size=0.25, stratify=y_c, random_state=0)

prep = make_column_transformer(
    (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), make_column_selector(dtype_exclude="number")),
    remainder="passthrough", verbose_feature_names_out=False)
pipe = make_pipeline(prep, DecisionTreeClassifier(random_state=0))
malla = {"decisiontreeclassifier__max_depth": [2, 3, 4, 5, 6, 8, None],
         "decisiontreeclassifier__min_samples_leaf": [1, 5, 10, 20, 40],
         "decisiontreeclassifier__criterion": ["gini", "entropy"]}
gs = GridSearchCV(pipe, malla, cv=5).fit(X_ent, y_ent)
print("Mejores hiperparámetros:", gs.best_params_)
print(f"Exactitud VC: {gs.best_score_:.3f}\n")
print(classification_report(y_pru, gs.predict(X_pru), digits=3))
```

```python
mejor_arbol = gs.best_estimator_[-1]
nombres = gs.best_estimator_[0].get_feature_names_out()
plt.figure(figsize=(20, 8))
plot_tree(mejor_arbol, feature_names=nombres, class_names=mejor_arbol.classes_, filled=True, rounded=True,
          max_depth=3, fontsize=8, impurity=False, proportion=True)
plt.title("Primeros niveles del árbol elegido"); plt.show()
pd.Series(mejor_arbol.feature_importances_, index=nombres).sort_values(ascending=False).head(6).round(3)
```

La superficie habitable (`livingArea`) y el valor del terreno (`landValue`) dominan las primeras preguntas: el árbol ha descubierto por sí solo lo que ya sabíamos del capítulo 2, y lo expresa en reglas que cualquier agente inmobiliario entendería. Observa también que la categoría **media** es la más difícil (F1 ≈ 0.54): queda "emparedada" entre las otras dos, y las casas cercanas a los cortes de precio se confunden fácilmente. Un único árbol de profundidad 4 alcanza ≈ 65% de exactitud; en el capítulo 15 veremos cuánto mejora un ensamble de árboles.

### Ventajas y desventajas

| Ventajas | Desventajas |
|---|---|
| Interpretables ("caja blanca"); se pueden dibujar | Alta varianza: inestables ante pequeños cambios en los datos |
| No requieren escalado ni centrar los datos | Fronteras ortogonales a los ejes |
| Capturan no linealidades e interacciones automáticamente | Sobreajustan fácilmente sin regularización |
| Predicción muy rápida | No extrapolan (en regresión) |
| Manejan clasificación multiclase y salidas múltiples | Probabilidades escalonadas, mal calibradas |
| Admiten valores faltantes (scikit-learn ≥ 1.3) | La búsqueda voraz no garantiza el árbol óptimo |

## Resumen

* Un árbol de decisión hace preguntas binarias "¿$x_j\le t$?" y predice con la clase mayoritaria (o el promedio) de la hoja.
* **CART** elige de forma voraz el corte que minimiza la impureza ponderada de los hijos: **Gini** o **entropía** en clasificación, **MSE** en regresión.
* Sin restricciones, los árboles sobreajustan. Se regularizan con `max_depth`, `min_samples_leaf`, `max_leaf_nodes` o con **poda por complejidad de costo** (`ccp_alpha`).
* Los árboles de regresión producen funciones escalonadas y **no extrapolan**.
* Son sensibles a la **rotación** de los datos y muy **inestables**; esta debilidad se convierte en virtud en los ensambles.
* La importancia MDI es rápida pero sesgada; la importancia **por permutación** en datos de prueba es más confiable.

## Ejercicios

1. ¿Cuál es la profundidad aproximada de un árbol entrenado sin restricciones con un millón de instancias (suponiéndolo equilibrado)?
2. Calcula la impureza de Gini y la entropía de un nodo con 30 instancias de la clase A, 10 de B y 0 de C.
3. ¿La impureza de Gini de un nodo hijo es siempre menor que la de su padre? ¿Y la impureza **ponderada** de los dos hijos?
4. Si un árbol sobreajusta, ¿conviene aumentar o disminuir `max_depth`? ¿Y `min_samples_leaf`?
5. ¿Por qué no es necesario escalar las variables para un árbol?
6. **Práctica.** Entrena un árbol de regresión para `data/diabetes/diabetes.csv` (objetivo `target`) y ajusta `max_depth` y `min_samples_leaf` por validación cruzada. Compara su RMSE con la regresión lineal.
7. **Práctica.** Genera `make_moons(n_samples=10_000, noise=0.4)`, divide en entrenamiento y prueba, y busca los mejores hiperparámetros de un árbol (prueba `max_leaf_nodes`). Deberías alcanzar entre 85% y 87% de exactitud.
8. **Práctica (un mini bosque).** Continuando el ejercicio anterior: genera 1 000 subconjuntos de 100 instancias del conjunto de entrenamiento, entrena un árbol en cada uno con los mejores hiperparámetros y, para cada instancia de prueba, predice por **votación mayoritaria** de los 1 000 árboles. ¿Mejora la exactitud? (Acabas de construir un bosque aleatorio rudimentario).

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. $\log_2(10^6)\approx20$ niveles (en la práctica, algo más, porque los árboles no quedan perfectamente equilibrados).
2. $p = (0.75, 0.25, 0)$. Gini: $1-0.5625-0.0625 = 0.375$. Entropía: $-0.75\log_20.75-0.25\log_20.25\approx0.811$ bits.
3. No siempre: un hijo puede ser más impuro que el padre si el otro hijo es mucho más puro. La impureza ponderada de los hijos, en cambio, nunca es mayor que la del padre (por la concavidad de Gini y de la entropía).
4. Disminuir `max_depth` y aumentar `min_samples_leaf`.
5. Porque cada corte compara una sola variable con un umbral; cualquier transformación monótona (como escalar) cambia el umbral pero no el orden de los valores, así que produce exactamente los mismos cortes.
6. Usa `GridSearchCV(DecisionTreeRegressor(), ..., scoring="neg_root_mean_squared_error")`.
7. Con `max_leaf_nodes` alrededor de 17 y `min_samples_split` pequeño.
8. Usa `ShuffleSplit(n_splits=1000, train_size=100)` para generar los subconjuntos y `scipy.stats.mode` para la votación; la exactitud suele subir entre 0.5 y 1.5 puntos porcentuales.
</details>
