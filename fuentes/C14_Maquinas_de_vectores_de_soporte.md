# Capítulo 14. Máquinas de vectores de soporte

Las **máquinas de vectores de soporte** (*Support Vector Machines*, SVM) fueron, durante los años noventa y dos mil, el algoritmo estrella del aprendizaje automático. Siguen siendo una herramienta excelente para conjuntos de datos pequeños o medianos y complejos: clasificación lineal y no lineal, regresión e incluso detección de anomalías. Su belleza está en combinar una idea geométrica muy simple —**separar las clases con el margen más ancho posible**— con un truco matemático elegante —**el truco del kernel**— que permite trazar fronteras no lineales sin calcular explícitamente nuevas características.

En este capítulo:

* entenderemos la **clasificación de margen máximo** y qué son los **vectores de soporte**;
* pasaremos del margen duro al **margen suave** y al hiperparámetro `C`;
* formularemos el problema de optimización (**primal**, **pérdida bisagra** y **dual**);
* usaremos **kernels** polinomiales y gaussianos (RBF) para fronteras no lineales;
* aplicaremos SVM a **regresión**;
* y resolveremos un problema de **disparos de cañón** donde los modelos lineales fracasan.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

Usaremos una función auxiliar para dibujar la frontera de decisión, los márgenes y los vectores de soporte de un SVM entrenado en 2D:

```python
def dibuja_svm(modelo, X, y, eje=None, titulo=""):
    eje = eje or plt.gca()
    x0, x1 = np.meshgrid(np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 300),
                         np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 300))
    f = modelo.decision_function(np.c_[x0.ravel(), x1.ravel()]).reshape(x0.shape)
    eje.contourf(x0, x1, f > 0, alpha=0.15, cmap="RdBu_r")
    eje.contour(x0, x1, f, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"], linewidths=[1, 2, 1])
    eje.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu_r", edgecolor="k", s=20, zorder=3)
    svc = modelo[-1] if hasattr(modelo, "steps") else modelo
    if hasattr(svc, "support_") and not hasattr(modelo, "steps"):
        sv = svc.support_vectors_
        eje.scatter(sv[:, 0], sv[:, 1], s=140, facecolor="none", edgecolor="gold", linewidth=2, zorder=4)
    eje.set_title(titulo)
```

## 14.1 Clasificación de margen máximo

Considera dos clases linealmente separables. Existen **infinitas** rectas que las separan. ¿Cuál elegir? Muchas pasan peligrosamente cerca de algún punto y probablemente clasificarán mal instancias nuevas.

La idea de un SVM es elegir la recta (hiperplano, en general) que esté **lo más lejos posible** de las instancias más cercanas de cada clase: la que deja la **calle más ancha** entre las dos clases. A esto se le llama **clasificación de margen máximo** (*large margin classification*).

```python
from sklearn.svm import SVC, LinearSVC

iris = pd.read_csv("data/iris_dataset.csv")
iris2 = iris[iris["Class"].isin(["Iris-setosa", "Iris-versicolor"])]
X_iris = iris2[["PetalLength", "PetalWidth"]].to_numpy()
y_iris = (iris2["Class"] == "Iris-versicolor").astype(int).to_numpy()

svm_duro = SVC(kernel="linear", C=1e6).fit(X_iris, y_iris)

fig, ejes = plt.subplots(1, 2, figsize=(14, 4.5))
xs = np.linspace(0.5, 5.5, 100)
ejes[0].scatter(X_iris[:, 0], X_iris[:, 1], c=y_iris, cmap="RdBu_r", edgecolor="k", s=20)
for m, b in [(-1.2, 3.1), (-0.3, 1.3), (-3.0, 7.5)]:
    ejes[0].plot(xs, m * xs + b, lw=1.5)
ejes[0].set_ylim(-0.2, 2); ejes[0].set_title("Muchas rectas separan las clases…")
dibuja_svm(svm_duro, X_iris, y_iris, ejes[1], "…el SVM elige la de margen máximo")
ejes[1].set_ylim(-0.2, 2); plt.tight_layout(); plt.show()
print("Vectores de soporte:\n", svm_duro.support_vectors_)
```

Las instancias marcadas en dorado son los **vectores de soporte**: las que tocan el borde de la calle. Son las únicas que importan: agregar más instancias "fuera de la calle" no cambia en absoluto la frontera. La solución está "soportada" por esos pocos puntos, de ahí el nombre.

### Sensibilidad a la escala

Como el SVM busca la calle más ancha medida con la distancia euclidiana, si una variable tiene una escala mucho mayor, la calle se "aplana" en esa dirección. **Siempre hay que escalar** las variables antes de un SVM.

```python
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

Xs = np.array([[1, 50], [5, 20], [3, 80], [5, 60]], dtype=float)
ys = np.array([0, 0, 1, 1])
fig, ejes = plt.subplots(1, 2, figsize=(13, 4))
dibuja_svm(SVC(kernel="linear", C=100).fit(Xs, ys), Xs, ys, ejes[0], "Sin escalar")
esc = StandardScaler().fit(Xs)
dibuja_svm(SVC(kernel="linear", C=100).fit(esc.transform(Xs), ys), esc.transform(Xs), ys, ejes[1], "Escalado")
plt.tight_layout(); plt.show()
```

## 14.2 Margen suave

Exigir que **todas** las instancias queden fuera de la calle y del lado correcto (**margen duro**) tiene dos problemas: solo funciona si los datos son linealmente separables, y es muy sensible a los atípicos. Un solo punto raro puede estrechar drásticamente la calle.

La solución es el **margen suave** (*soft margin*): permitimos que algunas instancias **violen el margen** (queden dentro de la calle o incluso del lado equivocado), pagando una penalización. El hiperparámetro `C` regula el compromiso:

* **`C` grande**: violar el margen es muy caro → calle estrecha, pocas violaciones, riesgo de sobreajuste.
* **`C` pequeño**: violar el margen es barato → calle ancha, más violaciones, modelo más regularizado.

```python
X_vc = iris[["PetalLength", "PetalWidth"]].to_numpy()
y_vc = (iris["Class"] == "Iris-virginica").astype(int).to_numpy()

fig, ejes = plt.subplots(1, 2, figsize=(14, 4.5))
for eje, C in zip(ejes, [0.05, 100]):
    m = SVC(kernel="linear", C=C).fit(X_vc, y_vc)
    dibuja_svm(m, X_vc, y_vc, eje, f"C = {C}: {len(m.support_)} vectores de soporte, exactitud {m.score(X_vc, y_vc):.3f}")
plt.tight_layout(); plt.show()
```

Con `C` pequeño, la calle es ancha y muchas instancias son vectores de soporte (todas las que están dentro de la calle o en su borde). Con `C` grande, la calle se estrecha para clasificar bien casi todo. Si un SVM sobreajusta, **reduce `C`**.

## 14.3 Las matemáticas del SVM lineal

### La función de decisión

Un SVM lineal predice con el signo de la **función de decisión**:

$$f(\mathbf{x}) = \mathbf{w}^T\mathbf{x} + b,\qquad \hat y = \begin{cases}1 & f(\mathbf{x})\ge0\\0 & f(\mathbf{x})<0\end{cases}$$

La frontera es el hiperplano $f(\mathbf{x})=0$, y los bordes de la calle son $f(\mathbf{x}) = \pm1$. La distancia de un punto $\mathbf{x}$ al hiperplano es $|f(\mathbf{x})|/\|\mathbf{w}\|$, así que el **ancho de la calle** es

$$\text{margen} = \frac{2}{\|\mathbf{w}\|}.$$

¡Para ensanchar la calle hay que **hacer pequeño** $\|\mathbf{w}\|$!

### El problema primal

Codifiquemos las clases como $t_i = -1$ (negativa) y $t_i = +1$ (positiva). El **SVM de margen duro** resuelve:

$$\min_{\mathbf{w},b}\ \frac12\|\mathbf{w}\|^2\quad\text{sujeto a}\quad t_i(\mathbf{w}^T\mathbf{x}_i+b)\ge1,\ \ i=1,\dots,n.$$

(Minimizamos $\frac12\|\mathbf{w}\|^2$ en lugar de $\|\mathbf{w}\|$ porque es diferenciable y da el mismo óptimo). Las restricciones dicen: cada instancia está del lado correcto y fuera de la calle.

Para el **margen suave**, introducimos **variables de holgura** $\zeta_i\ge0$ que miden cuánto viola cada instancia el margen:

$$\min_{\mathbf{w},b,\boldsymbol\zeta}\ \frac12\|\mathbf{w}\|^2 + C\sum_{i=1}^n\zeta_i\quad\text{sujeto a}\quad t_i(\mathbf{w}^T\mathbf{x}_i+b)\ge1-\zeta_i,\ \ \zeta_i\ge0.$$

Es un problema de **programación cuadrática** (objetivo cuadrático convexo, restricciones lineales), con solución única.

### La pérdida bisagra

En el óptimo, cada holgura vale $\zeta_i = \max(0,\ 1-t_if(\mathbf{x}_i))$. Sustituyendo, el problema se vuelve uno **sin restricciones**:

$$J(\mathbf{w},b) = \frac12\|\mathbf{w}\|^2 + C\sum_{i=1}^n\max\big(0,\ 1-t_i(\mathbf{w}^T\mathbf{x}_i+b)\big).$$

La función $\max(0, 1-z)$ es la **pérdida bisagra** (*hinge loss*): vale 0 si la instancia está bien clasificada y fuera de la calle ($z\ge1$), y crece linealmente si no. Comparada con la entropía cruzada de la regresión logística, es muy parecida, salvo que es **exactamente cero** para las instancias "fáciles": por eso solo los vectores de soporte influyen en la solución.

```python
z = np.linspace(-3, 4, 400)
plt.plot(z, np.maximum(0, 1 - z), lw=2, label="bisagra (SVM): max(0, 1 − z)")
plt.plot(z, np.log2(1 + np.exp(-z)), lw=2, label="logística: log₂(1 + e^(−z))")
plt.plot(z, (z < 0).astype(float), lw=2, label="0-1 (error de clasificación)")
plt.xlabel("z = t · f(x)   (margen con signo)"); plt.ylabel("Pérdida"); plt.ylim(-0.2, 4); plt.legend()
plt.title("Funciones de pérdida para clasificación"); plt.show()
```

Esta forma sin restricciones permite entrenar un SVM lineal con **descenso de gradiente** (técnicamente, subgradiente, porque la bisagra no es derivable en $z=1$). Es lo que hace `SGDClassifier(loss="hinge")`, útil con conjuntos enormes que no caben en memoria.

### El problema dual (idea)

Usando multiplicadores de Lagrange $\alpha_i\ge0$ para las restricciones, el problema primal tiene un problema **dual** equivalente:

$$\max_{\boldsymbol\alpha}\ \sum_{i=1}^n\alpha_i - \frac12\sum_{i=1}^n\sum_{j=1}^n\alpha_i\alpha_jt_it_j\,\mathbf{x}_i^T\mathbf{x}_j\quad\text{s.a.}\quad 0\le\alpha_i\le C,\ \ \sum_i\alpha_it_i = 0.$$

A partir de su solución, $\mathbf{w} = \sum_i\alpha_it_i\mathbf{x}_i$. Dos observaciones cruciales:

1. Solo las instancias con $\alpha_i>0$ contribuyen a $\mathbf{w}$: son precisamente los **vectores de soporte**.
2. Los datos aparecen **únicamente a través de productos punto** $\mathbf{x}_i^T\mathbf{x}_j$. Esto abre la puerta al truco del kernel.

Comprobemos que $\mathbf{w}$ se reconstruye con los vectores de soporte (scikit-learn guarda $\alpha_it_i$ en `dual_coef_`):

```python
m = SVC(kernel="linear", C=1).fit(X_vc, y_vc)
w_desde_dual = m.dual_coef_ @ m.support_vectors_
print("w (coef_):            ", m.coef_.round(4))
print("w = Σ αᵢ tᵢ xᵢ (dual):", w_desde_dual.round(4))
print(f"Ancho del margen: 2/||w|| = {2 / np.linalg.norm(m.coef_):.3f}")
```

## 14.4 Clasificación no lineal y el truco del kernel

### Agregar características

Muchos problemas no son linealmente separables. Como en la regresión polinomial, podemos añadir características: un conjunto 1D que no se puede separar con un umbral se vuelve separable en 2D si añadimos $x^2$.

```python
x1 = np.linspace(-4, 4, 9)
y1 = (np.abs(x1) < 2.5).astype(int)
fig, ejes = plt.subplots(1, 2, figsize=(12, 3.5))
ejes[0].scatter(x1, np.zeros_like(x1), c=y1, cmap="RdBu_r", s=80, edgecolor="k")
ejes[0].set_title("1D: no separable con un umbral"); ejes[0].set_yticks([])
ejes[1].scatter(x1, x1**2, c=y1, cmap="RdBu_r", s=80, edgecolor="k"); ejes[1].axhline(7.5, color="k", ls="--")
ejes[1].set_title("Agregando x²: separable con una recta"); ejes[1].set_xlabel("x"); ejes[1].set_ylabel("x²")
plt.tight_layout(); plt.show()
```

```python
from sklearn.datasets import make_moons
from sklearn.preprocessing import PolynomialFeatures

X_lunas, y_lunas = make_moons(n_samples=200, noise=0.15, random_state=42)
svm_poli = make_pipeline(PolynomialFeatures(degree=3), StandardScaler(),
                         LinearSVC(C=10, max_iter=50_000, random_state=42)).fit(X_lunas, y_lunas)
dibuja_svm(svm_poli, X_lunas, y_lunas, titulo="SVM lineal sobre características polinomiales de grado 3"); plt.show()
```

El problema: con muchas variables y grado alto, el número de características explota (con 100 variables y grado 3 son más de 176 000).

### El truco del kernel

Supón una transformación $\phi$ que lleva los datos a un espacio de más dimensiones. Como el dual solo usa productos punto, necesitaríamos $\phi(\mathbf{x}_i)^T\phi(\mathbf{x}_j)$. Un **kernel** es una función que calcula ese producto punto **directamente en el espacio original**, sin construir $\phi$:

$$K(\mathbf{a},\mathbf{b}) = \phi(\mathbf{a})^T\phi(\mathbf{b}).$$

**Ejemplo.** Para $\mathbf{a}\in\mathbb{R}^2$, sea $\phi(\mathbf{a}) = (a_1^2,\ \sqrt2a_1a_2,\ a_2^2)$. Entonces

$$\phi(\mathbf{a})^T\phi(\mathbf{b}) = a_1^2b_1^2 + 2a_1b_1a_2b_2 + a_2^2b_2^2 = (a_1b_1+a_2b_2)^2 = (\mathbf{a}^T\mathbf{b})^2.$$

¡El producto punto en el espacio transformado es el cuadrado del producto punto original! Calcularlo cuesta lo mismo que en 2D.

```python
a, b = np.array([1.0, 2.0]), np.array([3.0, -1.0])
phi = lambda v: np.array([v[0] ** 2, np.sqrt(2) * v[0] * v[1], v[1] ** 2])
print("φ(a)·φ(b) =", phi(a) @ phi(b), "   (a·b)² =", (a @ b) ** 2)
```

Las predicciones también se calculan solo con kernels: $f(\mathbf{x}) = \sum_{i\in SV}\alpha_it_iK(\mathbf{x}_i,\mathbf{x}) + b$. Así, el SVM trabaja **implícitamente** en un espacio de muchísimas (incluso infinitas) dimensiones.

Los kernels más comunes:

| Kernel | Fórmula | Hiperparámetros |
|---|---|---|
| Lineal | $\mathbf{a}^T\mathbf{b}$ | — |
| Polinomial | $(\gamma\,\mathbf{a}^T\mathbf{b}+r)^d$ | `degree` $d$, `coef0` $r$, `gamma` |
| Gaussiano RBF | $\exp(-\gamma\|\mathbf{a}-\mathbf{b}\|^2)$ | `gamma` |
| Sigmoide | $\tanh(\gamma\,\mathbf{a}^T\mathbf{b}+r)$ | `coef0`, `gamma` |

(El **teorema de Mercer** caracteriza qué funciones son kernels válidos: deben ser simétricas y producir matrices semidefinidas positivas).

### Kernel polinomial

```python
fig, ejes = plt.subplots(1, 2, figsize=(14, 4.5))
for eje, (d, r, C) in zip(ejes, [(3, 1, 5), (10, 100, 5)]):
    m = make_pipeline(StandardScaler(), SVC(kernel="poly", degree=d, coef0=r, C=C)).fit(X_lunas, y_lunas)
    dibuja_svm(m, X_lunas, y_lunas, eje, f"kernel polinomial: degree={d}, coef0={r}, C={C}")
plt.tight_layout(); plt.show()
```

### Kernel gaussiano RBF

El kernel RBF mide la **similitud** entre dos puntos: vale 1 si coinciden y decae hacia 0 al alejarse, como una campana. La función de decisión es una suma de campanas centradas en los vectores de soporte. Equivale a un producto punto en un espacio de **dimensión infinita**.

* **`gamma`** controla el ancho de las campanas: `gamma` grande → campanas estrechas → cada instancia influye solo en su vecindad → frontera irregular (sobreajuste). `gamma` pequeño → campanas anchas → frontera suave.
* **`C`**, como antes, controla las violaciones del margen.

Ambos actúan como hiperparámetros de regularización: si el modelo sobreajusta, reduce `gamma`, `C` o ambos.

```python
fig, ejes = plt.subplots(2, 2, figsize=(14, 9))
for eje, (g, C) in zip(ejes.ravel(), [(0.1, 0.001), (0.1, 1000), (5, 0.001), (5, 1000)]):
    m = make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma=g, C=C)).fit(X_lunas, y_lunas)
    dibuja_svm(m, X_lunas, y_lunas, eje, f"gamma = {g}, C = {C}")
plt.tight_layout(); plt.show()
```

> **¿Qué kernel elegir?** Empieza siempre por el **lineal** (`LinearSVC` es mucho más rápido), sobre todo si hay muchas características o muchísimas instancias. Si no basta, prueba el **RBF**, que funciona bien en la mayoría de los casos. Ajusta `C` y `gamma` con búsqueda en malla en escala logarítmica. Los demás kernels son útiles en dominios específicos (por ejemplo, kernels de cadenas para texto o ADN).

## 14.5 Complejidad computacional

| Clase | Complejidad de entrenamiento | Escalado | Kernels | Fuera de memoria |
|---|---|---|---|---|
| `LinearSVC` | $O(n\,m)$ | Obligatorio | No | No |
| `SGDClassifier(loss="hinge")` | $O(n\,m)$ | Obligatorio | No | Sí (`partial_fit`) |
| `SVC` | entre $O(n^2m)$ y $O(n^3m)$ | Obligatorio | Sí | No |

`SVC` se vuelve muy lento con cientos de miles de instancias; es ideal para conjuntos pequeños o medianos. Para datos grandes con fronteras no lineales, una alternativa es aproximar el kernel con características aleatorias (`RBFSampler`, `Nystroem`) y usar un modelo lineal encima.

## 14.6 Regresión con SVM

La idea se puede invertir: en lugar de separar las clases con la calle más ancha, la **regresión con SVM** (SVR) busca una calle de ancho $2\varepsilon$ que contenga **la mayor cantidad posible de instancias**, con un modelo lo más "plano" posible. Las instancias dentro de la calle no generan pérdida (**pérdida $\varepsilon$-insensible**); solo las de fuera, que son los vectores de soporte.

```python
from sklearn.svm import SVR, LinearSVR

rng = np.random.default_rng(42)
x = np.sort(rng.uniform(-1, 1, 80)).reshape(-1, 1)
y = 0.2 + 0.1 * x.ravel() + 0.5 * x.ravel() ** 2 + 0.07 * rng.normal(size=80)
malla = np.linspace(-1, 1, 300).reshape(-1, 1)

fig, ejes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
for eje, eps in zip(ejes, [0.05, 0.2]):
    m = SVR(kernel="poly", degree=2, C=100, epsilon=eps).fit(x, y)
    pred = m.predict(malla)
    eje.plot(malla, pred, "C3", lw=2); eje.plot(malla, pred + eps, "k--", lw=1); eje.plot(malla, pred - eps, "k--", lw=1)
    eje.scatter(x, y, s=14, color="gray")
    eje.scatter(x[m.support_], y[m.support_], s=120, facecolor="none", edgecolor="gold", linewidth=2)
    eje.set_title(f"SVR, ε = {eps}: {len(m.support_)} vectores de soporte")
plt.tight_layout(); plt.show()
```

Al aumentar $\varepsilon$, la calle es más ancha, menos instancias quedan fuera, y hay menos vectores de soporte: el modelo es más regularizado y no cambia si agregamos instancias dentro de la calle (se dice que es **$\varepsilon$-insensible**).

## 14.7 Caso práctico: ¿dará en el blanco el cañón?

El archivo `disparos_mini.csv` registra 2 500 disparos de un cañón: la velocidad inicial `v0` (m/s), el ángulo de elevación `theta_deg` (grados) y si el proyectil dio en el blanco (`hit`). Solo el 13% de los disparos acierta.

```python
disparos = pd.read_csv("data/disparos_mini/disparos_mini.csv", encoding="utf-8-sig")
print(disparos.describe().round(2))
plt.scatter(disparos["theta_deg"], disparos["v0"], c=disparos["hit"], cmap="coolwarm", s=8)
plt.xlabel("Ángulo de elevación (°)"); plt.ylabel("Velocidad inicial (m/s)")
plt.title("Disparos: rojo = acierto"); plt.show()
```

Los aciertos se concentran en una **franja** de ángulos (aproximadamente entre 57° y 63°), más algunos casos dispersos a velocidades bajas. Una franja no se puede separar con una sola recta: ¿qué harán los distintos modelos?

```python
from sklearn.model_selection import train_test_split, cross_validate, GridSearchCV
from sklearn.linear_model import LogisticRegression

X_d = disparos[["v0", "theta_deg"]].to_numpy()
y_d = disparos["hit"].to_numpy()
X_ent, X_pru, y_ent, y_pru = train_test_split(X_d, y_d, test_size=0.25, stratify=y_d, random_state=42)

modelos = {
    "Logística": make_pipeline(StandardScaler(), LogisticRegression()),
    "SVM lineal": make_pipeline(StandardScaler(), LinearSVC(random_state=0)),
    "Logística + polinomio grado 2": make_pipeline(PolynomialFeatures(2), StandardScaler(), LogisticRegression(max_iter=5000)),
    "Logística + polinomio grado 4, C=1000": make_pipeline(PolynomialFeatures(4), StandardScaler(),
                                                          LogisticRegression(C=1000, max_iter=20_000)),
    "SVM RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10)),
}
filas = []
for nombre, modelo in modelos.items():
    r = cross_validate(modelo, X_ent, y_ent, cv=5, scoring=["accuracy", "balanced_accuracy", "f1"])
    filas.append({"modelo": nombre, **{k[5:]: v.mean() for k, v in r.items() if k.startswith("test_")}})
pd.DataFrame(filas).set_index("modelo").round(3)
```

Los modelos lineales alcanzan 87% de exactitud… prediciendo **siempre** "fallo" (la exactitud balanceada es 0.5 y el F1 es 0): es la trampa de la exactitud con clases desbalanceadas del capítulo 10. En principio, agregar $\theta^2$ permite a la logística dibujar una franja, pero con grado 2 y la regularización por defecto no le alcanza: la franja es tan estrecha que se necesitan coeficientes grandes, y el modelo sigue diciendo "fallo" siempre. Con grado 4 y poca regularización (`C=1000`) la logística ya captura buena parte de la franja (F1 ≈ 0.86). El SVM con kernel RBF, sin ninguna ingeniería de características, captura directamente la forma de la región y obtiene el mejor resultado. Afinemos `C` y `gamma`:

```python
malla_svm = {"svc__C": np.logspace(-1, 3, 5), "svc__gamma": np.logspace(-2, 2, 5)}
gs = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")), malla_svm, cv=5, scoring="f1").fit(X_ent, y_ent)
print("Mejores hiperparámetros:", gs.best_params_, f"  F1 (VC) = {gs.best_score_:.3f}")

tabla = pd.DataFrame(gs.cv_results_).pivot(index="param_svc__gamma", columns="param_svc__C", values="mean_test_score")
plt.imshow(tabla, cmap="viridis", origin="lower")
plt.xticks(range(5), [f"{c:g}" for c in tabla.columns]); plt.yticks(range(5), [f"{g:g}" for g in tabla.index])
plt.xlabel("C"); plt.ylabel("gamma"); plt.colorbar(label="F1 (VC)"); plt.grid(False)
plt.title("Mapa de calor de la búsqueda en malla"); plt.show()
```

```python
from sklearn.metrics import classification_report

mejor = gs.best_estimator_
print(classification_report(y_pru, mejor.predict(X_pru), target_names=["fallo", "acierto"], digits=3))

t0, t1 = np.meshgrid(np.linspace(0, 210, 300), np.linspace(49, 91, 300))
f = mejor.decision_function(np.c_[t0.ravel(), t1.ravel()]).reshape(t0.shape)
plt.contourf(t1, t0, f > 0, alpha=0.2, cmap="coolwarm"); plt.contour(t1, t0, f, levels=[0], colors="k")
plt.scatter(X_pru[:, 1], X_pru[:, 0], c=y_pru, cmap="coolwarm", s=10, edgecolor="k", linewidth=0.3)
plt.xlabel("Ángulo (°)"); plt.ylabel("v0 (m/s)"); plt.title("Región de acierto aprendida por el SVM RBF (datos de prueba)")
plt.show()
```

### Probabilidades con SVM

Un SVM no produce probabilidades de forma natural: su salida es la **distancia con signo** a la frontera (`decision_function`). Si necesitas probabilidades, `SVC(probability=True)` aplica el **escalado de Platt** (ajusta una regresión logística sobre las puntuaciones con validación cruzada interna, lo cual hace el entrenamiento más lento), o puedes usar `CalibratedClassifierCV` (capítulo 10).

```python
svm_prob = make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=0,
                                                C=gs.best_params_["svc__C"], gamma=gs.best_params_["svc__gamma"]))
svm_prob.fit(X_ent, y_ent)
nuevos = np.array([[120, 60], [120, 70], [40, 62]])
for (v, th), p in zip(nuevos, svm_prob.predict_proba(nuevos)[:, 1]):
    print(f"v0 = {v} m/s, θ = {th}°: P(acierto) = {p:.3f}")
```

## Resumen

* Un SVM separa las clases con el **margen más ancho posible**; la solución depende solo de los **vectores de soporte**.
* El **margen suave** permite violaciones, controladas por `C`: menor `C` → más regularización. El escalado es obligatorio.
* El SVM lineal minimiza $\frac12\|\mathbf{w}\|^2 + C\sum$**pérdida bisagra**; el margen mide $2/\|\mathbf{w}\|$.
* El **problema dual** solo usa productos punto, lo que permite el **truco del kernel**: trabajar implícitamente en espacios de dimensión muy alta. Kernels comunes: lineal, polinomial y **RBF** (`gamma`).
* `LinearSVC` escala bien; `SVC` con kernels es ideal para conjuntos pequeños y medianos.
* **SVR** hace regresión con una calle de ancho $2\varepsilon$ y pérdida $\varepsilon$-insensible.
* Los SVM dan puntuaciones, no probabilidades; para obtenerlas se calibran (Platt).

## Ejercicios

1. ¿Qué es un vector de soporte? ¿Qué pasa con la frontera si eliminas una instancia que **no** es vector de soporte?
2. Si un SVM con kernel RBF sobreajusta, ¿cómo debes modificar `gamma` y `C`?
3. Demuestra que la distancia del punto $\mathbf{x}_0$ al hiperplano $\mathbf{w}^T\mathbf{x}+b=0$ es $|\mathbf{w}^T\mathbf{x}_0+b|/\|\mathbf{w}\|$.
4. Para $\mathbf{a},\mathbf{b}\in\mathbb{R}^2$, encuentra la transformación $\phi$ correspondiente al kernel $K(\mathbf{a},\mathbf{b}) = (\mathbf{a}^T\mathbf{b}+1)^2$.
5. ¿Por qué el kernel RBF corresponde a un espacio de dimensión infinita? (Pista: desarrolla $e^{2\gamma\mathbf{a}^T\mathbf{b}}$ en serie de Taylor).
6. **Práctica.** Entrena `LinearSVC`, `SVC(kernel="linear")` y `SGDClassifier(loss="hinge")` en el conjunto de billetes. ¿Producen fronteras parecidas? Compara tiempos.
7. **Práctica.** Entrena un clasificador SVM en el conjunto de vinos (3 clases). ¿Qué estrategia multiclase usa `SVC` internamente? ¿Qué exactitud alcanzas?
8. **Práctica.** Entrena un `SVR` para la diabetes con búsqueda en malla de `C`, `gamma` y `epsilon`, y compáralo con Ridge.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. Una instancia que está en el borde de la calle o la viola ($\alpha_i>0$). Si eliminas una instancia que no es vector de soporte, la frontera no cambia.
2. Reducir ambos.
3. Sea $\mathbf{x}_p$ la proyección de $\mathbf{x}_0$ sobre el hiperplano; $\mathbf{x}_0-\mathbf{x}_p$ es paralelo a $\mathbf{w}$, así que $\mathbf{x}_0 = \mathbf{x}_p + d\,\mathbf{w}/\|\mathbf{w}\|$. Aplicando $\mathbf{w}^T\cdot+b$: $f(\mathbf{x}_0) = 0 + d\|\mathbf{w}\|$.
4. $\phi(\mathbf{a}) = (a_1^2,\ a_2^2,\ \sqrt2a_1a_2,\ \sqrt2a_1,\ \sqrt2a_2,\ 1)$.
5. $e^{-\gamma\|\mathbf{a}-\mathbf{b}\|^2} = e^{-\gamma\|\mathbf{a}\|^2}e^{-\gamma\|\mathbf{b}\|^2}e^{2\gamma\mathbf{a}^T\mathbf{b}}$, y la serie de $e^{2\gamma\mathbf{a}^T\mathbf{b}}$ contiene potencias de $\mathbf{a}^T\mathbf{b}$ de todos los grados: es una suma de kernels polinomiales de grado $0,1,2,\dots$
6. Las fronteras deberían ser muy parecidas si escalas los datos y usas la misma regularización ($\alpha = 1/(nC)$ en SGD).
7. `SVC` usa uno contra uno (OvO) internamente; la exactitud con escalado y RBF supera el 97%.
8. Usa `GridSearchCV(make_pipeline(StandardScaler(), SVR()), ...)`.
</details>
