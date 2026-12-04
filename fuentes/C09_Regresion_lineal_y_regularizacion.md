# Capítulo 9. Regresión lineal, descenso de gradiente y regularización

Hasta ahora hemos tratado los modelos casi como cajas negras. En este capítulo abriremos la primera de ellas, la más importante de todas: la **regresión lineal**. Entenderla a fondo paga dividendos enormes, porque casi todas sus ideas reaparecen en el resto del libro: funciones de costo, soluciones analíticas frente a optimización iterativa, descenso de gradiente, sobreajuste y regularización.

Veremos:

* el modelo lineal, poblacional y estimado;
* dos formas de entrenarlo: la **ecuación normal** (solución exacta, con su demostración geométrica) y el **descenso de gradiente** (por lotes, estocástico y por minilotes);
* la **regresión polinomial** y las **curvas de aprendizaje**;
* la **regularización**: Ridge, Lasso, Elastic Net y parada temprana;
* las **métricas** de regresión y cómo emitir un veredicto;
* los **supuestos** del modelo lineal, el diagnóstico de residuos y la inferencia sobre los coeficientes.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 9.1 El modelo lineal

La regresión lineal **supone** que la variable objetivo $y$ es una combinación lineal de las características más un término aleatorio:

$$y = \beta_0 + \beta_1x_1 + \beta_2x_2 + \cdots + \beta_px_p + \varepsilon, \qquad \mathbb{E}[\varepsilon]=0,\ \text{Var}(\varepsilon)=\sigma^2.$$

A esta ecuación se le llama **modelo poblacional**. Los $\beta_j$ son desconocidos (nunca los conoceremos exactamente) y $\varepsilon$ recoge todo lo que el modelo no explica: variables no medidas, ruido de medición, aleatoriedad genuina.

A partir de los datos proponemos **estimaciones** $\hat\beta_0,\dots,\hat\beta_p$ y formamos el **modelo estimado**:

$$\hat y = \hat\beta_0 + \hat\beta_1x_1 + \cdots + \hat\beta_px_p.$$

Los **residuos** $e_i = y_i - \hat y_i$ son la versión muestral de $\varepsilon$.

> **"Lineal" se refiere a los parámetros, no a las variables.** El modelo $y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3\log z$ también es lineal: es lineal en los $\beta$. Por eso la regresión polinomial (sección 9.5) es un caso particular de la regresión lineal.

### Notación vectorial

Añadimos a cada instancia una característica constante $x_0 = 1$ y escribimos $\boldsymbol\theta = (\theta_0,\dots,\theta_p)$ en lugar de $\boldsymbol\beta$ (es la notación habitual en ML):

$$\hat y = h_{\boldsymbol\theta}(\mathbf{x}) = \boldsymbol\theta^T\mathbf{x}.$$

Para todo el conjunto, con la matriz de diseño $X\in\mathbb{R}^{n\times(p+1)}$ cuya primera columna es de unos ($[\mathbf{1}\,|\,X]$):

$$\hat{\mathbf{y}} = X\boldsymbol\theta.$$

### La función de costo

Entrenar el modelo es elegir $\boldsymbol\theta$. Usamos el **error cuadrático medio**:

$$\text{MSE}(\boldsymbol\theta) = \frac{1}{n}\sum_{i=1}^n\big(\boldsymbol\theta^T\mathbf{x}^{(i)} - y^{(i)}\big)^2 = \frac{1}{n}\|X\boldsymbol\theta - \mathbf{y}\|_2^2.$$

Minimizar el MSE es lo mismo que minimizar el RMSE (la raíz es monótona) y que minimizar la **suma de cuadrados de los residuos**: es el método de **mínimos cuadrados** (Legendre, 1805; Gauss, 1809). Bajo el supuesto de errores normales, coincide además con la estimación de **máxima verosimilitud**.

## 9.2 La ecuación normal

El valor de $\boldsymbol\theta$ que minimiza el MSE tiene una solución cerrada:

$$\boxed{\hat{\boldsymbol\theta} = (X^TX)^{-1}X^T\mathbf{y}}$$

### Derivación con cálculo

$\text{MSE}(\boldsymbol\theta) = \frac1n(X\boldsymbol\theta - \mathbf{y})^T(X\boldsymbol\theta - \mathbf{y}) = \frac1n\big(\boldsymbol\theta^TX^TX\boldsymbol\theta - 2\boldsymbol\theta^TX^T\mathbf{y} + \mathbf{y}^T\mathbf{y}\big)$. Su gradiente es

$$\nabla_{\boldsymbol\theta}\text{MSE} = \frac{2}{n}X^T(X\boldsymbol\theta - \mathbf{y}).$$

Igualándolo a cero obtenemos las **ecuaciones normales** $X^TX\boldsymbol\theta = X^T\mathbf{y}$. Como el MSE es una función convexa (su hessiana $\frac2nX^TX$ es semidefinida positiva), ese punto crítico es un mínimo global.

### Derivación geométrica

Hay una demostración más bella, que además explica el nombre "normal". Necesitamos tres resultados de análisis funcional y álgebra lineal:

**Teorema 1 (mejor aproximación).** Sea $H$ un espacio con producto interno y $M\subseteq H$ un subconjunto no vacío, convexo y completo. Para cada $\mathbf{u}\in H$ existe un único $\tilde{\mathbf{u}}\in M$ tal que $\|\mathbf{u}-\tilde{\mathbf{u}}\| = \inf_{\mathbf{v}\in M}\|\mathbf{u}-\mathbf{v}\|$.

*En palabras:* en un espacio donde se pueden medir distancias y ángulos, si $M$ es un conjunto "suficientemente bonito", existe un único punto de $M$ más cercano a $\mathbf{u}$.

**Teorema 2 (proyección ortogonal).** Si además $M$ es un subespacio vectorial, entonces $\mathbf{u} - \tilde{\mathbf{u}}\in M^\perp$.

*En palabras:* si $M$ es "plano", el segmento que une $\mathbf{u}$ con su punto más cercano es **perpendicular** a todo $M$.

**Teorema 3.** Para cualquier matriz $A$, $\text{Im}(A)^\perp = \text{Ker}(A^T)$.

*Demostración de las ecuaciones normales.* $X$ transforma $\mathbb{R}^{p+1}$ en $\mathbb{R}^n$. Sea $M = \text{Im}(X)$, el subespacio de todas las predicciones posibles $X\boldsymbol\theta$. Buscamos el punto de $M$ más cercano a $\mathbf{y}$. Por los teoremas 1 y 2 existe y cumple $\mathbf{y} - X\hat{\boldsymbol\theta}\in M^\perp$. Por el teorema 3, $\mathbf{y}-X\hat{\boldsymbol\theta}\in\text{Ker}(X^T)$, es decir:

$$X^T(\mathbf{y} - X\hat{\boldsymbol\theta}) = \mathbf{0}\quad\Longleftrightarrow\quad X^TX\hat{\boldsymbol\theta} = X^T\mathbf{y}. \qquad\blacksquare$$

El vector de residuos es **normal** (perpendicular) al espacio de las columnas de $X$; de ahí el nombre. Las predicciones $\hat{\mathbf{y}} = X\hat{\boldsymbol\theta} = X(X^TX)^{-1}X^T\mathbf{y}$ son la **proyección ortogonal** de $\mathbf{y}$ sobre $\text{Im}(X)$, y $P = X(X^TX)^{-1}X^T$ se llama **matriz sombrero** (*hat matrix*): "le pone el gorro" a $\mathbf{y}$.

### ¿Cuándo es invertible $X^TX$?

**Teorema 4.** Si las columnas de $X$ son linealmente independientes, $X^TX$ es invertible.

*Demostración.* Si $X^TX\mathbf{v} = \mathbf{0}$, multiplicando por $\mathbf{v}^T$: $0 = \mathbf{v}^TX^TX\mathbf{v} = \|X\mathbf{v}\|^2$, así que $X\mathbf{v}=\mathbf{0}$ y, por independencia lineal, $\mathbf{v}=\mathbf{0}$. Una matriz cuadrada inyectiva es invertible. $\blacksquare$

**Corolario 5.** Si una columna de $X$ es combinación lineal de otras (**multicolinealidad perfecta**), las ecuaciones normales tienen infinitas soluciones.

Esto ocurre, por ejemplo, con la **trampa de las variables dummy** (cap. 5): las columnas one-hot de una variable suman 1, igual que la columna del intercepto. También cuando hay más características que observaciones ($p+1 > n$). En esos casos se usa la **pseudoinversa de Moore-Penrose** $X^+$ (calculada con la SVD), que da la solución de **norma mínima**; es lo que hacen `np.linalg.lstsq` y `LinearRegression`. O bien se regulariza (sección 9.6).

### Ejemplo con datos sintéticos

```python
rng = np.random.default_rng(42)
n = 100
x = 2 * rng.uniform(size=(n, 1))
y = 4 + 3 * x[:, 0] + rng.normal(0, 1, n)          # verdad: θ0 = 4, θ1 = 3

X_b = np.c_[np.ones(n), x]                          # añadimos x0 = 1
theta_normal = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
print("Ecuación normal:  ", theta_normal.round(4))

theta_lstsq, *_ = np.linalg.lstsq(X_b, y, rcond=None)
print("lstsq (vía SVD):  ", theta_lstsq.round(4))

from sklearn.linear_model import LinearRegression
lr = LinearRegression().fit(x, y)
print("scikit-learn:     ", np.r_[lr.intercept_, lr.coef_].round(4))
```

Obtenemos $\hat\theta_0\approx 3.95$ y $\hat\theta_1\approx 3.04$: muy cerca de los verdaderos 4 y 3, pero no exactos, por el ruido. Comprobemos la ortogonalidad de los residuos:

```python
residuos = y - X_b @ theta_normal
print("Xᵀ·residuos =", (X_b.T @ residuos).round(10), "→ ortogonales a las columnas de X")

plt.scatter(x, y, s=12, alpha=0.7, label="datos")
xs = np.array([[0], [2]])
plt.plot(xs, lr.predict(xs), "r-", lw=2, label="recta de mínimos cuadrados")
plt.plot(xs, 4 + 3 * xs, "k--", label="recta verdadera")
plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.show()
```

### Complejidad computacional

Invertir $X^TX$ (de tamaño $(p+1)\times(p+1)$) cuesta entre $O(p^{2.4})$ y $O(p^3)$; la SVD de `LinearRegression`, $O(np^2)$. Con muchas características (cientos de miles) se vuelve muy lento. En cambio, el costo es **lineal en $n$**: maneja bien conjuntos con muchas instancias si caben en memoria. Para los casos con muchas características, o datos que no caben en memoria, se usa el **descenso de gradiente**.

## 9.3 Descenso de gradiente

El **descenso de gradiente** es un algoritmo de optimización genérico, capaz de encontrar soluciones óptimas para una enorme variedad de problemas. La idea: estás perdido en la montaña en medio de una niebla espesa y solo sientes la pendiente del suelo bajo tus pies. Una buena estrategia para bajar al valle es avanzar en la dirección de **máxima pendiente descendente**. Eso hace el algoritmo: mide el gradiente local de la función de costo respecto a los parámetros y da un paso en la dirección opuesta:

$$\boldsymbol\theta^{(\text{siguiente})} = \boldsymbol\theta - \eta\,\nabla_{\boldsymbol\theta}\text{MSE}(\boldsymbol\theta).$$

El hiperparámetro $\eta$ es la **tasa de aprendizaje** (*learning rate*): el tamaño del paso.

* Si $\eta$ es **muy pequeña**, el algoritmo necesita muchísimas iteraciones.
* Si $\eta$ es **muy grande**, puede saltar al otro lado del valle, incluso más arriba, y **diverger**.

Para el MSE de la regresión lineal, la función de costo es **convexa** (tiene forma de tazón): no hay mínimos locales, solo uno global, y el descenso de gradiente con $\eta$ adecuada **siempre** lo alcanza. Para otros modelos (redes neuronales) la superficie puede tener mínimos locales y mesetas.

> Recuerda del cap. 4: si las características tienen escalas muy distintas, el tazón se vuelve un valle alargado y el descenso tarda mucho más. **Escala siempre antes de usar descenso de gradiente.**

### Descenso de gradiente por lotes (*batch*)

Usa **todo** el conjunto de entrenamiento en cada paso para calcular el gradiente $\frac{2}{n}X^T(X\boldsymbol\theta - \mathbf{y})$:

```python
def descenso_lotes(X_b, y, eta, n_iter=1000, theta0=None):
    m = len(y)
    theta = np.zeros(X_b.shape[1]) if theta0 is None else theta0.copy()
    historia = [theta.copy()]
    for _ in range(n_iter):
        gradiente = 2 / m * X_b.T @ (X_b @ theta - y)
        theta = theta - eta * gradiente
        historia.append(theta.copy())
    return theta, np.array(historia)

theta_gd, _ = descenso_lotes(X_b, y, eta=0.1)
print("Descenso de gradiente:", theta_gd.round(4), "| Ecuación normal:", theta_normal.round(4))
```

Exactamente el mismo resultado. Veamos el efecto de la tasa de aprendizaje en los primeros 10 pasos:

```python
fig, ejes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for eje, eta in zip(ejes, [0.02, 0.1, 0.5]):
    _, hist = descenso_lotes(X_b, y, eta=eta, n_iter=10, theta0=np.array([0.0, 0.0]))
    eje.scatter(x, y, s=8, alpha=0.5)
    for k, th in enumerate(hist):
        eje.plot(xs, th[0] + th[1] * xs, "r-" if k else "b--", alpha=0.3 + 0.07 * k)
    eje.set_title(f"η = {eta}"); eje.set_ylim(0, 15)
ejes[0].set_title("η = 0.02: demasiado lenta"); ejes[1].set_title("η = 0.1: adecuada"); ejes[2].set_title("η = 0.5: diverge")
plt.tight_layout(); plt.show()
```

En la práctica, el número de iteraciones se fija grande y el algoritmo se detiene cuando la norma del gradiente es menor que una **tolerancia** $\epsilon$. Para funciones convexas con gradiente Lipschitz, el error decrece como $O(1/k)$: para reducir la tolerancia 10 veces hacen falta del orden de 10 veces más iteraciones.

### Descenso de gradiente estocástico (SGD)

El problema del método por lotes es que usa **todo** el conjunto en cada paso: con millones de instancias es muy lento. El **descenso de gradiente estocástico** elige en cada paso **una sola instancia al azar** y calcula el gradiente solo con ella. Cada paso es rapidísimo, y permite entrenar con conjuntos enormes (incluso fuera de memoria).

A cambio, el camino hacia el mínimo es **errático**: el costo rebota y, aun cerca del mínimo, sigue oscilando. Una solución es reducir gradualmente la tasa de aprendizaje con un **calendario de aprendizaje** (*learning schedule*): pasos grandes al principio (avanzar rápido y escapar de mínimos locales) y pequeños al final (asentarse en el mínimo). Esto se parece al **recocido simulado** en metalurgia.

Una ventaja inesperada: en funciones no convexas, el ruido de SGD ayuda a **escapar de mínimos locales**.

```python
def sgd(X_b, y, n_epocas=50, t0=5, t1=50, semilla=42):
    rng = np.random.default_rng(semilla)
    m = len(y); theta = np.zeros(X_b.shape[1]); hist = [theta.copy()]
    calendario = lambda t: t0 / (t + t1)
    for epoca in range(n_epocas):
        for i in range(m):
            j = rng.integers(m)
            xi, yi = X_b[j:j + 1], y[j:j + 1]
            gradiente = 2 * xi.T @ (xi @ theta - yi)        # gradiente con UNA instancia
            theta = theta - calendario(epoca * m + i) * gradiente
            hist.append(theta.copy())
    return theta, np.array(hist)

theta_sgd, hist_sgd = sgd(X_b, y)
print("SGD:", theta_sgd.round(4))
```

Por convención, se itera por **épocas**: cada época tiene $n$ iteraciones (una "pasada" por el conjunto). Con apenas 50 épocas llegamos muy cerca de la solución, mientras que el método por lotes usó 1,000 pasadas completas. En scikit-learn, `SGDRegressor` implementa SGD:

```python
from sklearn.linear_model import SGDRegressor

sgd_reg = SGDRegressor(max_iter=1000, tol=1e-5, penalty=None, eta0=0.01, random_state=42)
sgd_reg.fit(x, y)
print("SGDRegressor:", sgd_reg.intercept_.round(4), sgd_reg.coef_.round(4))
```

### Descenso de gradiente por minilotes

Un punto intermedio: en cada paso se usa un **pequeño lote aleatorio** de instancias (por ejemplo, 32). Aprovecha la optimización de operaciones matriciales (sobre todo en GPU) y su trayectoria es menos errática que la de SGD. Es el método estándar para entrenar redes neuronales.

```python
def minilotes(X_b, y, tam_lote=20, n_epocas=50, eta=0.1, semilla=42):
    rng = np.random.default_rng(semilla)
    m = len(y); theta = np.zeros(X_b.shape[1]); hist = [theta.copy()]
    for _ in range(n_epocas):
        idx = rng.permutation(m)
        for inicio in range(0, m, tam_lote):
            lote = idx[inicio:inicio + tam_lote]
            grad = 2 / len(lote) * X_b[lote].T @ (X_b[lote] @ theta - y[lote])
            theta = theta - eta * grad
            hist.append(theta.copy())
    return theta, np.array(hist)

_, hist_lotes = descenso_lotes(X_b, y, eta=0.1, n_iter=50)
_, hist_mini = minilotes(X_b, y)

plt.figure(figsize=(7, 5.5))
plt.plot(hist_sgd[:, 0], hist_sgd[:, 1], "r-", lw=0.8, alpha=0.6, label="estocástico")
plt.plot(hist_mini[:, 0], hist_mini[:, 1], "g-+", lw=1, label="minilotes")
plt.plot(hist_lotes[:, 0], hist_lotes[:, 1], "b-o", ms=3, label="por lotes")
plt.plot(*theta_normal, "k*", ms=16, label="óptimo")
plt.xlabel("θ₀"); plt.ylabel("θ₁"); plt.xlim(2.5, 4.8); plt.ylim(1.5, 4.2)
plt.title("Trayectorias en el espacio de parámetros"); plt.legend(); plt.show()
```

| Algoritmo | $n$ grande | Fuera de memoria | $p$ grande | Hiperparámetros | Escalado necesario |
|---|---|---|---|---|---|
| Ecuación normal / SVD | Rápido | No | Lento | 0 | No |
| Descenso por lotes | Lento | No | Rápido | 2 ($\eta$, iteraciones) | Sí |
| Estocástico (SGD) | Rápido | Sí | Rápido | ≥2 | Sí |
| Minilotes | Rápido | Sí | Rápido | ≥2 | Sí |

## 9.4 Un ejemplo real: precios de casas

Pongamos a trabajar la regresión lineal múltiple con los datos de Saratoga:

```python
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.preprocessing import StandardScaler, OneHotEncoder

casas = pd.read_csv("data/Saratoga/Saratoga.csv")
X_c, y_c = casas.drop(columns="price"), casas["price"]
X_c_ent, X_c_pru, y_c_ent, y_c_pru = train_test_split(X_c, y_c, test_size=0.2, random_state=42)

prep = make_column_transformer(
    (StandardScaler(), make_column_selector(dtype_include="number")),
    (OneHotEncoder(drop="first", sparse_output=False), make_column_selector(dtype_exclude="number")),  # drop="first": evita la trampa dummy
    verbose_feature_names_out=False,
)
reg = make_pipeline(prep, LinearRegression()).fit(X_c_ent, y_c_ent)

coefs = pd.Series(reg[-1].coef_, index=reg[0].get_feature_names_out()).sort_values()
coefs.plot.barh(figsize=(7, 6)); plt.title("Coeficientes (variables numéricas estandarizadas)")
plt.xlabel("Cambio en el precio (USD)"); plt.show()
```

Como las variables numéricas están estandarizadas, sus coeficientes son comparables: indican cuántos dólares cambia el precio cuando la variable aumenta **una desviación estándar**, manteniendo las demás constantes. Las dummies se interpretan respecto a la categoría de referencia: por ejemplo, `waterfront_Yes` es la diferencia de precio de una casa frente al agua respecto a una que no lo está, a igualdad de lo demás.

## 9.5 Regresión polinomial

¿Y si los datos no siguen una recta? Sorprendentemente, un modelo lineal puede ajustar datos no lineales: basta **añadir potencias de las características como características nuevas** y entrenar un modelo lineal sobre ellas.

```python
rng = np.random.default_rng(42)
m = 100
x_q = 6 * rng.uniform(size=(m, 1)) - 3
y_q = 0.5 * x_q[:, 0] ** 2 + x_q[:, 0] + 2 + rng.normal(0, 1, m)     # verdad: cuadrática

from sklearn.preprocessing import PolynomialFeatures

poli = PolynomialFeatures(degree=2, include_bias=False)
x_poli = poli.fit_transform(x_q)
print("Instancia original:", x_q[0].round(3), "→ con PolynomialFeatures:", x_poli[0].round(3))

lr_q = LinearRegression().fit(x_poli, y_q)
print(f"Modelo: ŷ = {lr_q.intercept_:.2f} + {lr_q.coef_[0]:.2f}·x + {lr_q.coef_[1]:.2f}·x²   (verdad: 2 + 1·x + 0.5·x²)")
```

Con varias características, `PolynomialFeatures(degree=d)` agrega **todas las combinaciones** hasta grado $d$, incluidas las interacciones ($x_1x_2$, $x_1^2x_2$…). Por eso puede capturar relaciones entre variables. Pero cuidado: con $p$ características y grado $d$ genera $\binom{p+d}{d}$ columnas, que crecen explosivamente.

```python
from math import comb
for p_, d_ in [(2, 2), (10, 2), (10, 3), (100, 3)]:
    print(f"p={p_:>3}, grado={d_}: {comb(p_ + d_, d_) - 1:>7,} características")
```

### Sobreajuste y curvas de aprendizaje

Un polinomio de grado alto ajusta los datos de entrenamiento mucho mejor… quizá demasiado:

```python
x_malla = np.linspace(-3, 3, 200).reshape(-1, 1)
plt.scatter(x_q, y_q, s=10, c="k", alpha=0.6)
for grado, estilo in [(1, "g-"), (2, "b--"), (300, "r-")]:
    modelo = make_pipeline(PolynomialFeatures(degree=grado, include_bias=False), StandardScaler(), LinearRegression())
    modelo.fit(x_q, y_q)
    plt.plot(x_malla, modelo.predict(x_malla), estilo, label=f"grado {grado}")
plt.ylim(-2, 10); plt.legend(); plt.title("Subajuste (1), buen ajuste (2) y sobreajuste (300)"); plt.show()
```

En la práctica no conocemos el grado verdadero. Las **curvas de aprendizaje** (cap. 3) nos ayudan a diagnosticar:

```python
from sklearn.model_selection import learning_curve

fig, ejes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for eje, grado in zip(ejes, [1, 10]):
    modelo = make_pipeline(PolynomialFeatures(degree=grado, include_bias=False), StandardScaler(), LinearRegression())
    tam, ent, val = learning_curve(modelo, x_q, y_q, train_sizes=np.linspace(0.05, 1, 30), cv=5,
                                   scoring="neg_root_mean_squared_error")
    eje.plot(tam, -ent.mean(axis=1), "r-+", label="entrenamiento")
    eje.plot(tam, -val.mean(axis=1), "b-", label="validación")
    eje.set_title(f"Grado {grado}"); eje.set_xlabel("Tamaño del conjunto de entrenamiento"); eje.set_ylim(0, 3); eje.legend()
ejes[0].set_ylabel("RMSE"); plt.tight_layout(); plt.show()
```

* **Grado 1 (subajuste):** ambas curvas llegan a una meseta alta y cercana. Más datos no ayudan.
* **Grado 10 (sobreajuste):** el error de entrenamiento es mucho menor que el de validación (hay una **brecha**); con más datos, las curvas se acercan.

## 9.6 Regularización

Una buena forma de reducir el sobreajuste es **regularizar** el modelo: restringirlo. Para un polinomio, reducir el grado; para un modelo lineal, **restringir el tamaño de los pesos**. La idea es añadir a la función de costo una **penalización**:

$$J(\boldsymbol\theta) = \text{MSE}(\boldsymbol\theta) + \alpha\,P(\boldsymbol\theta).$$

El hiperparámetro $\alpha\ge0$ controla la fuerza: con $\alpha=0$ recuperamos la regresión lineal ordinaria; con $\alpha$ enorme, los pesos se aplastan hacia cero y el modelo se vuelve casi una constante (la media de $y$). El intercepto $\theta_0$ **no** se penaliza.

> **Escala antes de regularizar.** La penalización actúa sobre el tamaño de los coeficientes, que depende de las unidades de cada variable. Sin escalar, la regularización castiga de forma arbitraria.

### Regresión Ridge (penalización $\ell_2$)

$$J(\boldsymbol\theta) = \text{MSE}(\boldsymbol\theta) + \frac{\alpha}{n}\sum_{j=1}^p\theta_j^2.$$

(scikit-learn usa la suma de cuadrados de los errores sin dividir entre $n$ más $\alpha\|\boldsymbol\theta\|^2$, que es equivalente salvo por la escala de $\alpha$). Tiene solución cerrada:

$$\hat{\boldsymbol\theta}_{\text{Ridge}} = (X^TX + \alpha A)^{-1}X^T\mathbf{y},$$

donde $A$ es la identidad con un 0 en la posición del intercepto. Observa que $X^TX + \alpha A$ es **invertible para cualquier $\alpha>0$**, aunque haya multicolinealidad perfecta: Ridge resuelve de paso el problema del Corolario 5.

Ridge **encoge** los coeficientes hacia cero, pero **nunca los anula** exactamente. Es especialmente útil con variables correlacionadas: reparte el peso entre ellas en vez de dar coeficientes enormes de signos opuestos.

### Regresión Lasso (penalización $\ell_1$)

$$J(\boldsymbol\theta) = \text{MSE}(\boldsymbol\theta) + 2\alpha\sum_{j=1}^p|\theta_j|.$$

La gran diferencia: Lasso tiende a **anular por completo** los pesos de las características menos importantes. Realiza **selección de variables** automáticamente y produce modelos **dispersos** (*sparse*), más fáciles de interpretar. No tiene solución cerrada (el valor absoluto no es derivable en 0); se resuelve con métodos de **descenso por coordenadas** o subgradientes.

### ¿Por qué Lasso produce ceros y Ridge no?

Minimizar $\text{MSE} + \alpha P$ equivale a minimizar el MSE sujeto a $P(\boldsymbol\theta)\le t$ para algún $t$. La región $\|\boldsymbol\theta\|_2\le t$ es un **círculo**; la región $\|\boldsymbol\theta\|_1\le t$ es un **rombo** con vértices sobre los ejes. Las curvas de nivel del MSE (elipses) tocan al rombo, muy probablemente, **en un vértice**, donde alguna coordenada vale exactamente cero:

```python
t1, t2 = np.meshgrid(np.linspace(-1.5, 2.5, 300), np.linspace(-1.5, 2.5, 300))
centro = np.array([1.6, 0.6])
mse = 1.0 * (t1 - centro[0]) ** 2 + 2.2 * (t2 - centro[1]) ** 2 + 1.2 * (t1 - centro[0]) * (t2 - centro[1])

fig, ejes = plt.subplots(1, 2, figsize=(12, 5.5))
for eje, (nombre, region) in zip(ejes, [("Lasso (ℓ₁): el óptimo cae en un vértice → θ₂ = 0", np.abs(t1) + np.abs(t2)),
                                        ("Ridge (ℓ₂): el óptimo no cae en los ejes", np.sqrt(t1 ** 2 + t2 ** 2))]):
    eje.contour(t1, t2, mse, levels=[0.08, 0.3, 0.7, 1.2, 1.9], cmap="viridis")
    eje.contourf(t1, t2, region, levels=[0, 1], colors=["tab:orange"], alpha=0.35)
    restringido = np.where(region <= 1, mse, np.inf)
    k = np.unravel_index(np.argmin(restringido), mse.shape)
    eje.plot(t1[k], t2[k], "r*", ms=16, label="óptimo con restricción")
    eje.plot(*centro, "kx", ms=10, label="óptimo sin restricción (MCO)")
    eje.axhline(0, color="k", lw=0.8); eje.axvline(0, color="k", lw=0.8)
    eje.set_aspect("equal"); eje.set_title(nombre, fontsize=10); eje.set_xlabel("θ₁"); eje.set_ylabel("θ₂"); eje.legend(fontsize=8)
plt.tight_layout(); plt.show()
```

### Elastic Net

Combina ambas penalizaciones con una proporción $r$ (`l1_ratio`):

$$J(\boldsymbol\theta) = \text{MSE}(\boldsymbol\theta) + r\cdot 2\alpha\sum_j|\theta_j| + (1-r)\frac{\alpha}{n}\sum_j\theta_j^2.$$

Con $r=0$ es Ridge; con $r=1$, Lasso. Elastic Net es preferible a Lasso cuando hay más características que instancias o cuando varias características están muy correlacionadas: Lasso tiende a elegir una al azar del grupo y descartar las demás, mientras que Elastic Net tiende a conservarlas juntas.

### Caminos de regularización

Veamos cómo evolucionan los coeficientes al aumentar $\alpha$ en el conjunto de **diabetes** (10 variables clínicas estandarizadas):

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge, Lasso, ElasticNet

X_d, y_d = load_diabetes(return_X_y=True, as_frame=True)
X_d_esc = StandardScaler().fit_transform(X_d)
alfas = np.logspace(-3, 4, 80)

fig, ejes = plt.subplots(1, 2, figsize=(14, 4.8))
for eje, (nombre, clase, alfas_m) in zip(ejes, [("Ridge", Ridge, alfas), ("Lasso", Lasso, alfas / 100)]):
    trayectorias = np.array([clase(alpha=a, max_iter=10_000).fit(X_d_esc, y_d).coef_ for a in alfas_m])
    for j, col in enumerate(X_d.columns):
        eje.plot(alfas_m, trayectorias[:, j], label=col)
    eje.set_xscale("log"); eje.set_xlabel("α"); eje.set_ylabel("Coeficiente"); eje.set_title(f"Camino de regularización: {nombre}")
ejes[1].legend(fontsize=7, ncol=2); plt.tight_layout(); plt.show()
```

En Ridge los coeficientes se encogen suavemente hacia cero sin llegar a él; en Lasso van **desapareciendo uno a uno**. Las últimas variables en desaparecer (`bmi`, `s5`, `bp`) son las más importantes.

### Elegir $\alpha$ con validación cruzada

`RidgeCV`, `LassoCV` y `ElasticNetCV` buscan el mejor $\alpha$ por validación cruzada de forma eficiente:

```python
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV

X_d_ent, X_d_pru, y_d_ent, y_d_pru = train_test_split(X_d, y_d, test_size=0.2, random_state=0)
modelos = {
    "Lineal (MCO)": make_pipeline(StandardScaler(), LinearRegression()),
    "RidgeCV": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 50))),
    "LassoCV": make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)),
    "ElasticNetCV": make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, random_state=0)),
}
from sklearn.metrics import root_mean_squared_error, r2_score
filas = []
for nombre, m in modelos.items():
    m.fit(X_d_ent, y_d_ent)
    filas.append({"modelo": nombre,
                  "R² entrenamiento": r2_score(y_d_ent, m.predict(X_d_ent)),
                  "R² prueba": r2_score(y_d_pru, m.predict(X_d_pru)),
                  "RMSE prueba": root_mean_squared_error(y_d_pru, m.predict(X_d_pru)),
                  "coeficientes ≠ 0": int(np.sum(np.abs(m[-1].coef_) > 1e-8))})
pd.DataFrame(filas).set_index("modelo").round(3)
```

Para ver el poder real de la regularización, pongámosla en un escenario difícil: **pocas instancias y muchas características**, la mayoría irrelevantes (por ejemplo, creadas con `PolynomialFeatures` de grado 3, que convierte las 10 variables en 285):

```python
pequeño_X, _, pequeño_y, _ = train_test_split(X_d, y_d, train_size=120, random_state=1)
for nombre, est in [("Lineal", LinearRegression()), ("Ridge α=30", Ridge(alpha=30)), ("Lasso α=1", Lasso(alpha=1, max_iter=50_000))]:
    m = make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False), StandardScaler(), est)
    r2 = cross_val_score(m, pequeño_X, pequeño_y, cv=5, scoring="r2").mean()
    print(f"{nombre:<11} R² (VC) = {r2:8.3f}")
```

La regresión sin regularizar se desploma (R² muy negativo: ¡peor que predecir la media!), mientras que Ridge y Lasso siguen funcionando.

### Parada temprana

Una forma muy distinta de regularizar algoritmos iterativos (como el descenso de gradiente) es **detener el entrenamiento cuando el error de validación alcanza un mínimo**. A medida que avanzan las épocas, el error de entrenamiento baja y el de validación también… hasta que empieza a subir: el modelo comenzó a sobreajustar. Geoffrey Hinton la llamó *"un hermoso almuerzo gratis"*.

```python
from copy import deepcopy

x_ent_q, x_val_q, y_ent_q, y_val_q = train_test_split(x_q, y_q, test_size=0.5, random_state=10)
prep_poli = make_pipeline(PolynomialFeatures(degree=90, include_bias=False), StandardScaler())
X_ent_p = prep_poli.fit_transform(x_ent_q); X_val_p = prep_poli.transform(x_val_q)

sgd_es = SGDRegressor(penalty=None, eta0=0.002, random_state=42)
mejor_rmse, err_ent, err_val = np.inf, [], []
for epoca in range(500):
    sgd_es.partial_fit(X_ent_p, y_ent_q)
    err_ent.append(root_mean_squared_error(y_ent_q, sgd_es.predict(X_ent_p)))
    err_val.append(root_mean_squared_error(y_val_q, sgd_es.predict(X_val_p)))
    if err_val[-1] < mejor_rmse:
        mejor_rmse, mejor_epoca, mejor_modelo = err_val[-1], epoca, deepcopy(sgd_es)

plt.plot(err_ent, "r--", label="entrenamiento"); plt.plot(err_val, "b-", label="validación")
plt.axvline(mejor_epoca, color="k", ls=":", label=f"mejor modelo (época {mejor_epoca})")
plt.xlabel("Época"); plt.ylabel("RMSE"); plt.ylim(0, 4); plt.legend(); plt.title("Parada temprana"); plt.show()
```

### ¿Cuál usar?

* Casi siempre es preferible **algo de regularización** a ninguna: evita la regresión lineal "pura".
* **Ridge** es un buen punto de partida.
* Si sospechas que solo unas pocas características son útiles, **Lasso** o **Elastic Net**.
* **Elastic Net** en lugar de Lasso cuando $p > n$ o hay grupos de variables correlacionadas.

## 9.7 Métricas para evaluar una regresión

Las métricas responden dos preguntas distintas y conviene reportar ambas: **¿cuánto me equivoco?** (en unidades de $y$) y **¿qué tanto explico?** (en términos relativos).

| Métrica | Fórmula | Unidades | Interpretación |
|---|---|---|---|
| **MAE** | $\frac1n\sum\lvert y_i-\hat y_i\rvert$ | las de $y$ | Error "típico"; robusta a atípicos |
| **MSE** | $\frac1n\sum(y_i-\hat y_i)^2$ | $y^2$ | Difícil de interpretar; penaliza errores grandes |
| **RMSE** | $\sqrt{\text{MSE}}$ | las de $y$ | Como el MAE, pero castiga más los errores grandes |
| **MAPE** | $\frac1n\sum\left\lvert\frac{y_i-\hat y_i}{y_i}\right\rvert$ | % | Error relativo; inestable si $y\approx0$ |
| **$R^2$** | $1-\frac{\sum(y_i-\hat y_i)^2}{\sum(y_i-\bar y)^2}$ | — | Proporción de varianza explicada frente a predecir la media |
| **$R^2$ ajustado** | $1-\frac{(1-R^2)(n-1)}{n-k-1}$ | — | Penaliza el número $k$ de predictores |
| **NRMSE** | $\text{RMSE}/\text{sd}(y)$ | — | Error relativo a la dispersión natural de $y$ |

Notas importantes:

* Siempre $\text{MAE}\le\text{RMSE}$. Si el RMSE es mucho mayor que el MAE, hay **pocos errores muy grandes**.
* Con intercepto y evaluado en entrenamiento, $R^2 = \text{corr}(y,\hat y)^2\in[0,1]$. Pero en **prueba** puede ser **negativo**: el modelo es peor que predecir siempre la media.
* $R^2$ no dice nada sobre la magnitud del error ni sobre si el modelo está bien especificado.
* Para $n$ grande, $\text{NRMSE}\approx\sqrt{1-R^2}$.

```python
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

def reporte_regresion(y_real, y_pred, k):
    n = len(y_real)
    r2 = r2_score(y_real, y_pred)
    rmse = root_mean_squared_error(y_real, y_pred)
    return pd.Series({
        "MAE": mean_absolute_error(y_real, y_pred),
        "RMSE": rmse,
        "MAPE (%)": 100 * mean_absolute_percentage_error(y_real, y_pred),
        "R²": r2,
        "R² ajustado": 1 - (1 - r2) * (n - 1) / (n - k - 1),
        "NRMSE": rmse / np.std(y_real),
    })

reg_ridge = make_pipeline(prep, RidgeCV(alphas=np.logspace(-2, 3, 30))).fit(X_c_ent, y_c_ent)
k = len(reg_ridge[0].get_feature_names_out())
pd.DataFrame({"entrenamiento": reporte_regresion(y_c_ent, reg_ridge.predict(X_c_ent), k),
              "prueba": reporte_regresion(y_c_pru, reg_ridge.predict(X_c_pru), k)}).round(3)
```

### Un veredicto operativo

Para comunicar resultados a personas no técnicas, ayuda traducir las métricas en un **semáforo**. Los umbrales son convenciones que dependen del problema; una regla razonable para empezar:

* **Verde (confiable):** $R^2_{\text{prueba}}\ge0.70$ y $\text{NRMSE}\le0.50$.
* **Amarillo (usar con cautela):** $0.40\le R^2_{\text{prueba}}<0.70$ o $0.50<\text{NRMSE}\le0.80$.
* **Rojo (no confiable):** $R^2_{\text{prueba}}<0.40$ o $\text{NRMSE}>0.80$.

```python
def semaforo(r2, nrmse):
    if r2 >= 0.70 and nrmse <= 0.50: return "VERDE: el modelo predice bien dentro del dominio observado"
    if r2 < 0.40 or nrmse > 0.80:   return "ROJO: no confiable; replantear variables o modelo"
    return "AMARILLO: usable con cautela"

rep = reporte_regresion(y_c_pru, reg_ridge.predict(X_c_pru), k)
print(f"R² = {rep['R²']:.3f}, MAE = {rep['MAE']:,.0f} USD, RMSE = {rep['RMSE']:,.0f} USD, NRMSE = {rep['NRMSE']:.3f}")
print("Veredicto:", semaforo(rep["R²"], rep["NRMSE"]))
```

> **Importante.** Estas conclusiones valen **dentro del dominio del conjunto de prueba**. Un modelo lineal no garantiza nada al extrapolar: una casa de 10,000 pies² está fuera de los datos y su predicción no es confiable.

## 9.8 Supuestos del modelo lineal y diagnóstico

Para **predecir**, basta con que el modelo generalice bien. Pero para **interpretar** los coeficientes (intervalos de confianza, pruebas de significancia) el modelo lineal clásico supone:

1. **Linealidad:** $\mathbb{E}[y\mid\mathbf{x}]$ es lineal en los parámetros.
2. **Independencia** de los errores (falla, por ejemplo, en series de tiempo).
3. **Homocedasticidad:** varianza constante de los errores, $\text{Var}(\varepsilon\mid\mathbf{x}) = \sigma^2$.
4. **Normalidad** de los errores (para inferencia exacta en muestras pequeñas).
5. **Ausencia de multicolinealidad** severa entre predictores.

Bajo los supuestos 1–3, el **teorema de Gauss-Markov** garantiza que el estimador de mínimos cuadrados es el **mejor estimador lineal insesgado** (de mínima varianza).

### Gráficas de residuos

```python
from scipy import stats

pred_ent = reg.predict(X_c_ent)
res = y_c_ent - pred_ent
fig, ejes = plt.subplots(1, 3, figsize=(16, 4.2))
ejes[0].scatter(pred_ent / 1000, res / 1000, s=6, alpha=0.4); ejes[0].axhline(0, color="r")
ejes[0].set_xlabel("Predicción (miles USD)"); ejes[0].set_ylabel("Residuo (miles USD)"); ejes[0].set_title("Residuos vs. predicción")
ejes[1].hist(res / 1000, bins=50); ejes[1].set_title("Distribución de los residuos")
stats.probplot(res, dist="norm", plot=ejes[2]); ejes[2].set_title("Gráfica Q-Q normal")
plt.tight_layout(); plt.show()
```

Cómo leerlas:

* **Residuos vs. predicción:** debería ser una nube sin forma alrededor de 0. Una **curva** indica no linealidad; un **embudo** (dispersión creciente), heterocedasticidad. En los precios de casas se aprecia un embudo: los errores crecen con el precio. Una transformación $\log(y)$ suele ayudar.
* **Histograma y Q-Q:** si los residuos son normales, los puntos de la Q-Q siguen la diagonal. Colas que se separan indican atípicos o colas pesadas.

### Multicolinealidad: el factor de inflación de la varianza

El **VIF** de la variable $j$ mide cuánto se infla la varianza de su coeficiente por estar correlacionada con las demás: $\text{VIF}_j = 1/(1-R_j^2)$, donde $R_j^2$ es el $R^2$ de regresar $x_j$ sobre las otras características. Regla práctica: VIF > 5–10 indica multicolinealidad preocupante.

```python
num = casas.select_dtypes("number").drop(columns="price")
vif = {}
for col in num.columns:
    otras = num.drop(columns=col)
    r2_j = LinearRegression().fit(otras, num[col]).score(otras, num[col])
    vif[col] = 1 / (1 - r2_j)
pd.Series(vif).sort_values(ascending=False).round(2)
```

### Inferencia sobre los coeficientes

Bajo los supuestos, $\hat{\boldsymbol\theta}\sim\mathcal{N}\big(\boldsymbol\theta,\ \sigma^2(X^TX)^{-1}\big)$. Estimando $\hat\sigma^2 = \frac{1}{n-p-1}\sum e_i^2$, el **error estándar** de cada coeficiente es $\text{EE}(\hat\theta_j) = \sqrt{\hat\sigma^2[(X^TX)^{-1}]_{jj}}$, y el estadístico $t_j = \hat\theta_j/\text{EE}(\hat\theta_j)$ sigue una distribución $t$ con $n-p-1$ grados de libertad. Así se obtienen los $p$-valores que reportan los paquetes estadísticos:

```python
def tabla_inferencia(X, y, nombres):
    Xb = np.c_[np.ones(len(X)), X]
    n_, p1 = Xb.shape
    theta = np.linalg.lstsq(Xb, y, rcond=None)[0]
    resid = y - Xb @ theta
    sigma2 = resid @ resid / (n_ - p1)
    ee = np.sqrt(sigma2 * np.diag(np.linalg.inv(Xb.T @ Xb)))
    t = theta / ee
    p = 2 * stats.t.sf(np.abs(t), df=n_ - p1)
    lim = stats.t.ppf(0.975, df=n_ - p1) * ee
    return pd.DataFrame({"coef": theta, "error est.": ee, "t": t, "p-valor": p,
                         "IC95% inf": theta - lim, "IC95% sup": theta + lim}, index=["intercepto"] + list(nombres))

X_inf = StandardScaler().fit_transform(X_d)
tabla_inferencia(X_inf, y_d.values, X_d.columns).round(3)
```

Los coeficientes cuyo intervalo de confianza contiene al 0 (p-valor > 0.05) no son estadísticamente distinguibles de cero con estos datos. Fíjate en `s1` y `s2`: coeficientes grandes y de signo opuesto con errores estándar enormes. Es el síntoma típico de **multicolinealidad** (s1 y s2 están muy correlacionadas): el modelo no puede separar sus efectos. Ridge lo estabilizaría.

> **Predecir no es explicar.** Un coeficiente significativo indica **asociación**, no **causalidad**. Para afirmar que "aumentar $x$ causa un aumento en $y$" hacen falta experimentos o métodos de inferencia causal.

## Resumen

* La regresión lineal minimiza el MSE. La **ecuación normal** $\hat{\boldsymbol\theta}=(X^TX)^{-1}X^T\mathbf{y}$ lo hace de forma exacta: geométricamente, $\hat{\mathbf{y}}$ es la proyección ortogonal de $\mathbf{y}$ sobre el espacio de las columnas de $X$.
* Si hay multicolinealidad perfecta, $X^TX$ no es invertible: pseudoinversa o regularización.
* El **descenso de gradiente** (por lotes, estocástico, por minilotes) es la alternativa iterativa; requiere escalar y elegir la tasa de aprendizaje.
* La **regresión polinomial** es regresión lineal sobre características polinomiales; las **curvas de aprendizaje** diagnostican sub/sobreajuste.
* **Ridge** ($\ell_2$) encoge, **Lasso** ($\ell_1$) selecciona, **Elastic Net** combina; la **parada temprana** regulariza métodos iterativos. Elige $\alpha$ con validación cruzada.
* Reporta métricas absolutas (MAE, RMSE) y relativas ($R^2$, NRMSE).
* Para interpretar coeficientes, verifica los supuestos con gráficas de residuos y el VIF.

## Ejercicios

1. ¿Qué algoritmo de regresión lineal usarías con un millón de características? ¿Y con un millón de instancias y 20 características?
2. Si las características tienen escalas muy distintas, ¿qué algoritmos sufren y cómo? ¿La ecuación normal también?
3. ¿Puede el descenso de gradiente quedar atrapado en un mínimo local con una regresión logística o lineal?
4. ¿Llegan todos los algoritmos de descenso de gradiente al mismo modelo si se ejecutan suficiente tiempo?
5. Con descenso por lotes, el error de validación sube de forma sostenida en cada época. ¿Qué ocurre y cómo lo arreglas?
6. Demuestra que con un intercepto en el modelo, la suma de los residuos de mínimos cuadrados es cero. (Pista: ecuaciones normales).
7. ¿Por qué Ridge resuelve el problema de la trampa de las dummies?
8. **Práctica.** Implementa descenso de gradiente por lotes con **parada temprana** y **regularización $\ell_2$** solo con NumPy, y aplícalo a los datos de diabetes. Compara con `Ridge`.
9. **Práctica.** Con los datos de Saratoga, ajusta Ridge sobre $\log(\text{precio})$ usando `TransformedTargetRegressor`. ¿Mejora la gráfica de residuos vs. predicción?
10. **Práctica.** Con `data/vinos/T_train_final_objetivo.csv` y `T_test_final_objetivo.csv` (tablas ya preprocesadas), compara MCO, Ridge, Lasso y Elastic Net y emite un veredicto con el semáforo.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. Con un millón de características: descenso de gradiente (estocástico o por minilotes). Con 20 características: la ecuación normal o la SVD son perfectas.
2. Las variantes del descenso de gradiente convergen mucho más lento (valle alargado). La ecuación normal no sufre; pero los modelos regularizados sí, porque la penalización depende de las escalas.
3. No: la función de costo de ambas es convexa.
4. Si el problema es convexo y la tasa de aprendizaje no es demasiado grande, todos se acercan al óptimo global; SGD y minilotes oscilan a su alrededor a menos que se reduzca la tasa de aprendizaje.
5. Si también sube el error de entrenamiento, la tasa de aprendizaje es demasiado grande (diverge). Si solo sube el de validación, hay sobreajuste: parada temprana o regularización.
6. La primera ecuación normal (la de la columna de unos) es $\mathbf{1}^T(\mathbf{y}-X\hat{\boldsymbol\theta}) = \sum_i e_i = 0$.
7. Porque $X^TX+\alpha A$ es definida positiva (salvo en la dirección del intercepto, que es invertible por sí sola), aunque $X^TX$ sea singular.
8. El gradiente es $\frac2nX^T(X\boldsymbol\theta-\mathbf{y}) + \frac{2\alpha}{n}A\boldsymbol\theta$.
9. El embudo de heterocedasticidad suele reducirse.
10. Usa `reporte_regresion` y `semaforo`.
</details>
