# Capítulo 11. Regresión logística y regresión softmax

Imagina que tienes una moneda y $n$ personas. Cada una la lanza, y el resultado depende —un poco— de sus características: estatura, edad, ángulo de lanzamiento, longitud de los dedos… Anotas las características de cada persona en una fila $\mathbf{x}_i$ y el resultado en $y_i$ (1 = águila, 0 = sol). Llega una persona nueva: ¿qué **probabilidad** tiene de sacar águila?

Ese es exactamente el problema que resuelve la **regresión logística**: estimar la probabilidad de que una instancia pertenezca a una clase. A pesar de su nombre, es un algoritmo de **clasificación**, y uno de los más usados en la práctica: en medicina, finanzas (riesgo de crédito), mercadotecnia (probabilidad de compra) y como pieza básica de las redes neuronales.

En este capítulo:

* veremos por qué la regresión lineal no sirve para clasificar;
* estudiaremos la función logística, las *odds* y la interpretación de los coeficientes;
* derivaremos la función de costo (**entropía cruzada**) a partir de la **máxima verosimilitud**, y su gradiente;
* implementaremos la regresión logística desde cero y la compararemos con scikit-learn;
* veremos fronteras de decisión, regularización y el problema de la separación perfecta;
* generalizaremos a varias clases con la **regresión softmax**.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 11.1 ¿Por qué no usar regresión lineal?

Podríamos intentar ajustar una recta a etiquetas 0/1 y clasificar como positivo si la predicción supera 0.5. Hay dos problemas:

1. Las "probabilidades" pueden salir **menores que 0 o mayores que 1**.
2. La recta es muy **sensible a puntos lejanos**: unos cuantos casos extremos, perfectamente clasificables, mueven la recta y estropean la frontera.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

rng = np.random.default_rng(0)
x = np.r_[rng.normal(2, 0.8, 40), rng.normal(5, 0.8, 40)].reshape(-1, 1)
y = np.r_[np.zeros(40), np.ones(40)]
x_ext = np.r_[x, [[14], [15], [16]]]; y_ext = np.r_[y, [1, 1, 1]]   # tres positivos "muy obvios"

malla = np.linspace(-1, 17, 400).reshape(-1, 1)
fig, ejes = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
for eje, (xx, yy, titulo) in zip(ejes, [(x, y, "Datos originales"), (x_ext, y_ext, "Con tres positivos lejanos")]):
    lin = LinearRegression().fit(xx, yy); log = LogisticRegression().fit(xx, yy)
    eje.scatter(xx, yy, c=yy, cmap="coolwarm", s=18, zorder=3)
    eje.plot(malla, lin.predict(malla), "g-", label="regresión lineal")
    eje.plot(malla, log.predict_proba(malla)[:, 1], "k-", label="regresión logística")
    eje.axhline(0.5, color="gray", ls=":")
    eje.axvline((0.5 - lin.intercept_) / lin.coef_[0], color="g", ls="--", lw=1)
    eje.axvline(-log.intercept_[0] / log.coef_[0, 0], color="k", ls="--", lw=1)
    eje.set_ylim(-0.4, 1.4); eje.set_title(titulo); eje.legend(loc="upper left")
plt.tight_layout(); plt.show()
```

Con los tres puntos lejanos, la frontera de la regresión lineal (línea verde punteada) se desplaza y empieza a clasificar mal casos que antes acertaba; la frontera logística (negra) apenas se mueve. Necesitamos un modelo cuya salida esté en $[0,1]$ y que no se deje arrastrar por los casos fáciles.

## 11.2 La función logística

La **función logística** (o **sigmoide**) es

$$\sigma(t) = \frac{1}{1 + e^{-t}}.$$

```python
t = np.linspace(-10, 10, 400)
sig = 1 / (1 + np.exp(-t))
plt.plot(t, sig, lw=2)
plt.axhline(0.5, color="gray", ls=":"); plt.axvline(0, color="gray", ls=":")
plt.title(r"$\sigma(t) = 1/(1+e^{-t})$"); plt.xlabel("t"); plt.show()
```

Sus propiedades más importantes:

* $0 < \sigma(t) < 1$ para todo $t$: **convierte cualquier número real en una probabilidad**.
* $\sigma(0) = 0.5$; $\sigma(t)\to1$ cuando $t\to\infty$ y $\sigma(t)\to0$ cuando $t\to-\infty$.
* Simetría: $\sigma(-t) = 1 - \sigma(t)$.
* Su derivada es particularmente elegante: $\sigma'(t) = \sigma(t)\big(1-\sigma(t)\big)$.

*Demostración de la derivada.* $\sigma'(t) = \frac{e^{-t}}{(1+e^{-t})^2} = \frac{1}{1+e^{-t}}\cdot\frac{e^{-t}}{1+e^{-t}} = \sigma(t)\,(1-\sigma(t))$. $\blacksquare$

## 11.3 El modelo

La regresión logística calcula una suma ponderada de las características (como la regresión lineal), pero en lugar de devolverla directamente, la pasa por la sigmoide:

$$\hat p = h_{\boldsymbol\theta}(\mathbf{x}) = \sigma(\boldsymbol\theta^T\mathbf{x}) = \sigma(\theta_0 + \theta_1x_1 + \cdots + \theta_px_p).$$

$\hat p$ es la probabilidad estimada de que la instancia sea positiva. La predicción es

$$\hat y = \begin{cases}1 & \text{si } \hat p\ge0.5\ \Longleftrightarrow\ \boldsymbol\theta^T\mathbf{x}\ge0,\\ 0 & \text{si no.}\end{cases}$$

Por tanto, la **frontera de decisión** $\boldsymbol\theta^T\mathbf{x} = 0$ es un **hiperplano**: la regresión logística es un **clasificador lineal**. (Con un umbral distinto de 0.5 la frontera sigue siendo un hiperplano, paralelo al anterior).

### *Odds* y *log-odds*: interpretar los coeficientes

Las **probabilidades a favor** (*odds*) de un evento son $\frac{p}{1-p}$: si $p = 0.8$, las *odds* son 4 (4 a 1). Despejando de $p = \sigma(t)$ se obtiene la función inversa de la sigmoide, el **logit**:

$$t = \log\frac{p}{1-p} = \boldsymbol\theta^T\mathbf{x}.$$

Es decir, la regresión logística supone que el **logaritmo de las *odds*** es una función **lineal** de las características. Esto da una interpretación precisa de los coeficientes:

> Al aumentar $x_j$ en una unidad (con las demás fijas), el log-odds aumenta $\theta_j$, es decir, **las *odds* se multiplican por $e^{\theta_j}$** (la **razón de momios**, *odds ratio*).

Si $\theta_j = 0.7$, cada unidad extra de $x_j$ multiplica las *odds* por $e^{0.7}\approx2$: las duplica.

## 11.4 La función de costo: de la verosimilitud a la entropía cruzada

¿Cómo elegimos $\boldsymbol\theta$? Volvamos a la moneda. Antes de lanzar, el resultado de la persona $i$ es una variable aleatoria $Y_i$ que, dadas sus características, sigue una distribución de **Bernoulli** con probabilidad $p_i = \sigma(\boldsymbol\theta^T\mathbf{x}_i)$:

$$P(Y_i = y_i\mid\mathbf{x}_i) = p_i^{\,y_i}(1-p_i)^{1-y_i}.$$

(Si $y_i=1$ vale $p_i$; si $y_i=0$ vale $1-p_i$). Suponiendo independencia entre personas, la **verosimilitud** de toda la muestra es

$$L(\boldsymbol\theta) = \prod_{i=1}^n p_i^{\,y_i}(1-p_i)^{1-y_i}.$$

El principio de **máxima verosimilitud** propone elegir los $\boldsymbol\theta$ que hacen **más probable** lo que observamos. Como los productos son incómodos y numéricamente inestables, tomamos el logaritmo (que es creciente) y le cambiamos el signo para tener un problema de **minimización**. Promediando:

$$\boxed{J(\boldsymbol\theta) = -\frac{1}{n}\sum_{i=1}^n\Big[y_i\log\hat p_i + (1-y_i)\log(1-\hat p_i)\Big]}$$

Esta es la **pérdida logarítmica** (*log loss*) o **entropía cruzada binaria**. Tiene mucho sentido intuitivo:

* Si $y_i = 1$, la pérdida es $-\log\hat p_i$: cercana a 0 si $\hat p_i\approx1$, y **enorme** si $\hat p_i\approx 0$ (el modelo estaba muy seguro y se equivocó).
* Si $y_i = 0$, la pérdida es $-\log(1-\hat p_i)$, con el comportamiento simétrico.

```python
p = np.linspace(0.001, 0.999, 400)
plt.plot(p, -np.log(p), label="y = 1: pérdida = −log(p̂)")
plt.plot(p, -np.log(1 - p), label="y = 0: pérdida = −log(1−p̂)")
plt.xlabel("Probabilidad estimada p̂"); plt.ylabel("Pérdida"); plt.ylim(0, 5); plt.legend()
plt.title("La entropía cruzada castiga la confianza equivocada"); plt.show()
```

No hay una solución cerrada (no existe un equivalente de la ecuación normal). Pero la función es **convexa**, así que el descenso de gradiente (o métodos más sofisticados como L-BFGS o Newton) encuentra el mínimo global.

### El gradiente

Usando $\sigma' = \sigma(1-\sigma)$ y la regla de la cadena, para una instancia:

$$\frac{\partial}{\partial\theta_j}\Big[-y\log\sigma(t) - (1-y)\log(1-\sigma(t))\Big] = \Big[-y(1-\sigma(t)) + (1-y)\sigma(t)\Big]x_j = \big(\sigma(t) - y\big)x_j.$$

Promediando sobre todas las instancias:

$$\nabla_{\boldsymbol\theta}J = \frac1n X^T\big(\sigma(X\boldsymbol\theta) - \mathbf{y}\big).$$

¡Es la misma forma que el gradiente del MSE en la regresión lineal! (error de predicción × característica), solo que ahora la predicción pasa por la sigmoide.

### ¿Por qué no usar el MSE?

Con la sigmoide, el MSE deja de ser convexo (tiene mesetas donde el gradiente casi se anula) y castiga poco las predicciones muy confiadas y erróneas. La entropía cruzada, además de convexa, es la que se obtiene de forma natural por máxima verosimilitud.

## 11.5 Implementación desde cero

Usemos el conjunto de **billetes**: cuatro características extraídas de imágenes (varianza, asimetría y curtosis de la transformada *wavelet*, y entropía) para decidir si un billete es auténtico (0) o falso (1).

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

billetes = pd.read_csv("data/billetes/data_banknote_authentication.csv")
Xb = billetes.drop(columns="class")
yb = billetes["class"].values
Xb_ent, Xb_pru, yb_ent, yb_pru = train_test_split(Xb, yb, test_size=0.25, stratify=yb, random_state=0)

esc = StandardScaler().fit(Xb_ent)
Z_ent, Z_pru = esc.transform(Xb_ent), esc.transform(Xb_pru)
billetes.head()
```

```python
def sigmoide(t):
    return 1 / (1 + np.exp(-t))

def entropia_cruzada(theta, X, y, eps=1e-12):
    p = np.clip(sigmoide(X @ theta), eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def logistica_gd(X, y, eta=0.5, n_iter=2000, alpha=0.0):
    Xb_ = np.c_[np.ones(len(X)), X]
    theta = np.zeros(Xb_.shape[1]); historia = []
    for _ in range(n_iter):
        grad = Xb_.T @ (sigmoide(Xb_ @ theta) - y) / len(y)
        grad[1:] += alpha * theta[1:] / len(y)          # regularización ℓ2 (sin el intercepto)
        theta -= eta * grad
        historia.append(entropia_cruzada(theta, Xb_, y))
    return theta, historia

theta_mano, hist = logistica_gd(Z_ent, yb_ent, alpha=1.0)
plt.plot(hist); plt.yscale("log"); plt.xlabel("Iteración"); plt.ylabel("Entropía cruzada")
plt.title("Convergencia del descenso de gradiente"); plt.show()

pred_mano = (sigmoide(np.c_[np.ones(len(Z_pru)), Z_pru] @ theta_mano) >= 0.5).astype(int)
print("θ (desde cero):", theta_mano.round(3))
print(f"Exactitud en prueba (desde cero): {(pred_mano == yb_pru).mean():.4f}")
```

Comparemos con scikit-learn. En `LogisticRegression` la regularización $\ell_2$ está **activada por defecto** y se controla con `C` $= 1/\alpha$ (cuanto **menor** es `C`, **más** regularización):

```python
log_sk = LogisticRegression(C=1.0).fit(Z_ent, yb_ent)
print("θ (scikit-learn):", np.r_[log_sk.intercept_, log_sk.coef_[0]].round(3))
print(f"Exactitud en prueba (scikit-learn): {log_sk.score(Z_pru, yb_pru):.4f}")
```

Los coeficientes no son idénticos (scikit-learn usa otro optimizador y escala la penalización de forma ligeramente distinta) pero son muy parecidos y el desempeño es el mismo.

### Interpretación de los coeficientes

```python
coefs = pd.DataFrame({"coeficiente (por 1 desv. est.)": log_sk.coef_[0],
                      "odds ratio": np.exp(log_sk.coef_[0])}, index=Xb.columns)
coefs.round(3)
```

Como las variables están estandarizadas, cada coeficiente indica el efecto de aumentar la variable **una desviación estándar**. Por ejemplo, el coeficiente de `variance` es muy negativo: al aumentar una desviación estándar la varianza de la imagen, las *odds* de que el billete sea falso se multiplican por un factor muy pequeño (casi se anulan). Las imágenes de los billetes auténticos tienen más varianza (más detalle).

## 11.6 Fronteras de decisión

Visualicemos la frontera en 2D, usando solo dos características de los billetes:

```python
dos = ["variance", "skewness"]
m2 = LogisticRegression().fit(Xb_ent[dos], yb_ent)

x0, x1 = np.meshgrid(np.linspace(-8, 8, 300), np.linspace(-15, 15, 300))
malla2 = pd.DataFrame(np.c_[x0.ravel(), x1.ravel()], columns=dos)
prob = m2.predict_proba(malla2)[:, 1].reshape(x0.shape)

plt.figure(figsize=(8, 6))
cs = plt.contourf(x0, x1, prob, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.6)
plt.contour(x0, x1, prob, levels=[0.5], colors="k", linewidths=2)
plt.scatter(Xb_ent["variance"], Xb_ent["skewness"], c=yb_ent, cmap="RdBu_r", edgecolor="k", s=14)
plt.colorbar(cs, label="P(falso)"); plt.xlabel("variance"); plt.ylabel("skewness")
plt.title("Frontera de decisión (línea negra: P = 0.5)"); plt.show()
```

Las curvas de nivel de la probabilidad son **rectas paralelas**: cada una corresponde a un umbral distinto. Lejos de la frontera el modelo está muy seguro; cerca, duda.

### Fronteras no lineales

La regresión logística es lineal… en las características que le damos. Igual que con la regresión polinomial, si añadimos características polinomiales, la frontera puede curvarse:

```python
from sklearn.datasets import make_moons
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.inspection import DecisionBoundaryDisplay

X_lunas, y_lunas = make_moons(n_samples=300, noise=0.2, random_state=0)
fig, ejes = plt.subplots(1, 3, figsize=(16, 4.3))
for eje, grado in zip(ejes, [1, 3, 10]):
    m = make_pipeline(PolynomialFeatures(grado), StandardScaler(), LogisticRegression(C=10, max_iter=5000)).fit(X_lunas, y_lunas)
    DecisionBoundaryDisplay.from_estimator(m, X_lunas, response_method="predict_proba", cmap="RdBu_r", alpha=0.5, ax=eje)
    eje.scatter(X_lunas[:, 0], X_lunas[:, 1], c=y_lunas, cmap="RdBu_r", edgecolor="k", s=14)
    eje.set_title(f"Grado {grado}: exactitud de entrenamiento {m.score(X_lunas, y_lunas):.2f}")
plt.tight_layout(); plt.show()
```

## 11.7 Regularización y separación perfecta

Si las clases son **perfectamente separables** por un hiperplano, la verosimilitud puede hacerse tan cercana a 1 como queramos **escalando** $\boldsymbol\theta$: multiplicar los coeficientes por 10 vuelve la sigmoide más empinada y las probabilidades más extremas. Sin regularización, el óptimo está en el infinito: los coeficientes **divergen** y el optimizador nunca converge. La regularización resuelve el problema, al castigar coeficientes grandes.

```python
X_sep = np.r_[rng.normal(-2, 0.5, (30, 1)), rng.normal(2, 0.5, (30, 1))]
y_sep = np.r_[np.zeros(30), np.ones(30)]
for C in [0.01, 1, 100, 1e4, np.inf]:
    m = LogisticRegression(C=C, max_iter=10_000).fit(X_sep, y_sep)
    print(f"C = {C:>8}: coeficiente = {m.coef_[0, 0]:8.2f}")
```

El coeficiente crece sin parar a medida que relajamos la regularización. Con `C=np.inf` (sin regularización) el óptimo teórico está en el infinito: el valor que vemos es simplemente donde el optimizador decidió detenerse (por su tolerancia), y las probabilidades que da son casi exactamente 0 o 1, una sobreconfianza injustificada. En scikit-learn:

* `C` controla la fuerza de la regularización ($C = 1/\alpha$).
* `l1_ratio` elige la mezcla de penalizaciones: 0 para $\ell_2$ (Ridge, por defecto), 1 para $\ell_1$ (Lasso), intermedio para Elastic Net (estas dos requieren `solver="saga"`).

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score

Xc, yc = load_breast_cancer(return_X_y=True)
for nombre, modelo in [
    ("ℓ2, C=1", LogisticRegression(C=1, max_iter=5000)),
    ("ℓ1, C=0.1", LogisticRegression(C=0.1, l1_ratio=1, solver="saga", max_iter=20_000)),
    ("ℓ1, C=0.02", LogisticRegression(C=0.02, l1_ratio=1, solver="saga", max_iter=20_000)),
]:
    pipe = make_pipeline(StandardScaler(), modelo).fit(Xc, yc)
    no_cero = np.sum(np.abs(pipe[-1].coef_) > 1e-6)
    print(f"{nombre:<11} exactitud (VC) = {cross_val_score(pipe, Xc, yc, cv=10).mean():.4f}, "
          f"variables usadas: {no_cero} de 30")
```

Con penalización $\ell_1$ fuerte, el modelo usa solo unas pocas de las 30 variables con una exactitud casi igual: un modelo mucho más simple de explicar a un médico.

`LogisticRegressionCV` elige `C` por validación cruzada:

```python
from sklearn.linear_model import LogisticRegressionCV

lcv = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=20, cv=5, max_iter=5000)).fit(Xc, yc)
print(f"C elegido: {lcv[-1].C_[0]:.4f}")
```

## 11.8 Regresión softmax: varias clases

La regresión logística se generaliza directamente a $K$ clases, sin combinar clasificadores binarios: es la **regresión softmax** o **regresión logística multinomial**. Para una instancia $\mathbf{x}$:

1. Se calcula una **puntuación** por clase, cada una con su propio vector de parámetros: $s_k(\mathbf{x}) = \boldsymbol\theta^{(k)T}\mathbf{x}$. Los vectores se guardan como filas de una matriz $\Theta$.
2. Las puntuaciones (llamadas *logits*) se convierten en probabilidades con la **función softmax**:

$$\hat p_k = \sigma(\mathbf{s}(\mathbf{x}))_k = \frac{e^{s_k(\mathbf{x})}}{\sum_{j=1}^K e^{s_j(\mathbf{x})}}.$$

La exponencial hace todo positivo y la normalización hace que sumen 1. La clase predicha es la de mayor probabilidad (equivalentemente, la de mayor puntuación). Con $K=2$, softmax se reduce exactamente a la sigmoide.

La función de costo es la **entropía cruzada** general:

$$J(\Theta) = -\frac1n\sum_{i=1}^n\sum_{k=1}^K y_k^{(i)}\log\hat p_k^{(i)},$$

donde $y_k^{(i)}$ vale 1 si la instancia $i$ es de la clase $k$ y 0 si no. Su gradiente respecto a $\boldsymbol\theta^{(k)}$ es $\frac1n\sum_i(\hat p_k^{(i)} - y_k^{(i)})\mathbf{x}^{(i)}$: otra vez "error × característica".

> **De dónde viene el nombre "entropía cruzada".** En teoría de la información, la entropía cruzada $H(p,q) = -\sum_k p_k\log q_k$ mide cuántos bits (o nats) necesitas, en promedio, para codificar eventos que siguen la distribución $p$ usando un código optimizado para $q$. Es mínima cuando $q = p$. Minimizarla empuja a las probabilidades estimadas hacia las verdaderas.

```python
def softmax(S):
    S = S - S.max(axis=1, keepdims=True)         # truco de estabilidad numérica: no cambia el resultado
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)

print(softmax(np.array([[2.0, 1.0, 0.1], [1000.0, 1001.0, 999.0]])).round(4))
```

### Ejemplo: las tres especies de iris

```python
iris = pd.read_csv("data/iris_dataset.csv")
X_iris = iris[["PetalLength", "PetalWidth"]]
y_iris = iris["Class"]

softmax_reg = LogisticRegression(C=30).fit(X_iris, y_iris)
flor = pd.DataFrame([[5.0, 2.0]], columns=X_iris.columns)
print("Clases:", softmax_reg.classes_)
print("Probabilidades para una flor con pétalo 5 cm × 2 cm:", softmax_reg.predict_proba(flor).round(3))
print("Predicción:", softmax_reg.predict(flor))
```

```python
x0, x1 = np.meshgrid(np.linspace(0.5, 7.5, 400), np.linspace(0, 2.8, 300))
malla_iris = pd.DataFrame(np.c_[x0.ravel(), x1.ravel()], columns=X_iris.columns)
probas = softmax_reg.predict_proba(malla_iris)
clase = probas.argmax(axis=1).reshape(x0.shape)

plt.figure(figsize=(9, 5))
plt.contourf(x0, x1, clase, alpha=0.25, cmap="viridis")
cs = plt.contour(x0, x1, probas[:, 1].reshape(x0.shape), levels=[0.1, 0.3, 0.5, 0.7, 0.9], cmap="Greens")
plt.clabel(cs, fontsize=8)
for i, especie in enumerate(softmax_reg.classes_):
    sub = iris[iris["Class"] == especie]
    plt.scatter(sub["PetalLength"], sub["PetalWidth"], label=especie, s=18, edgecolor="k")
plt.xlabel("Largo del pétalo (cm)"); plt.ylabel("Ancho del pétalo (cm)")
plt.title("Regresión softmax: regiones de decisión y curvas de P(versicolor)"); plt.legend(); plt.show()
```

Las fronteras entre cada par de clases son **rectas**, y las tres se encuentran en un punto donde las tres probabilidades valen 1/3. Las curvas verdes muestran la probabilidad de *versicolor*.

### Un ejemplo completo: los pingüinos

Integremos todo lo aprendido en el libro con un *pipeline* completo de clasificación multiclase, desde datos crudos hasta la interpretación:

```python
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

ping = pd.read_csv("data/pinguinos/pinguinos.csv").dropna(subset=["bill_length_mm"])
Xp, yp = ping.drop(columns="species"), ping["species"]
Xp_ent, Xp_pru, yp_ent, yp_pru = train_test_split(Xp, yp, test_size=0.3, stratify=yp, random_state=1)

prep = make_column_transformer(
    (StandardScaler(), make_column_selector(dtype_include="number")),
    (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
     make_column_selector(dtype_exclude="number")),
    verbose_feature_names_out=False,
)
modelo_p = make_pipeline(prep, LogisticRegressionCV(Cs=10, cv=5, max_iter=5000)).fit(Xp_ent, yp_ent)
print(classification_report(yp_pru, modelo_p.predict(Xp_pru), digits=3))
ConfusionMatrixDisplay.from_estimator(modelo_p, Xp_pru, yp_pru, cmap="Blues"); plt.grid(False); plt.show()
```

```python
coefs_p = pd.DataFrame(modelo_p[-1].coef_.T, index=modelo_p[0].get_feature_names_out(), columns=modelo_p[-1].classes_)
coefs_p.round(2)
```

Cada columna es el vector $\boldsymbol\theta^{(k)}$ de una especie. Un coeficiente positivo grande indica que la variable aumenta la puntuación de esa especie frente a las demás. Por ejemplo, la longitud del pico favorece a *Chinstrap* y *Gentoo* frente a *Adelie*, y la profundidad del pico distingue a *Gentoo* (picos poco profundos).

## Resumen

* La regresión logística modela la **probabilidad** de la clase positiva como $\sigma(\boldsymbol\theta^T\mathbf{x})$; su frontera de decisión es un **hiperplano**.
* Supone que el **log-odds** es lineal: $e^{\theta_j}$ es la **razón de momios** asociada a $x_j$.
* Se entrena **maximizando la verosimilitud** de Bernoulli, que equivale a minimizar la **entropía cruzada**; esta es convexa y su gradiente es $\frac1nX^T(\sigma(X\boldsymbol\theta)-\mathbf{y})$.
* En scikit-learn está regularizada por defecto (`C` = $1/\alpha$); la regularización también resuelve la **separación perfecta**. `l1_ratio=1` produce modelos dispersos.
* Con características polinomiales puede trazar fronteras curvas.
* La **regresión softmax** generaliza a $K$ clases con la función softmax y la entropía cruzada; es la última capa de casi todas las redes neuronales de clasificación.

## Ejercicios

1. Demuestra que $\sigma(-t) = 1-\sigma(t)$ y que la inversa de la sigmoide es el logit.
2. Un modelo de riesgo crediticio tiene coeficiente 0.04 para "edad" (en años). ¿Cómo cambian las *odds* de impago al aumentar la edad 10 años?
3. Deriva el gradiente de la entropía cruzada binaria paso a paso para una instancia.
4. ¿Por qué la regresión logística sin regularización falla con clases perfectamente separables? ¿Qué pasa con sus probabilidades?
5. Demuestra que la softmax con $K=2$ es la sigmoide aplicada a $s_1 - s_2$.
6. **Práctica.** Implementa la regresión softmax con descenso de gradiente por lotes y **parada temprana** solo con NumPy, y pruébala con el conjunto `data/iris_dataset.csv`.
7. **Práctica.** Con `load_breast_cancer`, compara regresión logística con penalización $\ell_1$ y $\ell_2$ para valores de `C` entre $10^{-3}$ y $10^2$. Grafica el número de variables usadas y la exactitud (VC) en función de `C`.
8. **Práctica.** Con los billetes, ¿cuál es la característica más útil? Compara la exactitud usando cada una por separado.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. $\sigma(-t) = \frac{1}{1+e^{t}} = \frac{e^{-t}}{e^{-t}+1} = 1-\sigma(t)$. Si $p = \sigma(t)$, entonces $e^{-t} = \frac{1-p}{p}$, así que $t = \log\frac{p}{1-p}$.
2. Se multiplican por $e^{0.4}\approx1.49$: aumentan casi 50%.
3. Ver la sección 11.4.
4. Porque la verosimilitud siempre puede aumentar escalando $\boldsymbol\theta$: no hay un máximo finito. Las probabilidades se vuelven 0 y 1 exactos (sobreconfianza).
5. $\frac{e^{s_1}}{e^{s_1}+e^{s_2}} = \frac{1}{1+e^{-(s_1-s_2)}} = \sigma(s_1-s_2)$.
6. El gradiente es $\frac1nX^T(\hat P - Y)$ con $Y$ en one-hot.
7. Con $\ell_1$ el número de variables crece con `C`; con $\ell_2$ siempre se usan las 30.
8. `variance` es, por mucho, la más informativa.
</details>
