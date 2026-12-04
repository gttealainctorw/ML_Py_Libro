# Capítulo 18. Introducción a las redes neuronales artificiales

Los pájaros nos inspiraron a volar, la bardana inspiró el velcro y la naturaleza ha inspirado muchísimos otros inventos. Era lógico mirar la arquitectura del cerebro para construir máquinas inteligentes. Esa es la idea original de las **redes neuronales artificiales** (RNA): modelos de aprendizaje automático inspirados en las redes de neuronas biológicas. Con el tiempo se han alejado bastante de su inspiración biológica (los aviones tampoco aletean), pero el nombre se quedó.

Las RNA son el núcleo del **aprendizaje profundo** (*deep learning*): son versátiles, potentes y escalables, ideales para tareas enormes y complejas como clasificar miles de millones de imágenes, reconocer voz, traducir idiomas o generar texto. Este capítulo cierra el libro de aprendizaje automático y sirve de puente hacia el libro de **aprendizaje profundo**.

En este capítulo:

* recorreremos la evolución de la **neurona artificial** al **perceptrón**, y veremos su gran limitación (el problema XOR);
* entenderemos el **perceptrón multicapa** (MLP), las **funciones de activación** y el **teorema de aproximación universal**;
* derivaremos e implementaremos la **retropropagación** desde cero con NumPy;
* entrenaremos MLP de clasificación y regresión con scikit-learn;
* y daremos un vistazo a Keras, la herramienta que usaremos en el libro de aprendizaje profundo.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 18.1 De las neuronas biológicas a las artificiales

Una neurona biológica recibe señales eléctricas de otras neuronas a través de sus **dendritas**; si la suma de estímulos supera cierto umbral en un intervalo breve, "dispara" un impulso por su **axón**, que llega a otras neuronas a través de las **sinapsis**. Cada neurona es sencilla, pero miles de millones de ellas, conectadas por billones de sinapsis, producen comportamientos muy complejos.

En 1943, McCulloch y Pitts propusieron un modelo muy simplificado: una neurona con entradas y salida **binarias** que se activa cuando un número suficiente de entradas está activo. Mostraron que redes de estas neuronas pueden calcular cualquier proposición lógica.

### La unidad lógica con umbral y el perceptrón

En 1957, Frank Rosenblatt inventó el **perceptrón**, basado en una neurona llamada **unidad lógica con umbral** (TLU): las entradas y la salida son números, cada conexión tiene un **peso**, y la neurona calcula una función lineal seguida de una función escalón:

$$z = \mathbf{w}^T\mathbf{x} + b,\qquad h_{\mathbf{w},b}(\mathbf{x}) = \operatorname{escalón}(z) = \begin{cases}1 & z\ge0\\0 & z<0\end{cases}$$

Se parece mucho a la regresión logística, pero con un escalón en lugar de la sigmoide: es un **clasificador lineal binario**. Un perceptrón es una capa de TLU, todas conectadas a todas las entradas (una **capa densa** o **totalmente conectada**).

### La regla de aprendizaje del perceptrón

Rosenblatt se inspiró en la **regla de Hebb** ("las neuronas que se disparan juntas se conectan"). Para cada instancia de entrenamiento, se hace la predicción y se ajustan los pesos para reducir el error:

$$w_j\leftarrow w_j + \eta\,(y - \hat y)\,x_j,\qquad b\leftarrow b+\eta\,(y-\hat y).$$

Si la predicción es correcta, no cambia nada. Si predijo 0 y era 1, los pesos se mueven hacia $\mathbf{x}$; si predijo 1 y era 0, se alejan.

```python
class PerceptronDesdeCero:
    def __init__(self, eta=0.1, epocas=50):
        self.eta, self.epocas = eta, epocas

    def fit(self, X, y):
        self.w, self.b, self.errores = np.zeros(X.shape[1]), 0.0, []
        for _ in range(self.epocas):
            errores = 0
            for xi, yi in zip(X, y):
                ajuste = self.eta * (yi - self.predict(xi))
                self.w += ajuste * xi; self.b += ajuste
                errores += int(ajuste != 0)
            self.errores.append(errores)
            if errores == 0:
                break
        return self

    def predict(self, X):
        return (np.dot(X, self.w) + self.b >= 0).astype(int)

iris = pd.read_csv("data/iris_dataset.csv")
iris2 = iris[iris["Class"].isin(["Iris-setosa", "Iris-versicolor"])]
X_p = iris2[["PetalLength", "PetalWidth"]].to_numpy()
y_p = (iris2["Class"] == "Iris-setosa").astype(int).to_numpy()

perc = PerceptronDesdeCero().fit(X_p, y_p)
print("Errores por época:", perc.errores)
print("Pesos:", perc.w.round(3), " sesgo:", round(perc.b, 3))
```

El **teorema de convergencia del perceptrón** garantiza que, si los datos son **linealmente separables**, el algoritmo encuentra un hiperplano separador en un número finito de pasos. scikit-learn tiene la clase `Perceptron` (equivalente a `SGDClassifier(loss="perceptron", learning_rate="constant", eta0=1, penalty=None)`).

### El invierno de la IA: el problema XOR

En 1969, Minsky y Papert señalaron las graves limitaciones de los perceptrones: al ser clasificadores lineales, no pueden resolver problemas tan triviales como la función **O exclusivo** (XOR), cuyos puntos positivos $(0,1)$ y $(1,0)$ no se pueden separar de $(0,0)$ y $(1,1)$ con una recta. Muchos investigadores abandonaron las redes neuronales durante años.

```python
from sklearn.linear_model import Perceptron

X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_xor = np.array([0, 1, 1, 0])
p_xor = Perceptron(max_iter=1000, random_state=0).fit(X_xor, y_xor)
print("Perceptrón en XOR, predicciones:", p_xor.predict(X_xor), " exactitud:", p_xor.score(X_xor, y_xor))
```

La solución resultó ser **apilar** perceptrones. Con una capa intermedia, el XOR se resuelve fácilmente: por ejemplo, una neurona calcula "$x_1$ O $x_2$", otra "$x_1$ Y $x_2$", y la salida calcula "O y no Y".

```python
escalon = lambda z: (z >= 0).astype(int)
def red_xor(X):
    o_logico = escalon(X @ np.array([1, 1]) - 0.5)      # x1 OR x2
    y_logico = escalon(X @ np.array([1, 1]) - 1.5)      # x1 AND x2
    return escalon(o_logico - y_logico - 0.5)           # OR y no AND
print("Red de dos capas en XOR:", red_xor(X_xor))
```

## 18.2 El perceptrón multicapa

Un **perceptrón multicapa** (MLP) tiene una **capa de entrada**, una o más **capas ocultas** de neuronas, y una **capa de salida**. La señal fluye en un solo sentido (red **de alimentación hacia adelante**, *feedforward*). Cuando tiene muchas capas ocultas, hablamos de una **red neuronal profunda** (DNN).

Cada capa densa calcula, para un lote de instancias $X$ (una por fila):

$$H = \phi(XW + \mathbf{b}),$$

donde $W$ es la matriz de pesos (una columna por neurona), $\mathbf{b}$ el vector de sesgos y $\phi$ la **función de activación**, aplicada elemento a elemento.

### ¿Por qué hacen falta activaciones no lineales?

Si $\phi$ fuera la identidad, apilar capas no serviría de nada: la composición de funciones lineales es lineal. $(XW_1+\mathbf{b}_1)W_2+\mathbf{b}_2 = X(W_1W_2) + (\mathbf{b}_1W_2+\mathbf{b}_2)$, es decir, una sola capa lineal. La **no linealidad** es lo que da poder a las redes profundas.

El escalón tampoco sirve para entrenar con gradientes: su derivada es cero en todas partes. Por eso en 1986 Rumelhart, Hinton y Williams lo reemplazaron por funciones derivables:

```python
z = np.linspace(-5, 5, 400)
activaciones = {
    "escalón": (z >= 0).astype(float),
    "sigmoide σ(z)": 1 / (1 + np.exp(-z)),
    "tanh(z)": np.tanh(z),
    "ReLU: max(0, z)": np.maximum(0, z),
}
derivadas = {
    "escalón": np.zeros_like(z),
    "sigmoide σ(z)": np.exp(-z) / (1 + np.exp(-z)) ** 2,
    "tanh(z)": 1 - np.tanh(z) ** 2,
    "ReLU: max(0, z)": (z > 0).astype(float),
}
fig, ejes = plt.subplots(1, 2, figsize=(14, 4.3))
for nombre in activaciones:
    ejes[0].plot(z, activaciones[nombre], lw=2, label=nombre)
    ejes[1].plot(z, derivadas[nombre], lw=2, label=nombre)
ejes[0].set_title("Funciones de activación"); ejes[1].set_title("Sus derivadas")
ejes[0].legend(); ejes[0].set_ylim(-1.2, 2.2); plt.tight_layout(); plt.show()
```

* **Sigmoide**: salida en $(0,1)$; histórica, pero su derivada es pequeña (máximo 0.25) y se anula en los extremos, lo que frena el aprendizaje en redes profundas (**desvanecimiento del gradiente**).
* **Tangente hiperbólica**: salida en $(-1,1)$, centrada en cero; converge más rápido que la sigmoide.
* **ReLU** (*Rectified Linear Unit*): rapidísima de calcular, no se satura para $z>0$. Es la activación por defecto en las capas ocultas de las redes modernas (y sus variantes: Leaky ReLU, ELU, GELU, Swish…, que veremos en el libro de aprendizaje profundo).

### El teorema de aproximación universal

¿Qué tan expresivo es un MLP? El **teorema de aproximación universal** (Cybenko, 1989; Hornik, 1991) afirma que un MLP con **una sola capa oculta** y una activación no lineal adecuada (sigmoide, ReLU…) puede aproximar **cualquier función continua** en un dominio compacto con la precisión que queramos, si tiene suficientes neuronas.

La intuición con ReLU es sencilla: cada neurona aporta un "quiebre" a una función lineal por tramos. Con suficientes quiebres, aproximamos cualquier curva:

```python
x = np.linspace(-3, 3, 500)
f = lambda t: np.sin(2 * t) + 0.3 * t
objetivo = f(x)
quiebres = np.linspace(-3, 3, 13)
pendientes = np.diff(f(quiebres)) / np.diff(quiebres)       # pendiente de cada tramo
cambios = np.diff(pendientes, prepend=0)                    # cada ReLU aporta un cambio de pendiente
aprox = f(quiebres[0]) + sum(c * np.maximum(0, x - q) for c, q in zip(cambios, quiebres[:-1]))
plt.plot(x, objetivo, lw=3, alpha=0.5, label="función objetivo")
plt.plot(x, aprox, "C3", label="suma de 12 ReLU (12 neuronas ocultas)")
plt.legend(); plt.title("Aproximación universal: una suma de ReLU desplazadas"); plt.show()
```

El teorema dice que la red **existe**, pero no cuántas neuronas necesita, ni cómo encontrar sus pesos. En la práctica, las redes **profundas** (muchas capas con menos neuronas cada una) son mucho más eficientes en parámetros que las redes anchas y poco profundas, porque reutilizan características: las primeras capas detectan patrones simples, y las siguientes los combinan en patrones cada vez más abstractos.

## 18.3 Retropropagación

Entrenar una red es encontrar los pesos que minimizan una función de pérdida $J$, normalmente con **descenso de gradiente**. El reto es calcular $\nabla J$ respecto a **millones** de pesos de forma eficiente. El algoritmo de **retropropagación** (*backpropagation*) lo hace con solo **dos pasadas** por la red: una hacia adelante y una hacia atrás, aplicando sistemáticamente la **regla de la cadena** (es un caso de **diferenciación automática en modo inverso**).

### Derivación para una red con una capa oculta

Consideremos clasificación binaria con una capa oculta, para un lote de $n$ instancias:

$$\underbrace{Z_1 = XW_1+\mathbf{b}_1,\quad H = \operatorname{ReLU}(Z_1)}_{\text{capa oculta}},\qquad\underbrace{\mathbf{z}_2 = HW_2+b_2,\quad\hat{\mathbf{p}} = \sigma(\mathbf{z}_2)}_{\text{capa de salida}},\qquad J = -\frac1n\sum_i\big[y_i\log\hat p_i+(1-y_i)\log(1-\hat p_i)\big].$$

**Pasada hacia adelante**: se calculan y guardan $Z_1, H, \mathbf{z}_2,\hat{\mathbf{p}}$ y $J$.

**Pasada hacia atrás**: se calcula el gradiente de $J$ respecto a cada cantidad intermedia, **de la salida hacia la entrada**, reutilizando el resultado del paso anterior:

1. Salida (sigmoide + entropía cruzada, como en el capítulo 11): $\dfrac{\partial J}{\partial\mathbf{z}_2} = \dfrac1n(\hat{\mathbf{p}}-\mathbf{y}) \equiv \boldsymbol\delta_2$.
2. Pesos de salida: $\dfrac{\partial J}{\partial W_2} = H^T\boldsymbol\delta_2$, $\quad\dfrac{\partial J}{\partial b_2} = \sum_i\delta_{2,i}$.
3. Propagar a la capa oculta: $\dfrac{\partial J}{\partial H} = \boldsymbol\delta_2W_2^T$.
4. A través de la ReLU (derivada 1 si $Z_1>0$, 0 si no): $\delta_1 = \dfrac{\partial J}{\partial H}\odot\mathbb{1}[Z_1>0]$.
5. Pesos ocultos: $\dfrac{\partial J}{\partial W_1} = X^T\delta_1$, $\quad\dfrac{\partial J}{\partial\mathbf{b}_1} = \sum_i\delta_{1,i}$.

Cada capa recibe el gradiente de la capa siguiente, lo multiplica por su propia derivada local y lo pasa hacia atrás: de ahí el nombre. El costo total es del mismo orden que la pasada hacia adelante.

### Implementación desde cero

```python
class MLPDesdeCero:
    """Red con una capa oculta ReLU y salida sigmoide, entrenada con descenso de gradiente por mini-lotes."""

    def __init__(self, n_ocultas=16, eta=0.5, epocas=300, lote=32, semilla=0):
        self.n_ocultas, self.eta, self.epocas, self.lote = n_ocultas, eta, epocas, lote
        self.rng = np.random.default_rng(semilla)

    def _adelante(self, X):
        Z1 = X @ self.W1 + self.b1
        H = np.maximum(0, Z1)
        p = 1 / (1 + np.exp(-(H @ self.W2 + self.b2)))
        return Z1, H, p

    def fit(self, X, y):
        n, m = X.shape
        # Inicialización de He: varianza 2/m, adecuada para ReLU
        self.W1 = self.rng.normal(0, np.sqrt(2 / m), (m, self.n_ocultas)); self.b1 = np.zeros(self.n_ocultas)
        self.W2 = self.rng.normal(0, np.sqrt(2 / self.n_ocultas), (self.n_ocultas, 1)); self.b2 = np.zeros(1)
        y = y.reshape(-1, 1); self.perdidas = []
        for _ in range(self.epocas):
            orden = self.rng.permutation(n)
            for inicio in range(0, n, self.lote):
                idx = orden[inicio:inicio + self.lote]
                Xb, yb = X[idx], y[idx]
                Z1, H, p = self._adelante(Xb)                       # pasada hacia adelante
                d2 = (p - yb) / len(idx)                            # pasada hacia atrás
                gW2, gb2 = H.T @ d2, d2.sum(0)
                d1 = (d2 @ self.W2.T) * (Z1 > 0)
                gW1, gb1 = Xb.T @ d1, d1.sum(0)
                self.W1 -= self.eta * gW1; self.b1 -= self.eta * gb1   # paso de descenso de gradiente
                self.W2 -= self.eta * gW2; self.b2 -= self.eta * gb2
            p_tot = np.clip(self._adelante(X)[2], 1e-12, 1 - 1e-12)
            self.perdidas.append(-np.mean(y * np.log(p_tot) + (1 - y) * np.log(1 - p_tot)))
        return self

    def predict_proba(self, X):
        return self._adelante(X)[2].ravel()

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
```

Antes de confiar en un gradiente calculado a mano, conviene **verificarlo numéricamente** con diferencias finitas: $\frac{\partial J}{\partial w}\approx\frac{J(w+\epsilon)-J(w-\epsilon)}{2\epsilon}$.

```python
def perdida(red, X, y):
    p = np.clip(red._adelante(X)[2].ravel(), 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

rng = np.random.default_rng(1)
Xg, yg = rng.normal(size=(20, 3)), rng.integers(0, 2, 20)
red = MLPDesdeCero(n_ocultas=5, epocas=0).fit(Xg, yg)        # solo inicializa los pesos
Z1, H, p = red._adelante(Xg)
d2 = (p - yg.reshape(-1, 1)) / len(yg)
gW1_analitico = Xg.T @ ((d2 @ red.W2.T) * (Z1 > 0))

eps, gW1_numerico = 1e-6, np.zeros_like(red.W1)
for i in range(red.W1.shape[0]):
    for j in range(red.W1.shape[1]):
        red.W1[i, j] += eps; arriba = perdida(red, Xg, yg)
        red.W1[i, j] -= 2 * eps; abajo = perdida(red, Xg, yg)
        red.W1[i, j] += eps
        gW1_numerico[i, j] = (arriba - abajo) / (2 * eps)
print(f"Diferencia relativa máxima entre gradiente analítico y numérico: "
      f"{np.abs(gW1_analitico - gW1_numerico).max() / np.abs(gW1_numerico).max():.2e}")
```

La diferencia es del orden de $10^{-9}$ o menor: nuestra retropropagación es correcta. Entrenemos la red con las lunas:

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X_l, y_l = make_moons(n_samples=1000, noise=0.2, random_state=42)
Xl_ent, Xl_pru, yl_ent, yl_pru = train_test_split(X_l, y_l, random_state=42)
mlp_mano = MLPDesdeCero(n_ocultas=16, eta=0.5, epocas=200).fit(Xl_ent, yl_ent)

fig, ejes = plt.subplots(1, 2, figsize=(14, 4.5))
ejes[0].plot(mlp_mano.perdidas); ejes[0].set_xlabel("Época"); ejes[0].set_ylabel("Entropía cruzada")
ejes[0].set_title("Curva de aprendizaje")
x0, x1 = np.meshgrid(np.linspace(-1.6, 2.6, 300), np.linspace(-1.2, 1.7, 300))
prob = mlp_mano.predict_proba(np.c_[x0.ravel(), x1.ravel()]).reshape(x0.shape)
ejes[1].contourf(x0, x1, prob, levels=20, cmap="RdBu_r", alpha=0.6)
ejes[1].scatter(*Xl_pru.T, c=yl_pru, cmap="RdBu_r", edgecolor="k", s=14)
ejes[1].set_title(f"MLP desde cero: exactitud de prueba {(mlp_mano.predict(Xl_pru) == yl_pru).mean():.3f}")
plt.tight_layout(); plt.show()
```

> **Inicialización aleatoria.** Es esencial inicializar los pesos **al azar**. Si todos empezaran iguales, todas las neuronas de una capa calcularían lo mismo, recibirían el mismo gradiente y seguirían siendo idénticas para siempre: la capa se comportaría como una sola neurona (**simetría**). La escala de la inicialización (He, Glorot) también importa, como veremos en el libro de aprendizaje profundo.

## 18.4 Arquitecturas para regresión y clasificación

La estructura de un MLP depende del tipo de tarea, sobre todo en la capa de salida:

| Tarea | Neuronas de salida | Activación de salida | Función de pérdida |
|---|---|---|---|
| Regresión (un valor) | 1 | Ninguna (identidad); ReLU/softplus si el valor es positivo | MSE (o MAE/Huber con atípicos) |
| Regresión multivariada | 1 por valor | Ninguna | MSE |
| Clasificación binaria | 1 | Sigmoide | Entropía cruzada binaria |
| Multietiqueta | 1 por etiqueta | Sigmoide | Entropía cruzada binaria |
| Multiclase | 1 por clase | Softmax | Entropía cruzada |

Las capas ocultas casi siempre usan ReLU (o variantes). Valores típicos: de 1 a 5 capas ocultas para datos tabulares, de 10 a 100 neuronas por capa.

## 18.5 MLP con scikit-learn

scikit-learn ofrece `MLPClassifier` y `MLPRegressor`. Son prácticos para conjuntos pequeños y medianos (no usan GPU ni permiten arquitecturas especiales), y siguen la API que ya conocemos. Las redes neuronales son muy sensibles a la escala: **hay que estandarizar** siempre.

### Clasificación: dígitos escritos a mano

```python
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X_d, y_d = load_digits(return_X_y=True)
Xd_ent, Xd_pru, yd_ent, yd_pru = train_test_split(X_d, y_d, test_size=0.25, stratify=y_d, random_state=0)

mlp_dig = make_pipeline(StandardScaler(),
                        MLPClassifier(hidden_layer_sizes=(100, 50), alpha=1e-3, early_stopping=True,
                                      max_iter=500, random_state=0))
mlp_dig.fit(Xd_ent, yd_ent)
red_d = mlp_dig[-1]
print(f"Exactitud en prueba: {mlp_dig.score(Xd_pru, yd_pru):.4f}")
print(f"Épocas: {red_d.n_iter_};  forma de las matrices de pesos: {[W.shape for W in red_d.coefs_]}")
print(f"Número total de parámetros: {sum(W.size for W in red_d.coefs_) + sum(b.size for b in red_d.intercepts_):,}")

plt.plot(red_d.loss_curve_, label="pérdida de entrenamiento")
plt.plot(1 - np.array(red_d.validation_scores_), label="error de validación")
plt.xlabel("Época"); plt.legend(); plt.title("Entrenamiento con parada temprana"); plt.show()
```

Los principales hiperparámetros de `MLPClassifier`/`MLPRegressor`:

| Hiperparámetro | Significado |
|---|---|
| `hidden_layer_sizes` | Neuronas de cada capa oculta, p. ej. `(100, 50)` |
| `activation` | `"relu"` (por defecto), `"tanh"`, `"logistic"` |
| `solver` | `"adam"` (por defecto, robusto), `"sgd"`, `"lbfgs"` (bueno con pocos datos) |
| `alpha` | Regularización $\ell_2$ de los pesos |
| `learning_rate_init` | Tasa de aprendizaje inicial |
| `batch_size` | Tamaño del mini-lote |
| `early_stopping`, `validation_fraction`, `n_iter_no_change` | Parada temprana |

¿Qué aprendieron las neuronas de la primera capa? Podemos visualizar los pesos de cada neurona como una imagen de 8×8:

```python
fig, ejes = plt.subplots(2, 8, figsize=(13, 3.6))
for eje, w in zip(ejes.ravel(), red_d.coefs_[0].T):
    eje.imshow(w.reshape(8, 8), cmap="RdBu_r", vmin=-0.5, vmax=0.5); eje.axis("off")
plt.suptitle("Pesos de 16 neuronas de la primera capa oculta (cada una es un 'detector' de un patrón)"); plt.show()
```

### Ajuste de hiperparámetros

Como con cualquier modelo, podemos buscar los mejores hiperparámetros. Las redes tienen muchos, así que la búsqueda **aleatoria** es más eficiente que la búsqueda en malla:

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform

distribuciones = {
    "mlpclassifier__hidden_layer_sizes": [(50,), (100,), (200,), (100, 50), (128, 64, 32)],
    "mlpclassifier__alpha": loguniform(1e-5, 1e-1),
    "mlpclassifier__learning_rate_init": loguniform(1e-4, 1e-2),
}
busqueda = RandomizedSearchCV(make_pipeline(StandardScaler(), MLPClassifier(max_iter=300, early_stopping=True, random_state=0)),
                              distribuciones, n_iter=15, cv=3, random_state=0, n_jobs=-1).fit(Xd_ent, yd_ent)
print("Mejores hiperparámetros:", {k.split("__")[1]: (round(v, 5) if isinstance(v, float) else v)
                                    for k, v in busqueda.best_params_.items()})
print(f"Exactitud VC: {busqueda.best_score_:.4f};  en prueba: {busqueda.score(Xd_pru, yd_pru):.4f}")
```

### Regresión: el precio de las casas, una última vez

```python
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import LinearRegression

casas = pd.read_csv("data/Saratoga/Saratoga.csv")
X_c, y_c = casas.drop(columns="price"), casas["price"]
prep = make_column_transformer(
    (StandardScaler(), make_column_selector(dtype_include="number")),
    (OneHotEncoder(drop="if_binary", handle_unknown="ignore"), make_column_selector(dtype_exclude="number")))

mlp_reg = TransformedTargetRegressor(           # escalar también el objetivo ayuda mucho a la red
    regressor=make_pipeline(prep, MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, early_stopping=True,
                                               max_iter=2000, random_state=0)),
    transformer=StandardScaler())
kf = KFold(5, shuffle=True, random_state=0)
for nombre, modelo in [("Regresión lineal", make_pipeline(prep, LinearRegression())), ("MLP (64, 32)", mlp_reg)]:
    rmse = -cross_val_score(modelo, X_c, y_c, cv=kf, scoring="neg_root_mean_squared_error").mean()
    print(f"{nombre:<17} RMSE (VC 5) = {rmse:,.0f}")
```

Con 1 700 casas y relaciones casi lineales, la red apenas iguala a la regresión lineal (y queda por detrás de los ensambles de árboles del capítulo 15), con muchísimos más parámetros, más tiempo de entrenamiento y menos interpretabilidad. Es una lección importante: **las redes neuronales no son siempre la mejor opción**. Brillan con grandes cantidades de datos y con datos **no estructurados** (imágenes, audio, texto), donde pueden aprender sus propias características. Para datos tabulares medianos, los modelos lineales y los *gradient boosting* suelen ser difíciles de superar.

## 18.6 Un vistazo a Keras

Para construir redes neuronales "en serio" (GPU, millones de datos, convoluciones, recurrencia, *transformers*) se usan bibliotecas especializadas: **Keras** (sobre TensorFlow, JAX o PyTorch) y **PyTorch**. Así se vería en Keras la red de dígitos (este código no se ejecuta aquí; lo usaremos a fondo en el libro de aprendizaje profundo):

```
import keras

modelo = keras.Sequential([
    keras.layers.Input(shape=(64,)),
    keras.layers.Normalization(),                       # estandariza dentro del modelo
    keras.layers.Dense(100, activation="relu"),
    keras.layers.Dense(50, activation="relu"),
    keras.layers.Dense(10, activation="softmax"),       # una neurona por clase
])
modelo.layers[0].adapt(X_entrenamiento)
modelo.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
historia = modelo.fit(X_entrenamiento, y_entrenamiento, epochs=50, validation_split=0.2,
                      callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
modelo.evaluate(X_prueba, y_prueba)
```

Fíjate en que todos los conceptos de este capítulo aparecen: capas densas, activaciones ReLU, salida softmax con entropía cruzada, un optimizador de descenso de gradiente (Adam), parada temprana y escalado de las entradas. La retropropagación la hace Keras por nosotros, con diferenciación automática.

## Resumen

* El **perceptrón** es una capa de neuronas con umbral; aprende con una regla simple y converge si los datos son linealmente separables, pero no puede resolver XOR.
* El **perceptrón multicapa** apila capas densas con **activaciones no lineales** (ReLU, tanh, sigmoide); sin no linealidad, apilar capas no sirve.
* El **teorema de aproximación universal** garantiza que un MLP con una capa oculta puede aproximar cualquier función continua; en la práctica, las redes profundas son más eficientes.
* La **retropropagación** calcula todos los gradientes con una pasada hacia adelante y una hacia atrás, aplicando la regla de la cadena; se verifica con diferencias finitas.
* La capa de salida y la pérdida dependen de la tarea (identidad + MSE, sigmoide + entropía cruzada binaria, softmax + entropía cruzada).
* `MLPClassifier` y `MLPRegressor` requieren **escalado**, se regularizan con `alpha` y parada temprana, y sus hiperparámetros se ajustan mejor con búsqueda aleatoria.
* Las redes no siempre ganan en datos tabulares; su terreno natural son los datos masivos y no estructurados: ese es el tema del **libro de aprendizaje profundo**.

## Ejercicios

1. Diseña a mano (pesos y sesgos) un perceptrón que calcule la función lógica Y (AND) de dos entradas binarias. ¿Y uno para O (OR)?
2. ¿Por qué un perceptrón no puede aprender XOR? ¿Cuántas capas ocultas necesitas como mínimo?
3. Demuestra que una red con activaciones lineales en todas las capas equivale a un modelo lineal.
4. ¿Por qué se reemplazó el escalón por la sigmoide (y luego por ReLU) en las redes multicapa?
5. Una red tiene 10 entradas, dos capas ocultas de 50 y 20 neuronas y 3 salidas. ¿Cuántos parámetros entrenables tiene?
6. ¿Qué pasaría si inicializas todos los pesos de una red en cero?
7. **Práctica.** Extiende `MLPDesdeCero` para clasificación multiclase con salida softmax y pruébala con `load_digits`.
8. **Práctica.** Entrena un `MLPRegressor` para la diabetes (`data/diabetes/diabetes.csv`) y compáralo con Ridge y con `HistGradientBoostingRegressor`.
9. **Práctica.** Estudia el efecto del número de neuronas ocultas (2, 4, 8, 16, 64, 256) en la frontera de decisión de un `MLPClassifier` sobre las lunas con `noise=0.3`. ¿Cuándo sobreajusta? ¿Cómo lo corrige `alpha`?

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. AND: $\mathbf{w} = (1,1)$, $b = -1.5$. OR: $\mathbf{w} = (1,1)$, $b = -0.5$.
2. Porque es un clasificador lineal y XOR no es linealmente separable. Basta una capa oculta (con dos neuronas).
3. $(XW_1+\mathbf{b}_1)W_2+\mathbf{b}_2 = XW + \mathbf{b}$ con $W = W_1W_2$ y $\mathbf{b} = \mathbf{b}_1W_2+\mathbf{b}_2$; por inducción, para cualquier número de capas.
4. Porque la derivada del escalón es cero (o indefinida), y el descenso de gradiente no recibiría ninguna señal. La sigmoide es derivable; ReLU además no se satura para entradas positivas y es más rápida.
5. $(10\cdot50+50) + (50\cdot20+20) + (20\cdot3+3) = 550 + 1020 + 63 = 1\,633$.
6. Todas las neuronas de cada capa serían idénticas y recibirían los mismos gradientes (simetría): la red no aprendería más que una neurona por capa. Con ReLU y pesos cero, además, los gradientes serían cero.
7. Cambia la salida por softmax con $K$ neuronas y usa $\delta_2 = (\hat P - Y)/n$ con $Y$ en one-hot.
8. Usa `TransformedTargetRegressor` y búsqueda aleatoria de `alpha` y `hidden_layer_sizes`.
9. Con muchas neuronas y `alpha` pequeño, la frontera se vuelve irregular; aumentar `alpha` la suaviza.
</details>
