# Capítulo 3. Entrenamiento, validación y prueba

Imagina que vas a evaluar a un estudiante con un examen de diez preguntas y le das un cuestionario para estudiar. Si las diez preguntas del examen vienen tal cual en el cuestionario, sacará diez… aunque solo lo haya memorizado. Si el examen trae preguntas *parecidas pero distintas*, la calificación reflejará si realmente aprendió.

Esa es, en esencia, la idea más importante —y más malentendida— del aprendizaje automático: **un modelo no se evalúa con los mismos datos con los que aprendió**. Este capítulo convierte esa intuición en herramientas precisas:

* el **error de generalización** y por qué el error de entrenamiento es un mal estimador de él;
* la **descomposición sesgo-varianza**, que explica matemáticamente el subajuste y el sobreajuste;
* las particiones **entrenamiento / validación / prueba** y la **estratificación**;
* la **validación cruzada** en todas sus variantes (k pliegues, estratificada, repetida, por grupos, series de tiempo, anidada);
* las **curvas de aprendizaje** y **de validación** como herramientas de diagnóstico;
* la **fuga de datos**, el error silencioso que invalida tantos proyectos.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 3.1 El objetivo real: generalizar

Formalicemos. Suponemos que los datos provienen de una **distribución** desconocida $\mathcal{D}$ sobre pares $(\mathbf{x}, y)$. Un modelo $h$ comete un error en cada predicción, medido por una **función de pérdida** $L(h(\mathbf{x}), y)$; por ejemplo, la pérdida cuadrática $L = (h(\mathbf{x}) - y)^2$ o la pérdida 0-1 $L = \mathbb{1}[h(\mathbf{x}) \ne y]$.

* El **riesgo** o **error de generalización** es la pérdida esperada sobre *toda* la distribución:
$$R(h) = \mathbb{E}_{(\mathbf{x},y)\sim\mathcal{D}}\big[L(h(\mathbf{x}), y)\big].$$
* El **riesgo empírico** o **error de entrenamiento** es el promedio sobre la muestra de entrenamiento $S$:
$$\hat{R}_S(h) = \frac{1}{n}\sum_{i=1}^n L\big(h(\mathbf{x}^{(i)}), y^{(i)}\big).$$

Entrenar un modelo es, casi siempre, **minimizar el riesgo empírico**. Pero lo que nos importa es el riesgo verdadero $R(h)$, que no podemos calcular porque no conocemos $\mathcal{D}$.

El problema es sutil: si $h$ fuera fija y los datos independientes de ella, $\hat R_S(h)$ sería un estimador insesgado de $R(h)$ (es un promedio de variables i.i.d.). Pero $h$ **se eligió mirando $S$**: el algoritmo buscó precisamente la $h$ que hace pequeño $\hat R_S$. Por eso el error de entrenamiento es un estimador **optimista** del error de generalización. Cuanto más flexible es el modelo, más optimista.

La solución es estimar $R(h)$ con datos **independientes** de los usados para elegir $h$: el conjunto de prueba $T$. Como $h$ no depende de $T$,

$$\mathbb{E}\big[\hat R_T(h)\big] = R(h),$$

y por el teorema central del límite el error estándar de la estimación es aproximadamente $\sigma_L/\sqrt{|T|}$. Con 100 ejemplos de prueba y una exactitud cercana al 85%, el error estándar es $\sqrt{0.85\cdot0.15/100}\approx 3.6$ puntos porcentuales: ¡nada despreciable!

Veámoslo con un experimento. Generamos datos de una función conocida, ajustamos polinomios de grado creciente y medimos el error de entrenamiento y el error en un conjunto de prueba **grande** (que aproxima bien el error verdadero):

```python
rng = np.random.default_rng(0)

def f_verdadera(x):
    return np.sin(2 * np.pi * x)

def generar(n, ruido=0.3):
    x = rng.uniform(0, 1, n)
    return x, f_verdadera(x) + rng.normal(0, ruido, n)

x_tr, y_tr = generar(25)
x_te, y_te = generar(5000)

grados = range(0, 13)
err_tr, err_te = [], []
for g in grados:
    coefs = np.polyfit(x_tr, y_tr, g)
    err_tr.append(np.mean((np.polyval(coefs, x_tr) - y_tr) ** 2))
    err_te.append(np.mean((np.polyval(coefs, x_te) - y_te) ** 2))

plt.plot(grados, err_tr, "o-", label="error de entrenamiento")
plt.plot(grados, err_te, "s-", label="error de prueba (≈ generalización)")
plt.axhline(0.3 ** 2, color="gray", ls=":", label="error irreducible (σ²)")
plt.yscale("log"); plt.xlabel("Grado del polinomio (complejidad)"); plt.ylabel("MSE")
plt.title("El error de entrenamiento siempre baja; el de prueba, no"); plt.legend(); plt.show()
```

Esta es la gráfica más importante del libro. A la izquierda, ambos errores son altos: **subajuste**. A la derecha, el error de entrenamiento sigue bajando mientras el de prueba se dispara: **sobreajuste**. En medio está el punto dulce. Además, ningún modelo baja del **error irreducible** $\sigma^2 = 0.09$: el ruido de los datos no se puede predecir.

| Diagnóstico | Error de entrenamiento | Error de prueba | Remedios |
|---|---|---|---|
| Subajuste | Alto | Alto (≈ entrenamiento) | Modelo más flexible, mejores características, menos regularización |
| Buen ajuste | Bajo | Bajo (un poco mayor) | — |
| Sobreajuste | Muy bajo | Alto (≫ entrenamiento) | Más datos, modelo más simple, más regularización, menos características |

## 3.2 La descomposición sesgo-varianza

¿Por qué existe esa forma de "U"? Supongamos el modelo $y = f(\mathbf{x}) + \varepsilon$ con $\mathbb{E}[\varepsilon]=0$ y $\text{Var}(\varepsilon)=\sigma^2$. El modelo entrenado $\hat f$ depende de la muestra de entrenamiento, que es aleatoria; por tanto $\hat f(\mathbf{x})$ es una variable aleatoria. Para un punto fijo $\mathbf{x}_0$, el error cuadrático esperado (promediando sobre muestras de entrenamiento y sobre el ruido) se descompone así:

$$\mathbb{E}\big[(y_0 - \hat f(\mathbf{x}_0))^2\big] = \underbrace{\big(f(\mathbf{x}_0) - \mathbb{E}[\hat f(\mathbf{x}_0)]\big)^2}_{\text{sesgo}^2} + \underbrace{\mathbb{E}\big[(\hat f(\mathbf{x}_0) - \mathbb{E}[\hat f(\mathbf{x}_0)])^2\big]}_{\text{varianza}} + \underbrace{\sigma^2}_{\text{error irreducible}}.$$

**Demostración.** Escribamos $\bar f = \mathbb{E}[\hat f(\mathbf{x}_0)]$ y abreviemos $f = f(\mathbf{x}_0)$, $\hat f = \hat f(\mathbf{x}_0)$. Como $y_0 = f + \varepsilon$ con $\varepsilon$ independiente de $\hat f$:

$$\mathbb{E}[(y_0-\hat f)^2] = \mathbb{E}[(f-\hat f)^2] + 2\,\mathbb{E}[\varepsilon]\,\mathbb{E}[f - \hat f] + \mathbb{E}[\varepsilon^2] = \mathbb{E}[(f-\hat f)^2] + \sigma^2.$$

Ahora sumamos y restamos $\bar f$:

$$\mathbb{E}[(f-\hat f)^2] = \mathbb{E}[(f-\bar f + \bar f - \hat f)^2] = (f-\bar f)^2 + 2(f-\bar f)\,\underbrace{\mathbb{E}[\bar f-\hat f]}_{=0} + \mathbb{E}[(\bar f-\hat f)^2].$$

Sumando ambas expresiones se obtiene la descomposición. $\blacksquare$

Cada término tiene una interpretación clara:

* **Sesgo:** cuánto se equivoca el modelo *en promedio*, por hacer suposiciones equivocadas (por ejemplo, suponer que los datos son lineales cuando son cuadráticos). Un modelo con mucho sesgo **subajusta**.
* **Varianza:** cuánto cambia el modelo si lo entrenamos con otra muestra. Un modelo muy flexible es muy sensible a las pequeñas variaciones de los datos y tiene mucha varianza: **sobreajusta**.
* **Error irreducible:** el ruido propio de los datos. Solo se reduce limpiando los datos (arreglando sensores, quitando atípicos), no con mejores modelos.

Aumentar la complejidad de un modelo típicamente **reduce el sesgo y aumenta la varianza**; por eso se habla del **compromiso sesgo-varianza**. Podemos medir los tres términos con una simulación: entrenamos el mismo modelo con 200 muestras distintas y observamos cómo varían sus predicciones.

```python
# Evaluamos en el interior del intervalo para evitar los extremos, donde los polinomios explotan
x_malla = np.linspace(0.05, 0.95, 200)
n_rep, n_muestra, ruido = 200, 30, 0.3

fig, ejes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
filas = []
for eje, grado in zip(ejes, [1, 3, 8]):
    preds = np.empty((n_rep, x_malla.size))
    for r in range(n_rep):
        xs, ys = generar(n_muestra, ruido)
        preds[r] = np.polyval(np.polyfit(xs, ys, grado), x_malla)
        if r < 25:
            eje.plot(x_malla, preds[r], color="tab:blue", alpha=0.15)
    media = preds.mean(axis=0)
    eje.plot(x_malla, f_verdadera(x_malla), "k--", lw=2, label="f verdadera")
    eje.plot(x_malla, media, "r-", lw=2, label="promedio de modelos")
    eje.set_ylim(-2, 2); eje.set_title(f"Grado {grado}"); eje.legend(loc="lower left", fontsize=8)
    sesgo2 = np.mean((media - f_verdadera(x_malla)) ** 2)
    varianza = np.mean(preds.var(axis=0))
    filas.append({"grado": grado, "sesgo²": sesgo2, "varianza": varianza, "irreducible": ruido**2,
                  "error total esperado": sesgo2 + varianza + ruido**2})
plt.suptitle("25 modelos entrenados con muestras distintas (azul) y su promedio (rojo)")
plt.tight_layout(); plt.show()
pd.DataFrame(filas).round(4)
```

* **Grado 1:** todos los modelos se parecen (poca varianza) pero su promedio está lejos de la senoidal (mucho sesgo).
* **Grado 8:** el promedio sigue muy bien la senoidal (sesgo casi nulo), pero cada modelo individual oscila mucho más (la varianza se multiplica).
* **Grado 3:** equilibrio: poco sesgo y poca varianza, el menor error total.

> **Nota.** El fenómeno moderno de *double descent* (doble descenso) muestra que, en modelos enormemente sobreparametrizados como las redes neuronales profundas, el error de prueba puede volver a bajar después del pico. La intuición sesgo-varianza sigue siendo válida para la gran mayoría de los modelos clásicos de este libro.

## 3.3 Entrenamiento, validación y prueba

Cada conjunto tiene un papel distinto e inviolable:

| Conjunto | Para qué se usa | Lo que **no** se debe hacer |
|---|---|---|
| **Entrenamiento** | Ajustar los parámetros del modelo (`fit`) y de las transformaciones | Evaluar el desempeño final |
| **Validación** | Comparar modelos, elegir hiperparámetros, decidir el preprocesamiento | Reportarlo como desempeño final (está "gastado") |
| **Prueba** | Estimar **una vez** el desempeño final | Usarlo para tomar *cualquier* decisión |

### La partición básica con `train_test_split`

```python
from sklearn.model_selection import train_test_split

datos = pd.read_csv("data/mi_ejemplo.csv")
print(datos.shape)
datos.head()
```

```python
X = datos.drop(columns="clase")
y = datos["clase"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Entrenamiento:", X_train.shape, "| Prueba:", X_test.shape)
```

Para tener tres conjuntos basta aplicar la función dos veces:

```python
from sklearn.datasets import load_breast_cancer

X_bc, y_bc = load_breast_cancer(return_X_y=True, as_frame=True)

# 60% entrenamiento, 20% validación, 20% prueba
X_temp, X_prueba, y_temp, y_prueba = train_test_split(X_bc, y_bc, test_size=0.20, stratify=y_bc, random_state=0)
X_ent, X_val, y_ent, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=0)
print(len(X_ent), len(X_val), len(X_prueba))
```

### ¿Por qué estratificar?

En clasificación, **estratificar** garantiza que cada conjunto conserve la proporción de clases. Sin estratificar, en conjuntos pequeños o desbalanceados, el azar puede dejar una clase subrepresentada. Comparemos la proporción de la clase minoritaria en 1,000 particiones de un conjunto con 10% de positivos:

```python
y_desb = np.array([1] * 20 + [0] * 180)   # 200 ejemplos, 10% positivos
prop_sin, prop_con = [], []
for semilla in range(1000):
    _, _, _, yt = train_test_split(np.zeros(200), y_desb, test_size=0.2, random_state=semilla)
    prop_sin.append(yt.mean())
    _, _, _, yt = train_test_split(np.zeros(200), y_desb, test_size=0.2, random_state=semilla, stratify=y_desb)
    prop_con.append(yt.mean())

plt.hist(prop_sin, bins=np.arange(0, 0.3, 0.025), alpha=0.6, label="sin estratificar")
plt.hist(prop_con, bins=np.arange(0, 0.3, 0.025), alpha=0.8, label="estratificado")
plt.axvline(0.1, color="k", ls="--"); plt.xlabel("Proporción de positivos en el conjunto de prueba")
plt.ylabel("Frecuencia (1000 particiones)"); plt.legend(); plt.show()
```

Sin estratificar, ¡algunas particiones tienen el *doble* o la *mitad* de positivos de los que deberían!

### ¿Qué tan grande debe ser cada conjunto?

No hay una regla universal, pero sí criterios:

* Con pocos datos (cientos), un 20–30% de prueba y validación cruzada en lugar de un conjunto de validación fijo.
* Con muchos datos (millones), basta un pequeño porcentaje para prueba: lo que importa es el **tamaño absoluto**, que determina el error estándar de la estimación.
* El conjunto de prueba debe parecerse lo más posible a los datos **de producción**. Si en producción el modelo verá fotos tomadas con celular, el conjunto de prueba debe tener fotos de celular, aunque el de entrenamiento tenga fotos de internet. Cuando entrenamiento y producción difieren se habla de **desajuste de datos** (*data mismatch*).

## 3.4 Validación cruzada

Un único conjunto de validación tiene dos problemas: **desperdicia datos** (no se usan para entrenar) y la estimación es **ruidosa** (depende de qué ejemplos cayeron en ese conjunto). Observa cuánto puede variar la exactitud medida con una sola partición, según la semilla:

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

modelo = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
exactitudes = []
for semilla in range(200):
    a, b, c, d = train_test_split(X_temp, y_temp, test_size=0.2, random_state=semilla, stratify=y_temp)
    exactitudes.append(modelo.fit(a, c).score(b, d))
print(f"Exactitud con UNA partición: entre {min(exactitudes):.3f} y {max(exactitudes):.3f} según la semilla")
```

### Validación cruzada de k pliegues

Se divide el conjunto de entrenamiento en $k$ pliegues; se entrena $k$ veces, cada vez con $k-1$ pliegues, y se evalúa en el pliegue restante. La estimación final es el promedio:

$$\text{CV}_{(k)} = \frac{1}{k}\sum_{j=1}^{k} \hat R_{F_j}\big(h^{(-j)}\big),$$

donde $h^{(-j)}$ es el modelo entrenado sin el pliegue $F_j$. Cada observación se usa exactamente una vez para validar y $k-1$ veces para entrenar.

```python
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, cross_validate

kf = KFold(n_splits=5, shuffle=True, random_state=0)
puntajes = cross_val_score(modelo, X_temp, y_temp, cv=kf, scoring="accuracy")
print("Exactitud por pliegue:", puntajes.round(3))
print(f"Media: {puntajes.mean():.3f}  |  Desviación: {puntajes.std():.3f}")
```

`cross_validate` permite pedir varias métricas a la vez y devuelve también tiempos y, opcionalmente, puntajes de entrenamiento (útiles para diagnosticar sobreajuste):

```python
res = cross_validate(modelo, X_temp, y_temp, cv=5, scoring=["accuracy", "f1", "roc_auc"],
                     return_train_score=True)
pd.DataFrame(res).round(3)
```

### Visualizar las estrategias de partición

Una imagen vale más que mil palabras. La siguiente función dibuja qué índices quedan en entrenamiento (azul) y en validación (naranja) en cada ronda:

```python
from sklearn.model_selection import (LeaveOneOut, RepeatedStratifiedKFold, GroupKFold, TimeSeriesSplit,
                                     ShuffleSplit)

def dibujar_cv(cv, X, y, grupos=None, eje=None, titulo=""):
    for i, (ent, val) in enumerate(cv.split(X, y, grupos)):
        fila = np.full(len(X), np.nan)
        fila[ent], fila[val] = 0, 1
        eje.scatter(range(len(X)), [i] * len(X), c=fila, cmap="coolwarm", marker="s", s=22, vmin=-0.2, vmax=1.2)
    eje.scatter(range(len(X)), [i + 1.5] * len(X), c=y, cmap="Paired", marker="s", s=22)
    if grupos is not None:
        eje.scatter(range(len(X)), [i + 2.5] * len(X), c=grupos, cmap="tab10", marker="s", s=22)
    eje.set_title(titulo); eje.set_yticks([]); eje.grid(False)

n = 40
X_demo = np.zeros((n, 1))
y_demo = np.array([0] * 30 + [1] * 10)
grupos_demo = np.repeat(np.arange(8), 5)

fig, ejes = plt.subplots(2, 3, figsize=(15, 6))
dibujar_cv(KFold(5), X_demo, y_demo, eje=ejes[0, 0], titulo="KFold (sin barajar)")
dibujar_cv(KFold(5, shuffle=True, random_state=0), X_demo, y_demo, eje=ejes[0, 1], titulo="KFold (barajado)")
dibujar_cv(StratifiedKFold(5, shuffle=True, random_state=0), X_demo, y_demo, eje=ejes[0, 2], titulo="StratifiedKFold")
dibujar_cv(GroupKFold(4), X_demo, y_demo, grupos_demo, eje=ejes[1, 0], titulo="GroupKFold (fila superior: grupos)")
dibujar_cv(TimeSeriesSplit(5), X_demo, y_demo, eje=ejes[1, 1], titulo="TimeSeriesSplit")
dibujar_cv(ShuffleSplit(5, test_size=0.25, random_state=0), X_demo, y_demo, eje=ejes[1, 2], titulo="ShuffleSplit")
plt.tight_layout(); plt.show()
```

Cada estrategia responde a una situación distinta:

* **`KFold`**: la básica. Si los datos están ordenados (por ejemplo, por clase), hay que barajar (`shuffle=True`); fíjate en la primera gráfica: sin barajar, ¡el último pliegue de validación contiene solo la clase 1!
* **`StratifiedKFold`**: conserva la proporción de clases en cada pliegue. Es la opción por defecto de scikit-learn para clasificadores cuando pasas `cv=5`.
* **`RepeatedStratifiedKFold`**: repite la validación cruzada varias veces con distintas semillas para reducir la varianza de la estimación.
* **`LeaveOneOut`** (LOOCV): $k = n$. Casi insesgado pero muy costoso y de alta varianza; útil solo con conjuntos diminutos.
* **`GroupKFold`**: cuando las observaciones vienen en **grupos** dependientes (varias mediciones del mismo paciente, varias fotos de la misma persona). Un mismo grupo nunca aparece a la vez en entrenamiento y validación; de lo contrario el modelo "reconoce al paciente" en vez de aprender.
* **`TimeSeriesSplit`**: para datos temporales. Siempre se entrena con el pasado y se valida con el futuro; nunca al revés.

### ¿Cuántos pliegues?

* $k$ pequeño (2–3): cada modelo se entrena con pocos datos → estimación **pesimista** (sesgada hacia arriba en el error).
* $k$ grande (LOOCV): estimación casi insesgada, pero los $k$ modelos son casi idénticos y sus errores están muy correlacionados → **varianza alta**, además de costosa.
* En la práctica, **$k = 5$ o $k = 10$** ofrece un buen equilibrio (Kohavi, 1995; Hastie, Tibshirani y Friedman).

```python
estrategias = {
    "KFold k=3": KFold(3, shuffle=True, random_state=0),
    "StratifiedKFold k=5": StratifiedKFold(5, shuffle=True, random_state=0),
    "StratifiedKFold k=10": StratifiedKFold(10, shuffle=True, random_state=0),
    "Repetida 5×10": RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0),
}
for nombre, cv in estrategias.items():
    p = cross_val_score(modelo, X_temp, y_temp, cv=cv)
    print(f"{nombre:<22} media={p.mean():.4f}  desv={p.std():.4f}  (n_modelos={len(p)})")
```

### Validación cruzada para elegir hiperparámetros

El uso más común de la validación cruzada es comparar configuraciones. Elijamos el número de vecinos de un k-NN:

```python
valores_k = range(1, 40, 2)
medias, desvs = [], []
for k in valores_k:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    p = cross_val_score(m, X_temp, y_temp, cv=StratifiedKFold(10, shuffle=True, random_state=0))
    medias.append(p.mean()); desvs.append(p.std())
medias, desvs = np.array(medias), np.array(desvs)

plt.plot(valores_k, medias, "o-")
plt.fill_between(valores_k, medias - desvs, medias + desvs, alpha=0.2)
mejor_k = list(valores_k)[np.argmax(medias)]
plt.axvline(mejor_k, color="r", ls="--", label=f"mejor k = {mejor_k}")
plt.xlabel("Número de vecinos k"); plt.ylabel("Exactitud (VC 10 pliegues)"); plt.legend(); plt.show()
```

> **La regla de una desviación estándar.** Cuando varios modelos tienen desempeño estadísticamente indistinguible, conviene elegir **el más simple** cuyo puntaje esté a menos de una desviación estándar del mejor. Para k-NN, "más simple" significa *más* vecinos (frontera más suave).

### Validación cruzada anidada

Si usamos validación cruzada para elegir el mejor hiperparámetro **y** reportamos ese mismo puntaje como desempeño esperado, estamos siendo optimistas: elegimos el máximo de muchos puntajes ruidosos. Para estimar honestamente el desempeño *del procedimiento completo* (incluida la búsqueda de hiperparámetros) se usa **validación cruzada anidada**: un ciclo interno elige hiperparámetros y un ciclo externo evalúa.

```python
from sklearn.model_selection import GridSearchCV

busqueda = GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()),
                        {"kneighborsclassifier__n_neighbors": list(range(1, 40, 2))},
                        cv=StratifiedKFold(5, shuffle=True, random_state=1))
busqueda.fit(X_temp, y_temp)
print(f"Puntaje de la búsqueda (optimista):   {busqueda.best_score_:.4f}")

externo = StratifiedKFold(5, shuffle=True, random_state=2)
anidado = cross_val_score(busqueda, X_temp, y_temp, cv=externo)
print(f"Validación cruzada anidada (honesta): {anidado.mean():.4f} ± {anidado.std():.4f}")
```

## 3.5 Curvas de aprendizaje y curvas de validación

### Curvas de aprendizaje

Una **curva de aprendizaje** muestra el error (o puntaje) de entrenamiento y de validación en función del **tamaño del conjunto de entrenamiento**. Es la mejor herramienta para responder: *¿me servirá conseguir más datos?*

```python
from sklearn.model_selection import learning_curve
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

def curva_aprendizaje(modelo, X, y, eje, titulo):
    tamaños, ent, val = learning_curve(modelo, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                       train_sizes=np.linspace(0.05, 1, 12), scoring="accuracy")
    for puntajes, etiqueta, marcador in [(ent, "entrenamiento", "o-"), (val, "validación", "s-")]:
        m, s = puntajes.mean(axis=1), puntajes.std(axis=1)
        eje.plot(tamaños, m, marcador, label=etiqueta)
        eje.fill_between(tamaños, m - s, m + s, alpha=0.15)
    eje.set_title(titulo); eje.set_xlabel("Ejemplos de entrenamiento"); eje.set_ylim(0.8, 1.01); eje.legend()

fig, ejes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
curva_aprendizaje(DecisionTreeClassifier(max_depth=1, random_state=0), X_temp, y_temp, ejes[0], "Árbol de profundidad 1 (sesgo alto)")
curva_aprendizaje(DecisionTreeClassifier(random_state=0), X_temp, y_temp, ejes[1], "Árbol sin límite (varianza alta)")
curva_aprendizaje(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), X_temp, y_temp, ejes[2], "Regresión logística")
ejes[0].set_ylabel("Exactitud"); plt.tight_layout(); plt.show()
```

Cómo leerlas:

* **Sesgo alto (subajuste):** ambas curvas convergen rápido a un valor **bajo** y quedan muy juntas. Agregar más datos *no ayuda*; hace falta un modelo más complejo o mejores características.
* **Varianza alta (sobreajuste):** el puntaje de entrenamiento es perfecto y hay una **brecha** grande con validación. Si la curva de validación sigue subiendo, **más datos sí ayudarán**; también regularizar.
* **Buen ajuste:** ambas curvas altas y cercanas.

### Curvas de validación

Una **curva de validación** muestra el puntaje en función de un **hiperparámetro** que controla la complejidad. Es la versión práctica de la gráfica en forma de U de la sección 3.1:

```python
from sklearn.model_selection import validation_curve

profundidades = np.arange(1, 16)
ent, val = validation_curve(DecisionTreeClassifier(random_state=0), X_temp, y_temp,
                            param_name="max_depth", param_range=profundidades,
                            cv=StratifiedKFold(5, shuffle=True, random_state=0))
plt.plot(profundidades, 1 - ent.mean(axis=1), "o-", label="error de entrenamiento")
plt.plot(profundidades, 1 - val.mean(axis=1), "s-", label="error de validación")
plt.xlabel("Profundidad máxima del árbol (complejidad →)"); plt.ylabel("Tasa de error")
plt.title("Curva de validación"); plt.legend(); plt.show()
```

## 3.6 La fuga de datos

La **fuga de datos** (*data leakage*) ocurre cuando información que no estaría disponible en el momento de predecir se cuela en el entrenamiento. El resultado es un modelo que parece excelente en validación y fracasa en producción. Hay dos grandes familias:

1. **Fuga en el preprocesamiento:** ajustar transformaciones (escaladores, imputadores, selección de características, PCA…) usando datos de validación o prueba.
2. **Fuga en las características:** usar variables que contienen información del futuro o de la propia etiqueta. Por ejemplo, predecir si un cliente abandonará el servicio usando la columna "fecha de cancelación"; o predecir neumonía usando "recibió antibiótico" (el tratamiento ocurre *después* del diagnóstico).

### Un experimento revelador

Generamos 100 instancias con **10,000 características de puro ruido** y etiquetas aleatorias. Ningún modelo puede predecir nada: la exactitud real es 50%. Pero si seleccionamos las características "más correlacionadas con la etiqueta" **antes** de la validación cruzada…

```python
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

rng = np.random.default_rng(1)
X_ruido = rng.normal(size=(100, 10_000))
y_ruido = rng.integers(0, 2, size=100)

# MAL: seleccionar características con TODOS los datos y luego validar
X_sel = SelectKBest(f_classif, k=20).fit_transform(X_ruido, y_ruido)
mal = cross_val_score(LogisticRegression(), X_sel, y_ruido, cv=5)

# BIEN: la selección forma parte del pipeline y se reajusta en cada pliegue
bien = cross_val_score(Pipeline([("sel", SelectKBest(f_classif, k=20)), ("clf", LogisticRegression())]),
                       X_ruido, y_ruido, cv=5)

print(f"Exactitud con fuga:  {mal.mean():.2f}   ← ¡un espejismo!")
print(f"Exactitud sin fuga:  {bien.mean():.2f}   ← la verdad: azar")
```

Con fuga, el modelo "predice" ruido puro con una exactitud altísima. Este error se ha documentado en artículos científicos publicados (Ambroise y McLachlan, 2002, en estudios de genómica).

### La regla de oro

> **Todo lo que aprenda algo de los datos va dentro del `Pipeline`.** Escaladores, imputadores, codificadores, selección de características, PCA y el modelo se ajustan **solo** con los datos de entrenamiento de cada pliegue, y se aplican a validación y prueba con `transform`/`predict`.

```python
# Patrón correcto, paso a paso, sin pipeline (para entenderlo):
escalador = StandardScaler()
X_ent_esc = escalador.fit_transform(X_ent)    # fit SOLO con entrenamiento
X_val_esc = escalador.transform(X_val)        # transform con lo aprendido
X_pru_esc = escalador.transform(X_prueba)

# Patrón correcto y cómodo: pipeline
modelo_final = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
modelo_final.fit(X_ent, y_ent)
print(f"Validación: {modelo_final.score(X_val, y_val):.3f}")
```

Otras fuentes comunes de fuga:

* **Duplicados** entre entrenamiento y prueba (la misma casa publicada dos veces).
* **Grupos** partidos entre conjuntos (el mismo paciente en entrenamiento y prueba) → usar `GroupKFold`.
* **Orden temporal** ignorado (entrenar con datos de 2025 para "predecir" 2023) → usar `TimeSeriesSplit`.
* **Sobremuestreo** (por ejemplo, SMOTE) aplicado antes de partir: las copias sintéticas de un ejemplo de prueba terminan en entrenamiento.

## 3.7 Evaluación final: una sola vez

Después de todas las decisiones tomadas con validación cruzada, entrenamos el modelo elegido con **todos** los datos de entrenamiento (entrenamiento + validación) y lo evaluamos **una sola vez** en prueba. Reportemos además un intervalo de confianza:

```python
modelo_elegido = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=mejor_k))
modelo_elegido.fit(X_temp, y_temp)
exactitud = modelo_elegido.score(X_prueba, y_prueba)

n_prueba = len(y_prueba)
ee = np.sqrt(exactitud * (1 - exactitud) / n_prueba)
print(f"Exactitud en prueba: {exactitud:.3f}  (IC 95% aprox.: {exactitud - 1.96*ee:.3f} – {min(1, exactitud + 1.96*ee):.3f})")
```

## Resumen

* El **error de entrenamiento** es un estimador optimista del **error de generalización**; necesitamos datos independientes para estimarlo.
* El error esperado se descompone en **sesgo² + varianza + error irreducible**. Más complejidad → menos sesgo, más varianza.
* **Entrenamiento** ajusta, **validación** decide, **prueba** reporta (una vez). En clasificación, **estratifica**.
* La **validación cruzada** usa mejor los datos y da estimaciones más estables; existen variantes para clases desbalanceadas, grupos y series de tiempo. La **anidada** evalúa honestamente la búsqueda de hiperparámetros.
* Las **curvas de aprendizaje** dicen si más datos ayudarán; las **curvas de validación**, qué complejidad conviene.
* La **fuga de datos** produce modelos que parecen excelentes y no lo son. Todo lo que aprende de los datos va dentro del *pipeline*.

## Ejercicios

1. ¿Por qué el error de entrenamiento subestima el error de generalización? ¿En qué caso sería un estimador insesgado?
2. Un modelo tiene 99% de exactitud en entrenamiento y 75% en validación. ¿Qué diagnóstico haces? Menciona tres acciones.
3. Un modelo tiene 70% en entrenamiento y 69% en validación, y la meta es 90%. ¿Qué diagnóstico haces? ¿Ayudarán más datos?
4. Repite la simulación sesgo-varianza con `n_muestra=200`. ¿Qué le pasa a la varianza del polinomio de grado 12? ¿Y al sesgo?
5. Tienes 5 radiografías por paciente de 300 pacientes. ¿Qué estrategia de validación cruzada usarías? ¿Por qué?
6. Explica por qué `GridSearchCV.best_score_` es optimista y cómo lo corrige la validación cruzada anidada.
7. **Práctica.** Con el conjunto `data/vinos/vino.csv`, grafica la curva de aprendizaje de un árbol de decisión sin límite y la de un árbol con `max_depth=3`. Interprétalas.
8. **Práctica.** Reproduce el experimento de fuga de datos, pero esta vez la fuga es un `StandardScaler` ajustado con todos los datos. ¿Es tan grave como la selección de características? ¿Por qué?

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. Porque los parámetros se eligieron para minimizar precisamente ese error en esos datos. Sería insesgado si el modelo no dependiera de los datos con que se evalúa.
2. Sobreajuste: regularizar o simplificar el modelo, conseguir más datos, reducir características.
3. Subajuste (sesgo alto): más datos no ayudarán; hace falta un modelo más flexible o mejores características.
4. La varianza baja drásticamente; el sesgo apenas cambia (depende de la clase de modelos, no del tamaño de la muestra).
5. `GroupKFold` (o `StratifiedGroupKFold`) usando el identificador del paciente como grupo.
6. Porque es el máximo de muchos puntajes ruidosos (sesgo de selección). La anidada evalúa la búsqueda completa en pliegues externos que no participaron en ella.
7. El árbol sin límite muestra entrenamiento perfecto y brecha grande (varianza); el de profundidad 3, curvas más juntas.
8. Mucho menos grave: el escalador aprende solo medias y desviaciones (poca información del conjunto de prueba), mientras que la selección usa directamente las etiquetas. Aun así, es una mala práctica.
</details>
