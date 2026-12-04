# Capítulo 16. Aprendizaje no supervisado: K-medias

Yann LeCun lo resumió con una metáfora célebre: si la inteligencia fuera un pastel, el aprendizaje no supervisado sería el pastel; el supervisado, el betún, y el aprendizaje por refuerzo, la cereza. La inmensa mayoría de los datos disponibles **no tiene etiquetas**: registros de clientes, imágenes, sensores, textos. Etiquetarlos es caro y lento. El aprendizaje **no supervisado** busca estructura en los datos sin que nadie le diga la respuesta.

La tarea no supervisada más común es el ***clustering*** (**agrupamiento**): identificar grupos de instancias similares. En este capítulo estudiaremos el algoritmo de agrupamiento más famoso, **K-medias** (*K-means*), y en el siguiente veremos alternativas basadas en densidad, jerárquicas y probabilísticas.

En este capítulo:

* repasaremos las **aplicaciones** del agrupamiento;
* derivaremos e implementaremos **K-medias** (el algoritmo de Lloyd) y demostraremos que converge;
* veremos la inicialización **K-medias++** y el problema de los mínimos locales;
* aprenderemos a **elegir $k$** con el método del codo y el **coeficiente de silueta**;
* conoceremos las **limitaciones** de K-medias;
* y lo aplicaremos a **segmentar imágenes**, **regionalizar México**, **preprocesar** datos y hacer **aprendizaje semisupervisado**.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 16.1 ¿Para qué sirve agrupar?

* **Segmentación de clientes**: agrupar clientes por su comportamiento de compra para diseñar campañas o recomendaciones específicas.
* **Análisis exploratorio**: al analizar un conjunto nuevo, agrupar y estudiar cada grupo por separado suele revelar patrones.
* **Reducción de dimensionalidad / ingeniería de características**: reemplazar cada instancia por su afinidad con cada grupo.
* **Detección de anomalías**: una instancia con poca afinidad con todos los grupos es sospechosa.
* **Aprendizaje semisupervisado**: si solo tienes unas pocas etiquetas, puedes propagarlas a todo el grupo.
* **Segmentación de imágenes y compresión**: agrupar píxeles por color.
* **Motores de búsqueda**: encontrar imágenes o documentos parecidos a uno de referencia.

No hay una definición universal de "grupo": depende del contexto y del algoritmo. Algunos buscan instancias alrededor de un **centroide**; otros, regiones **densas** continuas; otros, **jerarquías** de grupos dentro de grupos.

## 16.2 El algoritmo K-medias

Generemos datos con cinco "manchas" para entender el algoritmo:

```python
from sklearn.datasets import make_blobs

centros_reales = np.array([[0.2, 2.3], [-1.5, 2.3], [-2.8, 1.8], [-2.8, 2.8], [-2.8, 1.3]])
X, y_real = make_blobs(n_samples=2000, centers=centros_reales, cluster_std=[0.4, 0.3, 0.1, 0.1, 0.1], random_state=7)
plt.scatter(X[:, 0], X[:, 1], s=2, color="k"); plt.title("¿Cuántos grupos ves?"); plt.show()
```

### El problema de optimización

Dado $k$, K-medias busca $k$ **centroides** $\boldsymbol\mu_1,\dots,\boldsymbol\mu_k$ y una asignación de cada instancia a un grupo $c(i)\in\{1,\dots,k\}$ que minimicen la **inercia** (suma de distancias cuadradas de cada instancia a su centroide):

$$J(c,\boldsymbol\mu) = \sum_{i=1}^n\big\|\mathbf{x}_i - \boldsymbol\mu_{c(i)}\big\|^2.$$

Encontrar el mínimo global es NP-difícil, pero el **algoritmo de Lloyd** encuentra un mínimo local alternando dos pasos fáciles:

1. **Inicialización**: elige $k$ centroides (por ejemplo, $k$ instancias al azar).
2. **Asignación**: asigna cada instancia al centroide más cercano: $c(i) = \arg\min_j\|\mathbf{x}_i-\boldsymbol\mu_j\|^2$.
3. **Actualización**: mueve cada centroide al **promedio** de las instancias asignadas: $\boldsymbol\mu_j = \frac{1}{|C_j|}\sum_{i\in C_j}\mathbf{x}_i$.
4. Repite 2 y 3 hasta que los centroides dejen de moverse.

### ¿Por qué converge?

* El paso de asignación, con los centroides fijos, elige para cada instancia el centroide que minimiza su término: **no puede aumentar** $J$.
* El paso de actualización, con las asignaciones fijas, minimiza $\sum_{i\in C_j}\|\mathbf{x}_i-\boldsymbol\mu\|^2$ respecto a $\boldsymbol\mu$. Derivando e igualando a cero: $-2\sum_{i\in C_j}(\mathbf{x}_i-\boldsymbol\mu) = 0\Rightarrow\boldsymbol\mu = \bar{\mathbf{x}}_{C_j}$. El promedio es el óptimo: **tampoco puede aumentar** $J$.

$J$ es no negativa y nunca aumenta; como hay un número finito de asignaciones posibles, el algoritmo **termina** en un número finito de pasos (normalmente muy pocos). Pero solo garantiza un **mínimo local**.

### Implementación desde cero

```python
def kmedias(X, k, n_iter=100, semilla=0):
    rng = np.random.default_rng(semilla)
    centroides = X[rng.choice(len(X), k, replace=False)]
    historia = [centroides.copy()]
    for _ in range(n_iter):
        distancias = ((X[:, None, :] - centroides[None, :, :]) ** 2).sum(axis=2)   # n × k
        etiquetas = distancias.argmin(axis=1)                                      # paso de asignación
        nuevos = np.array([X[etiquetas == j].mean(axis=0) if np.any(etiquetas == j) else centroides[j]
                           for j in range(k)])                                     # paso de actualización
        historia.append(nuevos.copy())
        if np.allclose(nuevos, centroides):
            break
        centroides = nuevos
    inercia = ((X - centroides[etiquetas]) ** 2).sum()
    return etiquetas, centroides, inercia, historia

etiquetas, centroides, inercia, historia = kmedias(X, k=5, semilla=3)
print(f"Convergió en {len(historia) - 1} iteraciones; inercia = {inercia:.2f}")

fig, ejes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
for eje, paso in zip(ejes, [0, 1, 3, len(historia) - 1]):
    C = historia[paso]
    asign = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
    eje.scatter(X[:, 0], X[:, 1], c=asign, s=2, cmap="tab10")
    eje.scatter(C[:, 0], C[:, 1], marker="X", s=200, c="k", edgecolor="w")
    eje.set_title(f"Iteración {paso}")
plt.tight_layout(); plt.show()
```

Con scikit-learn:

```python
from sklearn.cluster import KMeans

km = KMeans(n_clusters=5, n_init=10, random_state=0).fit(X)
print("Centroides:\n", km.cluster_centers_.round(2))
print(f"Inercia: {km.inertia_:.2f}")
nuevos = np.array([[0, 2], [3, 2], [-3, 3], [-3, 2.5]])
print("Grupos de instancias nuevas:", km.predict(nuevos))
```

```python
from sklearn.inspection import DecisionBoundaryDisplay

DecisionBoundaryDisplay.from_estimator(km, X, response_method="predict", cmap="Pastel1", alpha=0.6, grid_resolution=500)
plt.scatter(X[:, 0], X[:, 1], s=2, color="k")
plt.scatter(*km.cluster_centers_.T, marker="X", s=200, c="r", edgecolor="w")
plt.title("Las fronteras de K-medias forman un diagrama de Voronoi"); plt.show()
```

Las regiones de K-medias forman un **diagrama de Voronoi**: cada punto del plano pertenece al centroide más cercano, y las fronteras son mediatrices entre pares de centroides. Fíjate en que algunas instancias de la mancha grande cerca de la frontera quedan asignadas al grupo equivocado: K-medias solo mira la distancia al centroide, no el tamaño ni la dispersión de cada grupo.

### Asignación dura y suave

`predict` da una asignación **dura** (un solo grupo). `transform` da la distancia de cada instancia a **todos** los centroides, una especie de asignación suave. Esto convierte K-medias en una técnica de reducción de dimensionalidad no lineal: cada instancia queda descrita por $k$ números.

```python
print(km.transform(nuevos).round(2))
```

## 16.3 Inicialización y mínimos locales

Como el algoritmo solo garantiza un mínimo local, una mala inicialización puede dar una solución pobre:

```python
fig, ejes = plt.subplots(1, 2, figsize=(14, 4.5))
for eje, semilla in zip(ejes, [5, 11]):
    malo = KMeans(n_clusters=5, init="random", n_init=1, random_state=semilla).fit(X)
    eje.scatter(X[:, 0], X[:, 1], c=malo.labels_, s=2, cmap="tab10")
    eje.scatter(*malo.cluster_centers_.T, marker="X", s=200, c="k", edgecolor="w")
    eje.set_title(f"Inicialización aleatoria (semilla {semilla}): inercia {malo.inertia_:.1f}")
plt.tight_layout(); plt.show()
```

Dos remedios, que scikit-learn aplica por defecto:

1. **Varias inicializaciones** (`n_init`): se ejecuta el algoritmo varias veces y se conserva la solución de **menor inercia**.
2. **K-medias++** (`init="k-means++"`, Arthur y Vassilvitskii, 2007): elige los centroides iniciales **alejados entre sí**. El primero se elige al azar; cada uno de los siguientes se elige con probabilidad proporcional a $D(\mathbf{x})^2$, la distancia cuadrada al centroide ya elegido más cercano. Garantiza una solución esperada a lo más $O(\log k)$ veces peor que la óptima, y en la práctica reduce drásticamente las corridas necesarias.

```python
for init in ["random", "k-means++"]:
    inercias = [KMeans(n_clusters=5, init=init, n_init=1, random_state=s).fit(X).inertia_ for s in range(50)]
    print(f"{init:<10}: inercia media en 50 corridas = {np.mean(inercias):7.2f}, peor = {np.max(inercias):7.2f}, "
          f"mejor = {np.min(inercias):.2f}")
```

### K-medias por mini-lotes

Para conjuntos muy grandes, `MiniBatchKMeans` actualiza los centroides con **pequeños lotes** de instancias en cada iteración. Su gran ventaja es que permite datos que **no caben en memoria** (`partial_fit`) y, con conjuntos realmente enormes y de muchas dimensiones, es varias veces más rápido; a cambio, su inercia es algo mayor. Con datos moderados, como los 200 000 puntos en 2D de este ejemplo, la implementación estándar (muy optimizada) puede ser incluso más rápida:

```python
from sklearn.cluster import MiniBatchKMeans
import time

X_grande, _ = make_blobs(n_samples=200_000, centers=8, random_state=0)
for modelo in [KMeans(n_clusters=8, n_init=3, random_state=0), MiniBatchKMeans(n_clusters=8, n_init=3, random_state=0)]:
    t0 = time.perf_counter(); modelo.fit(X_grande)
    print(f"{type(modelo).__name__:<16} {time.perf_counter() - t0:5.2f} s, inercia = {modelo.inertia_:,.0f}")
```

## 16.4 ¿Cuántos grupos?

En nuestro ejemplo sabíamos que había 5 grupos, pero en general no. Y no podemos elegir $k$ minimizando la inercia: **la inercia siempre disminuye al aumentar $k$** (con $k=n$ es cero).

### El método del codo

Graficamos la inercia contra $k$ y buscamos el "codo": el punto a partir del cual aumentar $k$ ya no reduce mucho la inercia.

```python
ks = range(1, 11)
modelos_k = [KMeans(n_clusters=k, n_init=10, random_state=0).fit(X) for k in ks]
plt.plot(ks, [m.inertia_ for m in modelos_k], "o-")
plt.annotate("codo", xy=(4, modelos_k[3].inertia_), xytext=(5.5, 1500), arrowprops=dict(arrowstyle="->"))
plt.xlabel("k"); plt.ylabel("Inercia"); plt.title("Método del codo"); plt.show()
```

El codo aparece en $k=4$: las dos manchas cercanas de la izquierda se confunden en una. El método es un poco subjetivo.

### El coeficiente de silueta

Para cada instancia $i$, sea $a_i$ la distancia media a las **demás instancias de su grupo** (cohesión) y $b_i$ la distancia media a las instancias del **grupo vecino más cercano** (separación). Su **silueta** es

$$s_i = \frac{b_i - a_i}{\max(a_i,b_i)}\in[-1,1].$$

* $s_i\approx+1$: la instancia está bien dentro de su grupo y lejos de los demás.
* $s_i\approx0$: está en la frontera entre dos grupos.
* $s_i\approx-1$: probablemente está en el grupo equivocado.

El **coeficiente de silueta** es el promedio de $s_i$ sobre todas las instancias.

```python
from sklearn.metrics import silhouette_score, silhouette_samples

siluetas = [silhouette_score(X, m.labels_) for m in modelos_k[1:]]
print({k: round(s, 3) for k, s in zip(list(ks)[1:], siluetas)})
plt.plot(list(ks)[1:], siluetas, "o-"); plt.xlabel("k"); plt.ylabel("Coeficiente de silueta")
plt.title("La silueta favorece k = 4 y k = 5"); plt.show()
```

El **diagrama de silueta** es aún más informativo: muestra la silueta de cada instancia, ordenada y agrupada. El ancho de cada "cuchillo" es el tamaño del grupo, y la línea punteada es el coeficiente promedio.

```python
fig, ejes = plt.subplots(1, 4, figsize=(18, 5), sharey=True)
for eje, k in zip(ejes, [3, 4, 5, 6]):
    etiq = modelos_k[k - 1].labels_
    s = silhouette_samples(X, etiq)
    pos = 0
    for j in range(k):
        sj = np.sort(s[etiq == j])
        eje.fill_betweenx(np.arange(pos, pos + len(sj)), 0, sj, alpha=0.7, color=plt.cm.Spectral(j / k))
        pos += len(sj) + 20
    eje.axvline(s.mean(), color="k", ls="--"); eje.set_title(f"k = {k}"); eje.set_xlabel("Silueta")
plt.tight_layout(); plt.show()
```

Con $k=5$ todos los grupos superan la silueta promedio y tienen tamaños razonables; con $k=4$, uno de los grupos es mucho más grande (dos manchas fusionadas). Elegiríamos $k=5$.

## 16.5 Limitaciones de K-medias

K-medias es rápido y escalable, pero supone implícitamente que los grupos son **esféricos**, de **tamaño parecido** y de **densidad parecida**. Cuando no es así, falla:

```python
from sklearn.datasets import make_moons

fig, ejes = plt.subplots(1, 3, figsize=(18, 4.5))
X_elip, _ = make_blobs(n_samples=1000, centers=3, random_state=170)
X_elip = X_elip @ np.array([[0.6, -0.6], [-0.4, 0.8]])
X_lunas, _ = make_moons(n_samples=600, noise=0.06, random_state=0)
X_dens = np.r_[np.random.normal(0, 0.3, (500, 2)), np.random.normal([3, 0], 1.5, (100, 2))]
for eje, (XX, k, titulo) in zip(ejes, [(X_elip, 3, "Grupos elípticos"), (X_lunas, 2, "Grupos no convexos"),
                                       (X_dens, 2, "Densidades y tamaños distintos")]):
    et = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(XX)
    eje.scatter(XX[:, 0], XX[:, 1], c=et, s=5, cmap="viridis"); eje.set_title(titulo)
plt.tight_layout(); plt.show()
```

Para estos casos funcionan mejor DBSCAN, los modelos de mezclas gaussianas o el agrupamiento espectral (capítulo 17).

**Escalar los datos** antes de aplicar K-medias es tan importante como en KNN o SVM: la distancia euclidiana está en el corazón del algoritmo. (Escalar no garantiza grupos esféricos, pero ayuda).

## 16.6 Aplicación: segmentación de imágenes por color

La **segmentación por color** agrupa píxeles con colores parecidos. Cada píxel es una instancia con tres características (rojo, verde, azul); agrupamos con K-medias y reemplazamos cada píxel por el color de su centroide. Esto también es una forma de **compresión**: la imagen se describe con $k$ colores.

```python
from sklearn.datasets import load_sample_image

imagen = load_sample_image("china.jpg") / 255.0
pixeles = imagen.reshape(-1, 3)
fig, ejes = plt.subplots(2, 3, figsize=(16, 7.5))
ejes[0, 0].imshow(imagen); ejes[0, 0].set_title("Original")
for eje, k in zip(ejes.ravel()[1:], [2, 4, 8, 16]):
    km_img = KMeans(n_clusters=k, n_init=3, random_state=42).fit(pixeles[::7])   # submuestra para acelerar
    segmentada = km_img.cluster_centers_[km_img.predict(pixeles)].reshape(imagen.shape)
    eje.imshow(segmentada); eje.set_title(f"{k} colores")
ejes[1, 2].axis("off")
for e in ejes.ravel(): e.axis("off"); e.grid(False)
plt.tight_layout(); plt.show()
```

## 16.7 Aplicación: regionalizar México

Agrupemos los 5 000 municipios del archivo `municipios_extendido.csv` según su ubicación geográfica. ¿Qué "regiones" propone K-medias? (Usamos las coordenadas tal cual, como aproximación plana; en sentido estricto, convendría proyectarlas).

```python
muni = pd.read_csv("data/ciudades_mex/municipios_extendido.csv", encoding="utf-8-sig")
coords = muni[["LONGITUD_DECIMAL", "LATITUD_DECIMAL"]].to_numpy()

sil_mx = {k: silhouette_score(coords, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(coords),
                              sample_size=2000, random_state=0) for k in range(3, 11)}
print({k: round(v, 3) for k, v in sil_mx.items()})

km_mx = KMeans(n_clusters=6, n_init=10, random_state=0).fit(coords)
plt.figure(figsize=(10, 6.5))
plt.scatter(coords[:, 0], coords[:, 1], c=km_mx.labels_, s=3, cmap="tab10")
plt.scatter(*km_mx.cluster_centers_.T, marker="*", s=400, c="k", edgecolor="w")
plt.xlabel("Longitud"); plt.ylabel("Latitud"); plt.gca().set_aspect("equal")
plt.title("Seis regiones de México según la ubicación de sus municipios"); plt.show()
```

La silueta es bastante plana entre $k=3$ y $k=7$ (todas alrededor de 0.5): no hay una división "natural" obvia, así que la elección depende del uso. Elegimos $k=6$ para obtener regiones de un tamaño útil. Esto es muy común en problemas reales: las métricas internas orientan, pero la decisión final la toma el conocimiento del problema.

```python
resumen = pd.crosstab(km_mx.labels_, muni["NOM_ENT"])
resumen.apply(lambda fila: ", ".join(fila[fila > 0].sort_values(ascending=False).index[:6]), axis=1).to_frame("principales estados")
```

Como la mayoría de los municipios está en el centro y sur del país (Oaxaca, por sí solo, tiene 570), K-medias dedica cuatro grupos a esa zona densa y solo dos al enorme norte del país. Los centroides se van "donde están los datos": algo a tener en cuenta al interpretar cualquier agrupamiento.

## 16.8 Aplicación: K-medias como preprocesamiento

Las distancias a los centroides pueden servir como **nuevas características**. Con el conjunto de dígitos escritos a mano (8×8 píxeles, 10 clases), probemos a agrupar en $k$ grupos y entrenar una regresión logística sobre las $k$ distancias:

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

X_dig, y_dig = load_digits(return_X_y=True)
Xd_ent, Xd_pru, yd_ent, yd_pru = train_test_split(X_dig, y_dig, random_state=42)

base = LogisticRegression(max_iter=10_000).fit(Xd_ent, yd_ent)
print(f"Regresión logística sobre los 64 píxeles: {base.score(Xd_pru, yd_pru):.4f}")

pipe = make_pipeline(KMeans(random_state=42, n_init=3), LogisticRegression(max_iter=10_000))
gs = GridSearchCV(pipe, {"kmeans__n_clusters": [20, 50, 80, 110, 140]}, cv=3).fit(Xd_ent, yd_ent)
print(f"Mejor k: {gs.best_params_['kmeans__n_clusters']}; exactitud en prueba: {gs.score(Xd_pru, yd_pru):.4f}")
```

Representar cada dígito por su distancia a "prototipos" de dígitos captura su forma de manera no lineal y mejora la clasificación.

## 16.9 Aplicación: aprendizaje semisupervisado

Supón que tienes 1 347 imágenes de dígitos pero solo puedes pagar para etiquetar **50**. Si eliges esas 50 al azar, una regresión logística alcanza cierta exactitud. Pero podemos elegirlas con más inteligencia:

1. Agrupar las imágenes en 50 grupos.
2. Etiquetar a mano solo la imagen **más cercana a cada centroide** (la más representativa de cada grupo).
3. **Propagar** la etiqueta a las demás imágenes del grupo (o al menos a las más cercanas al centroide).

```python
k = 50
rng = np.random.default_rng(0)
idx_azar = rng.choice(len(Xd_ent), k, replace=False)
azar = LogisticRegression(max_iter=10_000).fit(Xd_ent[idx_azar], yd_ent[idx_azar])
print(f"50 etiquetas al azar:                  {azar.score(Xd_pru, yd_pru):.4f}")

km_dig = KMeans(n_clusters=k, n_init=10, random_state=42)
dist = km_dig.fit_transform(Xd_ent)
idx_repr = dist.argmin(axis=0)                     # la imagen más cercana a cada centroide
y_repr = yd_ent[idx_repr]                          # (en la vida real: las etiquetaría una persona)
repr_ = LogisticRegression(max_iter=10_000).fit(Xd_ent[idx_repr], y_repr)
print(f"50 etiquetas representativas:          {repr_.score(Xd_pru, yd_pru):.4f}")

y_prop = y_repr[km_dig.labels_]                    # propagar la etiqueta a todo el grupo
prop = LogisticRegression(max_iter=10_000).fit(Xd_ent, y_prop)
print(f"Propagación a todo el grupo:           {prop.score(Xd_pru, yd_pru):.4f}")

d_propia = dist[np.arange(len(Xd_ent)), km_dig.labels_]
cerca = np.zeros(len(Xd_ent), bool)
for j in range(k):
    en_j = km_dig.labels_ == j
    cerca[en_j] = d_propia[en_j] <= np.percentile(d_propia[en_j], 50)
parcial = LogisticRegression(max_iter=10_000).fit(Xd_ent[cerca], y_prop[cerca])
print(f"Propagación al 50% más cercano:        {parcial.score(Xd_pru, yd_pru):.4f}")
print(f"Exactitud de las etiquetas propagadas (50% más cercano): {(y_prop[cerca] == yd_ent[cerca]).mean():.4f}")
fig, ejes = plt.subplots(2, 10, figsize=(12, 2.8))
for eje, i in zip(ejes.ravel(), idx_repr[:20]):
    eje.imshow(Xd_ent[i].reshape(8, 8), cmap="binary"); eje.axis("off"); eje.set_title(yd_ent[i], fontsize=9)
plt.suptitle("Algunas imágenes representativas (las que una persona etiquetaría)"); plt.show()
```

Con el mismo presupuesto de 50 etiquetas, elegirlas y propagarlas con inteligencia mejora mucho el resultado. Esta idea es el germen del **aprendizaje activo** y de muchas técnicas modernas de autoentrenamiento.

## Resumen

* El **agrupamiento** busca grupos de instancias similares sin etiquetas; sirve para segmentar, explorar, detectar anomalías, preprocesar y propagar etiquetas.
* **K-medias** minimiza la **inercia** alternando asignación (centroide más cercano) y actualización (promedio). Converge siempre, pero a un mínimo local.
* **K-medias++** y varias inicializaciones (`n_init`) evitan malas soluciones; **MiniBatchKMeans** escala a datos enormes.
* Para elegir $k$: el **codo** de la inercia y, mejor, el **coeficiente** y el **diagrama de silueta**.
* K-medias supone grupos **esféricos** de tamaño y densidad similares, y requiere escalar los datos.
* Aplicaciones: segmentación de imágenes, regionalización, nuevas características y aprendizaje **semisupervisado**.

## Ejercicios

1. Demuestra que, para un conjunto fijo de puntos, el vector $\boldsymbol\mu$ que minimiza $\sum_i\|\mathbf{x}_i-\boldsymbol\mu\|^2$ es su promedio.
2. ¿Por qué no se puede elegir $k$ minimizando la inercia?
3. Calcula a mano la silueta de una instancia con $a_i = 2$ y $b_i = 5$. ¿Y con $a_i = 5$, $b_i = 2$?
4. ¿Por qué K-medias falla con los datos en forma de lunas?
5. **Práctica.** Agrupa los vinos (`data/vinos/vino.csv`, sin la columna `target`) con K-medias, con y sin escalado. Compara los grupos con las tres clases reales usando `adjusted_rand_score`.
6. **Práctica.** Agrupa los pingüinos por sus cuatro medidas numéricas (escaladas). ¿Qué $k$ sugiere la silueta? ¿Corresponden los grupos a las especies? ¿Al sexo?
7. **Práctica.** Detección de anomalías: usa la distancia de cada dígito a su centroide más cercano para encontrar las 10 imágenes "más raras" y visualízalas.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. El gradiente es $-2\sum_i(\mathbf{x}_i-\boldsymbol\mu)$; igualándolo a cero, $\boldsymbol\mu = \frac1n\sum_i\mathbf{x}_i$. La función es convexa, así que es el mínimo.
2. Porque la inercia disminuye siempre al aumentar $k$, hasta valer 0 con $k=n$.
3. $(5-2)/5 = 0.6$ (bien asignada); $(2-5)/5 = -0.6$ (probablemente mal asignada).
4. Porque las fronteras de K-medias son rectas (Voronoi) y cada grupo es "redondo" alrededor de su centroide; las lunas no son convexas.
5. Sin escalar, `proline` domina y el ARI es bajo (≈ 0.37); escalando, sube a ≈ 0.9.
6. La silueta suele favorecer $k=2$ (Gentoo contra el resto) o $k=3$; con $k=3$ los grupos se parecen bastante a las especies.
7. Usa `km.transform(X).min(axis=1)` y ordena.
</details>
