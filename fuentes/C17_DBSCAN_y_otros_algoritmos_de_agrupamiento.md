# Capítulo 17. DBSCAN y otros algoritmos de agrupamiento

En el capítulo anterior vimos que K-medias supone grupos esféricos, de tamaño y densidad similares, y que hay que decirle cuántos grupos buscar. Muchos problemas reales no cumplen esos supuestos: las zonas urbanas tienen formas irregulares, los clientes forman segmentos alargados, y siempre hay **ruido** (instancias que no pertenecen a ningún grupo).

En este capítulo estudiaremos tres familias de algoritmos que abordan esas limitaciones:

* **basados en densidad**: **DBSCAN** y **HDBSCAN**, que definen un grupo como una región densa y continua, y detectan ruido;
* **jerárquicos**: el **agrupamiento aglomerativo** y los **dendrogramas**;
* **probabilísticos**: los **modelos de mezclas gaussianas** (GMM) y el algoritmo **EM**, que además permiten estimar densidades y detectar anomalías.

Terminaremos con una comparación sistemática y con las métricas para **evaluar** agrupamientos.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 17.1 DBSCAN

**DBSCAN** (*Density-Based Spatial Clustering of Applications with Noise*, Ester et al., 1996) define los grupos como **regiones de alta densidad separadas por regiones de baja densidad**. Tiene dos hiperparámetros: un radio $\varepsilon$ (`eps`) y un mínimo de instancias (`min_samples`).

* El **vecindario $\varepsilon$** de una instancia son las instancias a distancia $\le\varepsilon$ de ella.
* Una instancia es **núcleo** (*core*) si su vecindario $\varepsilon$ contiene al menos `min_samples` instancias (incluida ella misma): está en una región densa.
* Todas las instancias en el vecindario de un núcleo pertenecen a su mismo grupo. Así, una cadena de núcleos vecinos forma un único grupo, **de cualquier forma**.
* Una instancia que no es núcleo pero está en el vecindario de uno es de **borde**.
* Una instancia que no es núcleo ni está en el vecindario de ninguno es **ruido** (etiqueta $-1$).

El algoritmo es sencillo: para cada núcleo no visitado, crea un grupo y lo expande recorriendo (como en una búsqueda en anchura) todos los núcleos alcanzables desde él, añadiendo también sus instancias de borde.

```python
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN, KMeans

X, y = make_moons(n_samples=1000, noise=0.05, random_state=42)

def dibuja_dbscan(db, X, eje, titulo=""):
    nucleo = np.zeros(len(X), bool); nucleo[db.core_sample_indices_] = True
    ruido = db.labels_ == -1
    borde = ~nucleo & ~ruido
    eje.scatter(*X[nucleo].T, c=db.labels_[nucleo], s=25, cmap="Paired", marker="o")
    eje.scatter(*X[borde].T, c=db.labels_[borde], s=25, cmap="Paired", marker="^", edgecolor="k", linewidth=0.3)
    eje.scatter(*X[ruido].T, c="r", s=40, marker="x")
    n_grupos = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    eje.set_title(f"{titulo}{n_grupos} grupos, {ruido.sum()} puntos de ruido")

fig, ejes = plt.subplots(1, 3, figsize=(18, 4.5))
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
ejes[0].scatter(*X.T, c=km.labels_, s=10, cmap="Paired"); ejes[0].set_title("K-medias (k = 2)")
dibuja_dbscan(DBSCAN(eps=0.05, min_samples=5).fit(X), X, ejes[1], "DBSCAN eps = 0.05: ")
dibuja_dbscan(DBSCAN(eps=0.2, min_samples=5).fit(X), X, ejes[2], "DBSCAN eps = 0.2: ")
plt.tight_layout(); plt.show()
```

Con un `eps` demasiado pequeño, la densidad requerida es tan alta que muchas instancias quedan como ruido y las lunas se fragmentan. Con `eps=0.2`, DBSCAN separa perfectamente las dos lunas, algo imposible para K-medias. (Círculos: núcleos; triángulos: bordes; cruces rojas: ruido).

### Elegir `eps`: la gráfica de distancias $k$

Una heurística práctica: calcula, para cada instancia, la distancia a su $k$-ésimo vecino más cercano (con $k$ = `min_samples`), ordénalas y grafica. Las instancias en zonas densas tienen distancias pequeñas; el ruido, grandes. Un buen `eps` está en el "codo" de la curva.

```python
from sklearn.neighbors import NearestNeighbors

k = 5
dist_k = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)[0][:, -1]
plt.plot(np.sort(dist_k)); plt.axhline(0.2, color="r", ls="--", label="eps = 0.2")
plt.ylabel(f"Distancia al {k}º vecino"); plt.xlabel("Instancias ordenadas"); plt.legend()
plt.title("Gráfica de distancias k: el codo sugiere eps"); plt.show()
```

Una regla común para `min_samples` es tomarlo al menos igual a la dimensión más uno, y mayor (por ejemplo, $2m$) si los datos son ruidosos.

### DBSCAN no predice: combinarlo con un clasificador

`DBSCAN` no tiene método `predict`: no sabe asignar instancias nuevas. Esto es una decisión de diseño: según el problema, conviene un clasificador u otro. Lo más natural es entrenar un **KNN** con los núcleos:

```python
from sklearn.neighbors import KNeighborsClassifier

db = DBSCAN(eps=0.2, min_samples=5).fit(X)
knn = KNeighborsClassifier(n_neighbors=50).fit(db.components_, db.labels_[db.core_sample_indices_])
nuevos = np.array([[-0.5, 0], [0, 0.5], [1, -0.1], [2, 1]])
print("Grupos predichos:", knn.predict(nuevos))
print("Probabilidades:\n", knn.predict_proba(nuevos).round(2))

# Para marcar como anomalías las instancias nuevas lejanas a todos los núcleos:
dist, _ = knn.kneighbors(nuevos, n_neighbors=1)
print("¿Anomalía (más lejos que eps del núcleo más cercano)?", (dist.ravel() > 0.2))
```

### Ventajas y limitaciones

DBSCAN encuentra grupos de **cualquier forma**, determina **por sí solo** el número de grupos, es **robusto a atípicos** (los etiqueta como ruido) y tiene solo dos hiperparámetros. Su complejidad es aproximadamente $O(n\log n)$ con un índice espacial. Su gran limitación: usa **una sola densidad** (`eps`) para todo el conjunto, así que falla si los grupos tienen densidades muy distintas.

## 17.2 HDBSCAN: densidades variables

**HDBSCAN** (*Hierarchical DBSCAN*, Campello, Moulavi y Sander, 2013) ejecuta conceptualmente DBSCAN para **todos** los valores de `eps` a la vez, construye la jerarquía de grupos resultante y extrae los grupos más **estables** (los que persisten en un rango amplio de densidades). Solo requiere `min_cluster_size`, y maneja grupos de densidades distintas. Está en scikit-learn desde la versión 1.3.

```python
from sklearn.cluster import HDBSCAN
from sklearn.datasets import make_blobs

rng = np.random.default_rng(0)
X_dens = np.r_[make_blobs(400, centers=[[0, 0]], cluster_std=0.3, random_state=0)[0],
               make_blobs(400, centers=[[3, 3]], cluster_std=1.2, random_state=1)[0],
               make_blobs(100, centers=[[-3, 3]], cluster_std=0.15, random_state=2)[0],
               rng.uniform(-6, 8, (60, 2))]

fig, ejes = plt.subplots(1, 3, figsize=(18, 4.8))
for eje, (modelo, titulo) in zip(ejes, [(DBSCAN(eps=0.3, min_samples=10), "DBSCAN eps = 0.3"),
                                        (DBSCAN(eps=0.8, min_samples=10), "DBSCAN eps = 0.8"),
                                        (HDBSCAN(min_cluster_size=30), "HDBSCAN min_cluster_size = 30")]):
    et = modelo.fit_predict(X_dens)
    eje.scatter(*X_dens[et >= 0].T, c=et[et >= 0], s=8, cmap="tab10")
    eje.scatter(*X_dens[et == -1].T, c="lightgray", s=8, marker="x")
    eje.set_title(f"{titulo}: {et.max() + 1} grupos, {np.sum(et == -1)} de ruido")
plt.tight_layout(); plt.show()
```

Con `eps` pequeño, DBSCAN solo reconoce bien los grupos compactos: fragmenta el grupo disperso en pedazos y declara ruido buena parte de él. Con `eps` grande, fusiona el grupo compacto central con el disperso. HDBSCAN se adapta a cada densidad y encuentra los tres grupos.

## 17.3 Agrupamiento jerárquico aglomerativo

El **agrupamiento aglomerativo** construye una **jerarquía** de abajo hacia arriba:

1. Empieza con cada instancia como un grupo propio.
2. En cada paso, **fusiona los dos grupos más cercanos**.
3. Termina cuando queda un solo grupo.

El resultado es un árbol binario de fusiones, el **dendrograma**, que se puede "cortar" a cualquier altura para obtener el número de grupos deseado. La clave es cómo se mide la distancia entre **grupos** (el **enlace**, *linkage*):

| Enlace | Distancia entre grupos $A$ y $B$ | Comportamiento |
|---|---|---|
| Simple (*single*) | Mínima distancia entre un punto de $A$ y uno de $B$ | Encadena; encuentra formas alargadas; sensible al ruido |
| Completo (*complete*) | Máxima distancia | Grupos compactos de diámetro similar |
| Promedio (*average*) | Distancia media entre todos los pares | Intermedio |
| Ward | Aumento de la inercia total al fusionar | Grupos compactos y de tamaño similar (como K-medias); el más usado |

```python
from scipy.cluster.hierarchy import linkage, dendrogram

vino = pd.read_csv("data/vinos/vino.csv")
from sklearn.preprocessing import StandardScaler
Z_vino = StandardScaler().fit_transform(vino.drop(columns="target"))

enlace = linkage(Z_vino, method="ward")
plt.figure(figsize=(14, 5))
dendrogram(enlace, truncate_mode="lastp", p=30, leaf_rotation=90, color_threshold=15)
plt.axhline(15, color="r", ls="--"); plt.ylabel("Distancia de fusión (Ward)")
plt.title("Dendrograma de los vinos (últimas 30 fusiones). Cortar en la línea roja da 3 grupos"); plt.show()
```

La **altura** de cada fusión indica cuán distintos eran los grupos fusionados. Un salto grande sugiere un buen lugar para cortar: aquí, el dendrograma sugiere claramente 3 grupos (y efectivamente hay tres variedades de uva).

```python
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

for enlace_tipo in ["ward", "complete", "average", "single"]:
    et = AgglomerativeClustering(n_clusters=3, linkage=enlace_tipo).fit_predict(Z_vino)
    tamaños = np.bincount(et)
    print(f"{enlace_tipo:<9} ARI con las variedades reales = {adjusted_rand_score(vino['target'], et):.3f};  tamaños: {tamaños}")
```

Los enlaces simple y promedio producen un grupo gigante y dos diminutos (encadenan casi todo), mientras que Ward recupera bastante bien las tres variedades (ARI ≈ 0.79). El **índice de Rand ajustado** (ARI) mide la coincidencia con las etiquetas reales: 1 es coincidencia perfecta y ≈ 0, asignación aleatoria (lo veremos en la sección 17.6).

En cambio, para formas no convexas el enlace simple es justo lo que se necesita:

```python
fig, ejes = plt.subplots(1, 2, figsize=(13, 4.3))
for eje, enlace_tipo in zip(ejes, ["ward", "single"]):
    et = AgglomerativeClustering(n_clusters=2, linkage=enlace_tipo).fit_predict(X)
    eje.scatter(*X.T, c=et, s=8, cmap="Paired"); eje.set_title(f"Aglomerativo, enlace {enlace_tipo}")
plt.tight_layout(); plt.show()
```

El agrupamiento aglomerativo escala mal con datos grandes (al menos $O(n^2)$ en memoria y tiempo), salvo que se le dé una **matriz de conectividad** dispersa (por ejemplo, de los $k$ vecinos más cercanos), que limita las fusiones a vecinos.

## 17.4 Modelos de mezclas gaussianas

Un **modelo de mezclas gaussianas** (GMM) es un modelo **probabilístico**: supone que los datos se generaron a partir de una mezcla de $k$ distribuciones gaussianas (normales multivariadas) con parámetros desconocidos. Para generar cada instancia:

1. Se elige un componente $z\in\{1,\dots,k\}$ con probabilidades $\phi_1,\dots,\phi_k$ (los **pesos** de la mezcla).
2. Se genera $\mathbf{x}\sim\mathcal{N}(\boldsymbol\mu_z,\Sigma_z)$.

La densidad resultante es $p(\mathbf{x}) = \sum_{j=1}^k\phi_j\,\mathcal{N}(\mathbf{x}\mid\boldsymbol\mu_j,\Sigma_j)$. Cada grupo puede ser un **elipsoide** con su propia forma, tamaño, densidad y orientación (dada por la matriz de covarianza $\Sigma_j$).

### El algoritmo EM

No observamos $z$ (es una **variable latente**), así que no podemos estimar los parámetros directamente. El algoritmo **Esperanza-Maximización** (EM) generaliza la idea de K-medias:

* **Paso E** (esperanza): con los parámetros actuales, calcula para cada instancia la probabilidad de que venga de cada componente (la **responsabilidad**):
$$\gamma_{ij} = \frac{\phi_j\,\mathcal{N}(\mathbf{x}_i\mid\boldsymbol\mu_j,\Sigma_j)}{\sum_l\phi_l\,\mathcal{N}(\mathbf{x}_i\mid\boldsymbol\mu_l,\Sigma_l)}.$$
* **Paso M** (maximización): reestima cada componente usando **todas** las instancias, ponderadas por su responsabilidad:
$$\phi_j = \frac1n\sum_i\gamma_{ij},\quad\boldsymbol\mu_j = \frac{\sum_i\gamma_{ij}\mathbf{x}_i}{\sum_i\gamma_{ij}},\quad\Sigma_j = \frac{\sum_i\gamma_{ij}(\mathbf{x}_i-\boldsymbol\mu_j)(\mathbf{x}_i-\boldsymbol\mu_j)^T}{\sum_i\gamma_{ij}}.$$

Es como K-medias con **asignaciones suaves** y grupos elípticos. Cada iteración aumenta la verosimilitud, y se converge a un máximo local (por eso también se usan varias inicializaciones, `n_init`).

```python
from sklearn.mixture import GaussianMixture

X_elip, y_elip = make_blobs(n_samples=1000, centers=3, random_state=170)
X_elip = X_elip @ np.array([[0.6, -0.6], [-0.4, 0.8]])

gm = GaussianMixture(n_components=3, n_init=10, random_state=42).fit(X_elip)
print("Pesos:", gm.weights_.round(3))
print("Medias:\n", gm.means_.round(2))
print("¿Convergió?", gm.converged_, "en", gm.n_iter_, "iteraciones")

x0, x1 = np.meshgrid(np.linspace(-7, 6, 300), np.linspace(-6, 6, 300))
log_dens = gm.score_samples(np.c_[x0.ravel(), x1.ravel()]).reshape(x0.shape)
fig, ejes = plt.subplots(1, 2, figsize=(14, 5))
ejes[0].scatter(*X_elip.T, c=KMeans(3, n_init=10, random_state=0).fit_predict(X_elip), s=6, cmap="viridis")
ejes[0].set_title("K-medias")
ejes[1].contourf(x0, x1, -log_dens, levels=np.logspace(0, 2, 12), cmap="viridis_r", alpha=0.4)
ejes[1].scatter(*X_elip.T, c=gm.predict(X_elip), s=6, cmap="viridis")
ejes[1].set_title("Mezcla gaussiana (curvas: densidad estimada)")
plt.tight_layout(); plt.show()
print(f"ARI K-medias: {adjusted_rand_score(y_elip, KMeans(3, n_init=10, random_state=0).fit_predict(X_elip)):.3f}   "
      f"ARI GMM: {adjusted_rand_score(y_elip, gm.predict(X_elip)):.3f}")
```

Un GMM da **asignaciones suaves** (`predict_proba`) y, como es un modelo **generativo**, puede producir instancias nuevas (`sample`) y estimar la **densidad** en cualquier punto (`score_samples` devuelve el logaritmo de la densidad):

```python
print("Probabilidades de pertenencia:\n", gm.predict_proba(X_elip[:3]).round(3))
X_nuevos, comp = gm.sample(5)
print("Instancias generadas:\n", X_nuevos.round(2), "\nde los componentes", comp)
```

### Tipos de covarianza

Con muchas dimensiones o pocos datos, estimar matrices de covarianza completas es difícil. `covariance_type` restringe su forma:

* `"full"` (por defecto): cada grupo es un elipsoide arbitrario.
* `"tied"`: todos los grupos comparten la misma forma y orientación.
* `"diag"`: elipsoides alineados con los ejes.
* `"spherical"`: esferas, cada una con su propio tamaño (lo más parecido a K-medias).

### Detección de anomalías con un GMM

Las instancias en regiones de **baja densidad** son anomalías. Elegimos un umbral de densidad según la fracción de anomalías esperada (por ejemplo, el percentil 2):

```python
densidades = gm.score_samples(X_elip)
umbral = np.percentile(densidades, 2)
anomalias = X_elip[densidades < umbral]
plt.scatter(*X_elip.T, s=5, c="gray"); plt.scatter(*anomalias.T, c="r", marker="*", s=80, label="anomalías (2% menos denso)")
plt.legend(); plt.title("Detección de anomalías con un GMM"); plt.show()
```

### Elegir el número de componentes: BIC y AIC

Al ser un modelo probabilístico, podemos usar **criterios de información** que equilibran la verosimilitud $\hat L$ con el número de parámetros $p$:

$$\text{BIC} = p\log n - 2\log\hat L,\qquad\text{AIC} = 2p - 2\log\hat L.$$

Ambos penalizan los modelos con más parámetros; se elige el modelo con **menor** valor.

```python
ks = range(1, 9)
gms = [GaussianMixture(n_components=k, n_init=5, random_state=42).fit(X_elip) for k in ks]
plt.plot(ks, [g.bic(X_elip) for g in gms], "o-", label="BIC")
plt.plot(ks, [g.aic(X_elip) for g in gms], "s-", label="AIC")
plt.xlabel("Número de componentes"); plt.legend(); plt.title("Ambos criterios eligen k = 3"); plt.show()
```

Alternativamente, `BayesianGaussianMixture` puede "apagar" automáticamente los componentes innecesarios (les asigna pesos casi nulos), si le das un número de componentes mayor al necesario.

## 17.5 Comparación de algoritmos

Ningún algoritmo de agrupamiento es el mejor para todo. Comparemos varios en conjuntos de datos con distintas estructuras (un ejercicio clásico):

```python
from sklearn.datasets import make_circles
from sklearn.cluster import SpectralClustering, MeanShift
import warnings

datos = {
    "Círculos": make_circles(n_samples=600, factor=0.5, noise=0.05, random_state=0)[0],
    "Lunas": make_moons(n_samples=600, noise=0.05, random_state=0)[0],
    "Elípticos": X_elip[:600],
    "Densidades": X_dens,
    "Sin estructura": rng.uniform(size=(600, 2)),
}
n_grupos = {"Círculos": 2, "Lunas": 2, "Elípticos": 3, "Densidades": 3, "Sin estructura": 3}
algoritmos = {
    "K-medias": lambda k: KMeans(k, n_init=10, random_state=0),
    "Aglom. Ward": lambda k: AgglomerativeClustering(k, linkage="ward"),
    "Aglom. simple": lambda k: AgglomerativeClustering(k, linkage="single"),
    "Espectral": lambda k: SpectralClustering(k, affinity="nearest_neighbors", random_state=0),
    "GMM": lambda k: GaussianMixture(k, n_init=3, random_state=0),
    "DBSCAN": lambda k: DBSCAN(eps=0.3),
    "HDBSCAN": lambda k: HDBSCAN(min_cluster_size=20),
    "Mean-Shift": lambda k: MeanShift(bin_seeding=True),
}
fig, ejes = plt.subplots(len(datos), len(algoritmos), figsize=(22, 13))
for i, (nd, Xd) in enumerate(datos.items()):
    Zd = StandardScaler().fit_transform(Xd)
    for j, (na, crear) in enumerate(algoritmos.items()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            et = crear(n_grupos[nd]).fit_predict(Zd)
        ejes[i, j].scatter(*Zd.T, c=et, s=3, cmap="tab10", vmin=-1, vmax=9)
        ejes[i, j].set_xticks([]); ejes[i, j].set_yticks([])
        if i == 0: ejes[i, j].set_title(na, fontsize=13)
        if j == 0: ejes[i, j].set_ylabel(nd, fontsize=13)
plt.tight_layout(); plt.show()
```

Observaciones:

* **K-medias**, **Ward** y **GMM** funcionan con grupos convexos; GMM además capta las formas elípticas.
* El **espectral**, el **enlace simple**, **DBSCAN** y **HDBSCAN** separan formas no convexas (círculos, lunas).
* Con datos **sin estructura**, los métodos que exigen $k$ igual inventan grupos; DBSCAN y HDBSCAN, en cambio, pueden concluir que hay un solo grupo o solo ruido. **Todo algoritmo de agrupamiento devuelve grupos, aunque no existan**: hay que validarlos.

Una guía rápida:

| Algoritmo | Necesita $k$ | Formas | Ruido | Escala a datos grandes |
|---|---|---|---|---|
| K-medias | Sí | Esféricas | No | Muy bien |
| GMM | Sí | Elípticas | Vía densidad | Bien |
| Aglomerativo | Sí (o corte del dendrograma) | Según el enlace | No | Mal (sin conectividad) |
| Espectral | Sí | Arbitrarias | No | Mal |
| DBSCAN | No (necesita `eps`) | Arbitrarias | Sí | Bien |
| HDBSCAN | No | Arbitrarias, densidades variables | Sí | Bien |
| Mean-Shift | No | Alrededor de modas | No | Mal |

## 17.6 Evaluar un agrupamiento

**Con etiquetas de referencia** (raro en la práctica, pero útil para comparar algoritmos):

* **Índice de Rand ajustado (ARI)**: proporción de pares de instancias en los que ambas particiones coinciden (juntos en ambas o separados en ambas), corregida por azar. 1 = idéntica; ≈ 0 = aleatoria.
* **Información mutua normalizada (NMI)**: cuánta información comparten ambas particiones, entre 0 y 1.

Ambas son **invariantes a renombrar** los grupos (no importa si el grupo "0" se llama "2").

**Sin etiquetas** (métricas internas):

* **Coeficiente de silueta** (capítulo 16): mayor es mejor.
* **Índice de Calinski-Harabasz**: cociente entre la dispersión entre grupos y dentro de los grupos; mayor es mejor.
* **Índice de Davies-Bouldin**: similitud promedio de cada grupo con su más parecido; menor es mejor.

Estas métricas internas favorecen grupos convexos y compactos, así que pueden "castigar" injustamente a DBSCAN cuando encuentra formas complejas.

```python
from sklearn.metrics import normalized_mutual_info_score, silhouette_score, calinski_harabasz_score, davies_bouldin_score

Zl = StandardScaler().fit_transform(X)
filas = []
for nombre, modelo in [("K-medias", KMeans(2, n_init=10, random_state=0)), ("GMM", GaussianMixture(2, random_state=0)),
                       ("DBSCAN", DBSCAN(eps=0.3)), ("Aglom. simple", AgglomerativeClustering(2, linkage="single"))]:
    et = modelo.fit_predict(Zl)
    filas.append({"algoritmo": nombre, "ARI": adjusted_rand_score(y, et), "NMI": normalized_mutual_info_score(y, et),
                  "silueta": silhouette_score(Zl, et), "Calinski-Harabasz": calinski_harabasz_score(Zl, et),
                  "Davies-Bouldin": davies_bouldin_score(Zl, et)})
pd.DataFrame(filas).set_index("algoritmo").round(3)
```

¡Paradoja! En las lunas, DBSCAN y el enlace simple recuperan los grupos reales (ARI = 1), pero las métricas internas prefieren K-medias. Las métricas internas miden si los grupos son compactos y separados, no si son "correctos".

## 17.7 Caso práctico: zonas densas de municipios en México

Volvamos a los municipios. En lugar de dividir todo el país en regiones (como hizo K-medias), busquemos las **zonas de alta concentración** de municipios con DBSCAN y la distancia **haversine** (en kilómetros sobre la superficie terrestre). Un municipio es núcleo si tiene al menos 12 municipios a menos de 25 km.

```python
muni = pd.read_csv("data/ciudades_mex/municipios_extendido.csv", encoding="utf-8-sig")
coords_rad = np.radians(muni[["LATITUD_DECIMAL", "LONGITUD_DECIMAL"]].to_numpy())
radio_tierra = 6371.0

db_mx = DBSCAN(eps=25 / radio_tierra, min_samples=12, metric="haversine", algorithm="ball_tree").fit(coords_rad)
muni["zona"] = db_mx.labels_
print(f"Zonas densas encontradas: {muni['zona'].max() + 1}")
print(f"Municipios fuera de zonas densas (ruido): {(muni['zona'] == -1).mean():.1%}")

plt.figure(figsize=(11, 7))
fuera = muni["zona"] == -1
plt.scatter(muni.loc[fuera, "LONGITUD_DECIMAL"], muni.loc[fuera, "LATITUD_DECIMAL"], s=2, c="lightgray")
plt.scatter(muni.loc[~fuera, "LONGITUD_DECIMAL"], muni.loc[~fuera, "LATITUD_DECIMAL"], s=4,
            c=muni.loc[~fuera, "zona"], cmap="tab20")
plt.gca().set_aspect("equal"); plt.xlabel("Longitud"); plt.ylabel("Latitud")
plt.title("Zonas de alta concentración de municipios (DBSCAN, haversine, 25 km)"); plt.show()
```

```python
(muni[muni["zona"] >= 0].groupby("zona")
     .agg(municipios=("NOM_ENT", "size"), estados=("NOM_ENT", lambda s: ", ".join(s.value_counts().index[:4])))
     .sort_values("municipios", ascending=False).head(8))
```

El resultado es revelador. La zona 0 es **enorme**: más de la mitad de los municipios del país forman una sola mancha continua de alta densidad que atraviesa el centro, de Michoacán a Veracruz. Es el **efecto de encadenamiento** de DBSCAN: basta una sucesión de municipios densos, cada uno a menos de 25 km del siguiente, para unir regiones lejanas. Las demás zonas son concentraciones más pequeñas (Tabasco y el norte de Chiapas, otra zona de Chiapas, Oaxaca, Veracruz, el área de Monterrey, Yucatán, Aguascalientes…), con formas irregulares que siguen la geografía y cruzan fronteras estatales. El 21% de los municipios, sobre todo los dispersos del norte, queda como "ruido". Si quisiéramos separar la gran mancha central, podríamos reducir `eps` (ejercicio 8) o usar HDBSCAN.

## Resumen

* **DBSCAN** agrupa regiones densas conectadas (núcleos, bordes y ruido) con `eps` y `min_samples`; encuentra formas arbitrarias y detecta ruido, pero usa una sola densidad. La gráfica de distancias $k$ ayuda a elegir `eps`.
* **HDBSCAN** maneja densidades variables y solo necesita `min_cluster_size`.
* El **agrupamiento aglomerativo** fusiona grupos de abajo hacia arriba; el **dendrograma** muestra la jerarquía. El **enlace** (Ward, completo, promedio, simple) determina la forma de los grupos.
* Los **modelos de mezclas gaussianas** son probabilísticos; se ajustan con **EM**, dan asignaciones suaves, estiman densidades (detección de anomalías), generan datos y eligen $k$ con **BIC/AIC**.
* Ningún algoritmo es universal. Con etiquetas de referencia se evalúa con **ARI/NMI**; sin ellas, con silueta, Calinski-Harabasz o Davies-Bouldin, sabiendo que favorecen grupos convexos.

## Ejercicios

1. Explica la diferencia entre una instancia núcleo, una de borde y una de ruido en DBSCAN.
2. ¿Qué pasa con los grupos de DBSCAN si aumentas `eps` sin cambiar `min_samples`? ¿Y si aumentas `min_samples`?
3. ¿Por qué el enlace simple puede encadenar grupos distintos a través de unos pocos puntos de ruido?
4. ¿En qué se parece el algoritmo EM a K-medias? ¿En qué se diferencia?
5. ¿Por qué el BIC penaliza más los modelos complejos que el AIC cuando $n$ es grande?
6. **Práctica.** Con los pingüinos (variables numéricas escaladas), compara K-medias, GMM y aglomerativo Ward con 3 grupos usando el ARI respecto a las especies.
7. **Práctica.** Usa un `GaussianMixture` sobre los dígitos de `load_digits` (después de reducirlos con PCA a 20 dimensiones) para **generar** 20 dígitos nuevos y visualízalos (aplica `pca.inverse_transform`).
8. **Práctica.** Repite el caso de los municipios con `eps` de 15 y 40 km. ¿Cómo cambian el número de zonas y la fracción de ruido?

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. Núcleo: tiene al menos `min_samples` instancias en su vecindario $\varepsilon$. Borde: no es núcleo, pero está en el vecindario de un núcleo. Ruido: ninguna de las dos.
2. Al aumentar `eps`, más instancias son núcleo y los grupos tienden a fusionarse (menos grupos, menos ruido). Al aumentar `min_samples`, se exige más densidad: más ruido y grupos más pequeños o fragmentados.
3. Porque la distancia entre dos grupos es la de su par de puntos más cercano: basta una "cadena" de puntos cercanos para unirlos.
4. Ambos alternan asignar instancias a grupos y reestimar los grupos. EM usa asignaciones suaves (probabilidades) y estima también formas (covarianzas) y pesos; K-medias es un caso límite de EM con covarianzas esféricas iguales y asignaciones duras.
5. Porque su penalización por parámetro es $\log n$, que supera a 2 cuando $n > e^2\approx7.4$.
6. GMM y Ward suelen obtener un ARI cercano o superior al de K-medias (≈ 0.8).
7. `X_nuevos, _ = gm.sample(20); imagenes = pca.inverse_transform(X_nuevos).reshape(-1, 8, 8)`.
8. Con 15 km aparecen más zonas pequeñas y mucho más ruido; con 40 km, menos zonas, más grandes, y menos ruido.
</details>
