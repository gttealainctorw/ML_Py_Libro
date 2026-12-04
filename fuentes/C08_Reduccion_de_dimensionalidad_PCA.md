# Capítulo 8. Reducción de dimensionalidad y análisis de componentes principales

Muchos problemas de ML tienen decenas, cientos o miles de características por instancia. Eso no solo hace lento el entrenamiento: también dificulta encontrar buenas soluciones, por un fenómeno conocido como **la maldición de la dimensionalidad**. Por fortuna, en los datos reales la información suele estar **repetida**: medir el peso en kilos y en libras es decir dos veces lo mismo; la estatura y la longitud del brazo no son idénticas, pero transmiten información muy parecida.

La **reducción de dimensionalidad** busca representar los datos con menos variables conservando la mayor parte de la información. Sirve para:

* **visualizar** datos de muchas dimensiones en 2 o 3;
* **comprimir** datos (menos memoria, entrenamiento más rápido);
* **eliminar ruido y redundancia**, lo que a veces mejora el desempeño de los modelos.

En este capítulo estudiaremos:

* la maldición de la dimensionalidad y las dos grandes ideas para combatirla (**proyección** y **aprendizaje de variedades**);
* el **análisis de componentes principales** (PCA) a fondo: intuición, ejemplo resuelto a mano, derivación (cociente de Rayleigh, Courant-Fischer), relación con la SVD;
* cómo elegir el número de componentes, interpretar las cargas y reconstruir los datos;
* variantes: PCA aleatorizado, incremental y con *kernel*;
* técnicas no lineales para visualización (t-SNE).

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 8.1 La maldición de la dimensionalidad

Nuestra intuición geométrica se forma en 3 dimensiones y falla estrepitosamente en espacios de alta dimensión. Algunos hechos contraintuitivos:

* Si tomas un punto al azar en un cuadrado unitario, la probabilidad de que esté a menos de 0.001 de un borde es ~0.4%. En un hipercubo de 10,000 dimensiones, es más de 99.999999%: **casi todo está cerca de un borde**.
* La distancia media entre dos puntos al azar en el cuadrado unitario es ~0.52; en un cubo, ~0.66; en un hipercubo de 1,000,000 de dimensiones, ¡~408! **Los datos de alta dimensión están muy dispersos**: un punto nuevo estará lejos de todos los de entrenamiento, y las predicciones serán menos confiables.
* Peor aún, las distancias **se concentran**: la distancia al vecino más cercano y al más lejano se vuelven casi iguales, y la noción de "vecino" pierde sentido.

```python
rng = np.random.default_rng(0)
dimensiones = [2, 10, 100, 1000, 10000]
cocientes, medias = [], []
for d in dimensiones:
    puntos = rng.uniform(size=(500, d))
    consulta = rng.uniform(size=d)
    dist = np.linalg.norm(puntos - consulta, axis=1)
    cocientes.append(dist.min() / dist.max())
    medias.append(dist.mean())

fig, ejes = plt.subplots(1, 2, figsize=(12, 4))
ejes[0].semilogx(dimensiones, medias, "o-"); ejes[0].set_title("Distancia media a un punto al azar")
ejes[1].semilogx(dimensiones, cocientes, "o-"); ejes[1].set_title("Distancia mínima / distancia máxima")
for e in ejes: e.set_xlabel("Número de dimensiones")
plt.tight_layout(); plt.show()
```

Cuando el cociente se acerca a 1, el punto más cercano está casi tan lejos como el más lejano. Para mantener una densidad de datos fija, el número de instancias necesarias crece **exponencialmente** con la dimensión: con 100 características, ni con más átomos que los que hay en el universo observable tendríamos puntos a menos de 0.1 unidades en promedio.

### Dos enfoques: proyección y variedades

* **Proyección.** En la práctica, las instancias no se reparten uniformemente: muchas variables son casi constantes y otras están muy correlacionadas. Los datos viven cerca de un **subespacio** de menor dimensión, y podemos **proyectarlos** sobre él. Es lo que hace PCA.
* **Aprendizaje de variedades** (*manifold learning*). A veces el subespacio está "enrollado" o curvado, como una hoja de papel enrollada (el clásico *rollo suizo*). Proyectar aplastaría capas distintas unas sobre otras; hace falta "desenrollar". Técnicas como LLE, Isomap, t-SNE y UMAP lo intentan.

```python
from sklearn.datasets import make_swiss_roll

X_rollo, t_rollo = make_swiss_roll(n_samples=1500, noise=0.2, random_state=42)
fig = plt.figure(figsize=(13, 4.2))
eje = fig.add_subplot(1, 3, 1, projection="3d")
eje.scatter(X_rollo[:, 0], X_rollo[:, 1], X_rollo[:, 2], c=t_rollo, cmap="jet", s=4); eje.set_title("Rollo suizo (3D)")
eje = fig.add_subplot(1, 3, 2)
eje.scatter(X_rollo[:, 0], X_rollo[:, 1], c=t_rollo, cmap="jet", s=4); eje.set_title("Proyección: se mezclan capas")
eje = fig.add_subplot(1, 3, 3)
eje.scatter(t_rollo, X_rollo[:, 1], c=t_rollo, cmap="jet", s=4); eje.set_title("Desenrollado: la estructura real (2D)")
plt.tight_layout(); plt.show()
```

## 8.2 La idea de PCA

El **análisis de componentes principales** (PCA, *Principal Component Analysis*), propuesto por Pearson (1901) y Hotelling (1933), es por mucho la técnica de reducción de dimensionalidad más usada. La idea:

1. Encontrar la dirección (el eje) a lo largo de la cual los datos **varían más**. Esa es la **primera componente principal** (PC1).
2. Encontrar, entre las direcciones **ortogonales** a PC1, la que conserva más varianza restante: **PC2**.
3. Continuar hasta tener tantas componentes como dimensiones.
4. Quedarse con las primeras $k$ y proyectar los datos sobre ellas.

¿Por qué maximizar la varianza? Porque proyectar sobre el eje de máxima varianza es equivalente a **minimizar la distancia cuadrática media** entre los datos originales y su proyección: perdemos lo menos posible.

```python
rng = np.random.default_rng(3)
x1 = rng.normal(0, 1, 200)
X2d = np.c_[x1, 0.6 * x1 + rng.normal(0, 0.35, 200)]
X2d -= X2d.mean(axis=0)

from sklearn.decomposition import PCA
pca2 = PCA().fit(X2d)
fig, ejes = plt.subplots(1, 2, figsize=(13, 4.8))
ejes[0].scatter(X2d[:, 0], X2d[:, 1], s=12, alpha=0.5)
for comp, var, color in zip(pca2.components_, pca2.explained_variance_, ["r", "g"]):
    ejes[0].arrow(0, 0, *(comp * 2 * np.sqrt(var)), width=0.04, color=color)
ejes[0].set_aspect("equal"); ejes[0].set_title("Datos y componentes principales (rojo: PC1, verde: PC2)")

angulos = np.linspace(0, np.pi, 180)
varianzas = [np.var(X2d @ np.array([np.cos(a), np.sin(a)])) for a in angulos]
ejes[1].plot(np.degrees(angulos), varianzas)
ejes[1].axvline(np.degrees(np.arctan2(*pca2.components_[0][::-1])) % 180, color="r", ls="--", label="dirección de PC1")
ejes[1].set_xlabel("Ángulo del eje de proyección (grados)"); ejes[1].set_ylabel("Varianza de la proyección")
ejes[1].legend(); plt.tight_layout(); plt.show()
```

La gráfica de la derecha recorre todas las direcciones posibles: la varianza proyectada es máxima justo en PC1 y mínima en la dirección perpendicular (PC2).

## 8.3 Un ejemplo resuelto a mano

Tenemos cinco observaciones de dos variables:

| $x_1$ | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| $x_2$ | 4 | 5 | 7 | 8 | 11 |

**Paso 1: centrar.** Medias: $\bar x_1 = 4$, $\bar x_2 = 7$. Datos centrados:

$$Z = \begin{bmatrix} -2 & -3\\ -1 & -2\\ 0 & 0\\ 1 & 1\\ 2 & 4\end{bmatrix}.$$

**Paso 2: matriz de covarianza** $S = \frac{1}{n-1} Z^TZ$:

$$Z^TZ = \begin{bmatrix} 4+1+0+1+4 & 6+2+0+1+8 \\ 17 & 9+4+0+1+16\end{bmatrix} = \begin{bmatrix} 10 & 17\\ 17 & 30\end{bmatrix}, \qquad S = \begin{bmatrix} 2.5 & 4.25\\ 4.25 & 7.5\end{bmatrix}.$$

**Paso 3: valores y vectores propios.** El polinomio característico es $\lambda^2 - 10\lambda + (2.5\cdot 7.5 - 4.25^2) = \lambda^2 - 10\lambda + 0.6875 = 0$, de donde

$$\lambda_{1,2} = \frac{10 \pm \sqrt{100 - 2.75}}{2} \approx 9.931,\ 0.069.$$

El vector propio de $\lambda_1$ resuelve $(S - \lambda_1 I)\mathbf{v} = 0$: $-7.431\,v_1 + 4.25\,v_2 = 0$, así que $\mathbf{v}_1 \propto (4.25, 7.431)$, y normalizado $\mathbf{v}_1 \approx (0.496, 0.868)$.

**Paso 4: interpretar.** La varianza total es $2.5 + 7.5 = 10 = \lambda_1 + \lambda_2$. PC1 explica $9.931/10 = 99.3\%$ de la varianza: ¡los datos son prácticamente unidimensionales!

**Paso 5: proyectar.** Las coordenadas en PC1 (*scores*) son $Z\mathbf{v}_1$; por ejemplo, la primera observación: $-2(0.496) - 3(0.868) \approx -3.596$.

Verifiquémoslo con código:

```python
X_mano = np.array([[2, 4], [3, 5], [4, 7], [5, 8], [6, 11]], dtype=float)
Z = X_mano - X_mano.mean(axis=0)
S = Z.T @ Z / (len(Z) - 1)
valores, vectores = np.linalg.eigh(S)              # eigh: para matrices simétricas, en orden ascendente
orden = np.argsort(valores)[::-1]
valores, vectores = valores[orden], vectores[:, orden]
print("Covarianza:\n", S)
print("Valores propios:", valores.round(4))
print("PC1:", vectores[:, 0].round(4), "| varianza explicada:", (valores / valores.sum()).round(4))
print("Scores en PC1:", (Z @ vectores[:, 0]).round(3))

pca_mano = PCA().fit(X_mano)
print("\nscikit-learn → componentes:\n", pca_mano.components_.round(4))
print("varianza explicada:", pca_mano.explained_variance_.round(4), pca_mano.explained_variance_ratio_.round(4))
```

> **Nota.** El signo de un vector propio es arbitrario ($\mathbf{v}$ y $-\mathbf{v}$ son igualmente válidos). Por eso, distintas bibliotecas (o versiones) pueden dar componentes con signos opuestos. No afecta en nada al análisis.

## 8.4 Fundamento matemático

### PCA como problema de optimización

Sea $Z\in\mathbb{R}^{n\times p}$ la matriz de datos **centrados** y $S = \frac{1}{n-1}Z^TZ$ su matriz de covarianza (simétrica y semidefinida positiva). La varianza de los datos proyectados sobre una dirección unitaria $\mathbf{w}$ es

$$\text{Var}(Z\mathbf{w}) = \frac{1}{n-1}\|Z\mathbf{w}\|^2 = \frac{1}{n-1}\mathbf{w}^TZ^TZ\mathbf{w} = \mathbf{w}^TS\mathbf{w}.$$

La primera componente resuelve

$$\max_{\mathbf{w}}\ \mathbf{w}^TS\mathbf{w} \quad \text{sujeto a} \quad \|\mathbf{w}\| = 1.$$

**Con multiplicadores de Lagrange.** $\mathcal{L}(\mathbf{w},\lambda) = \mathbf{w}^TS\mathbf{w} - \lambda(\mathbf{w}^T\mathbf{w} - 1)$. Derivando: $\nabla_\mathbf{w}\mathcal{L} = 2S\mathbf{w} - 2\lambda\mathbf{w} = 0$, es decir,

$$S\mathbf{w} = \lambda\mathbf{w}.$$

¡El óptimo es un **vector propio** de $S$! Y la varianza alcanzada es $\mathbf{w}^TS\mathbf{w} = \lambda\,\mathbf{w}^T\mathbf{w} = \lambda$. Para maximizarla elegimos el vector propio del **mayor** valor propio.

### El cociente de Rayleigh

Una forma más elegante de llegar al mismo resultado. Para $A\in\mathbb{R}^{p\times p}$ simétrica, el **cociente de Rayleigh** de $\mathbf{x}\ne 0$ es

$$\rho_A(\mathbf{x}) = \frac{\mathbf{x}^TA\mathbf{x}}{\mathbf{x}^T\mathbf{x}}.$$

**Teorema (Rayleigh-Ritz).** Si $\lambda_{\max}$ y $\lambda_{\min}$ son el mayor y el menor valor propio de $A$, entonces $\lambda_{\min}\le\rho_A(\mathbf{x})\le\lambda_{\max}$ para todo $\mathbf{x}\neq 0$, y los extremos se alcanzan en los vectores propios correspondientes.

*Demostración.* Por el teorema espectral, $A = Q\Lambda Q^T$ con $Q$ ortogonal y $\Lambda = \text{diag}(\lambda_1,\dots,\lambda_p)$, $\lambda_1\ge\dots\ge\lambda_p$. Sea $\mathbf{y} = Q^T\mathbf{x}$; como $Q$ es ortogonal, $\|\mathbf{y}\|=\|\mathbf{x}\|$. Entonces

$$\rho_A(\mathbf{x}) = \frac{\mathbf{y}^T\Lambda\mathbf{y}}{\mathbf{y}^T\mathbf{y}} = \sum_{i=1}^p \lambda_i\frac{y_i^2}{\sum_j y_j^2} = \sum_{i=1}^p w_i\lambda_i, \qquad w_i\ge0,\ \sum_i w_i = 1.$$

Es un **promedio ponderado** de los valores propios, así que está entre el menor y el mayor. El máximo se alcanza cuando todo el peso cae en $\lambda_1$, es decir, $\mathbf{y} = \mathbf{e}_1$ y $\mathbf{x} = Q\mathbf{e}_1$, el primer vector propio. $\blacksquare$

En forma variacional: $\lambda_{\max} = \max_{\|\mathbf{z}\|=1}\mathbf{z}^TA\mathbf{z}$. Aplicado a $A=S$, **la primera componente principal es el vector propio de $S$ con mayor valor propio, y su varianza es ese valor propio**.

### Las componentes siguientes: Courant-Fischer

**Teorema (principio min-max de Courant-Fischer).** Con $\lambda_1\ge\dots\ge\lambda_p$,

$$\lambda_k = \max_{\dim(V)=k}\ \min_{\mathbf{x}\in V,\ \|\mathbf{x}\|=1}\mathbf{x}^TA\mathbf{x}.$$

*Idea de la prueba.* En la base propia, tomando $V=\text{span}\{\mathbf{e}_1,\dots,\mathbf{e}_k\}$, todo vector unitario de $V$ cumple $\mathbf{x}^TA\mathbf{x} = \sum_{i\le k}\lambda_i x_i^2 \ge \lambda_k$, con igualdad en $\mathbf{e}_k$. Y cualquier otro subespacio de dimensión $k$ intersecta a $\text{span}\{\mathbf{e}_k,\dots,\mathbf{e}_p\}$ (por dimensiones: $k + (p-k+1) > p$), donde $\mathbf{x}^TA\mathbf{x}\le\lambda_k$. $\blacksquare$

Consecuencia: la $k$-ésima componente principal (la dirección de máxima varianza ortogonal a las $k-1$ anteriores) es el $k$-ésimo vector propio de $S$, y su varianza es $\lambda_k$.

### Los *scores* no están correlacionados

Sea $S = V\Lambda V^T$ con $V=[\mathbf{v}_1|\cdots|\mathbf{v}_p]$ ortonormal. Las nuevas coordenadas (*scores*) son $T = ZV$, y su covarianza es

$$\text{Cov}(T) = \frac{1}{n-1}T^TT = V^T\Big(\frac{1}{n-1}Z^TZ\Big)V = V^TSV = \Lambda.$$

Es diagonal: **las componentes principales no están correlacionadas entre sí**, y la varianza de la $i$-ésima es $\lambda_i$. Además, la varianza total se conserva: $\text{tr}(S) = \sum_i \lambda_i$. Por eso la **proporción de varianza explicada** por la componente $i$ es $\lambda_i / \sum_j\lambda_j$.

### PCA mediante la SVD

En la práctica, PCA no se calcula diagonalizando $S$ (formar $Z^TZ$ pierde precisión numérica), sino con la **descomposición en valores singulares** de los datos centrados:

$$Z = U\Sigma V^T,$$

donde $U\in\mathbb{R}^{n\times p}$ y $V\in\mathbb{R}^{p\times p}$ tienen columnas ortonormales y $\Sigma = \text{diag}(\sigma_1,\dots,\sigma_p)$. Entonces $Z^TZ = V\Sigma^2V^T$: **las columnas de $V$ son las componentes principales** y $\lambda_i = \sigma_i^2/(n-1)$. Los *scores* son $T = ZV = U\Sigma$.

```python
U, sigma, Vt = np.linalg.svd(Z, full_matrices=False)
print("Componentes (filas de Vᵀ):\n", Vt.round(4))
print("λ desde la SVD:", (sigma ** 2 / (len(Z) - 1)).round(4))
```

### ¿Estandarizar antes de PCA?

PCA busca varianza, y la varianza depende de las unidades. Si una variable se mide en pesos (varianza ~$10^8$) y otra en años (varianza ~$10^2$), la primera componente será, prácticamente, la variable en pesos. **Cuando las variables tienen unidades distintas, hay que estandarizarlas**: PCA sobre datos estandarizados equivale a diagonalizar la **matriz de correlación** $R=\frac{1}{n-1}Z^TZ$ (con $Z$ estandarizada).

```python
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

X_vino, y_vino = load_wine(return_X_y=True, as_frame=True)
pc1_sin = pd.Series(PCA().fit(X_vino).components_[0], index=X_vino.columns)
pc1_con = pd.Series(PCA().fit(StandardScaler().fit_transform(X_vino)).components_[0], index=X_vino.columns)
pd.DataFrame({"PC1 sin estandarizar": pc1_sin, "PC1 estandarizado": pc1_con}).round(3)
```

Sin estandarizar, PC1 es prácticamente `proline` (coeficiente ~1), simplemente porque es la variable con números más grandes. Estandarizando, todas las variables participan.

## 8.5 PCA en la práctica con scikit-learn

Trabajemos con el conjunto de **vinos** del repositorio: 178 vinos de tres cultivares italianos, con 13 mediciones químicas.

```python
vino = pd.read_csv("data/vinos/vino.csv")
X_v = vino.drop(columns="target")
print(X_v.shape)
X_v.head()
```

```python
corr = X_v.corr()
fig, eje = plt.subplots(figsize=(8, 6.5))
im = eje.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
eje.set_xticks(range(len(corr)), corr.columns, rotation=75, fontsize=8); eje.set_yticks(range(len(corr)), corr.columns, fontsize=8)
eje.grid(False); plt.colorbar(im); plt.title("Correlaciones: hay bloques de variables redundantes"); plt.tight_layout(); plt.show()
```

Hay bloques de variables muy correlacionadas (fenoles totales, flavonoides, proantocianinas, OD280…): esa redundancia es la que PCA aprovechará.

```python
from sklearn.pipeline import make_pipeline

pipe_pca = make_pipeline(StandardScaler(), PCA())
scores = pipe_pca.fit_transform(X_v)
pca = pipe_pca[-1]

tabla_var = pd.DataFrame({
    "valor propio": pca.explained_variance_,
    "% varianza": 100 * pca.explained_variance_ratio_,
    "% acumulado": 100 * np.cumsum(pca.explained_variance_ratio_),
}, index=[f"PC{i+1}" for i in range(pca.n_components_)])
tabla_var.round(2)
```

### ¿Cuántas componentes conservar?

Hay varios criterios; conviene mirarlos juntos:

1. **Varianza acumulada:** conservar las componentes necesarias para explicar, por ejemplo, el 80%, 90% o 95% de la varianza.
2. **Gráfica de sedimentación (*scree plot*):** buscar el "codo" donde la curva de valores propios se aplana.
3. **Criterio de Kaiser:** con datos estandarizados, conservar las componentes con valor propio mayor que 1 (cada una explica más que una variable original).
4. **Utilidad práctica:** si PCA es un paso previo a un modelo, elegir $k$ **con validación cruzada** como cualquier hiperparámetro.
5. **Interpretabilidad:** a veces importa más poder explicar qué significa cada componente.

```python
fig, ejes = plt.subplots(1, 2, figsize=(13, 4.2))
k = np.arange(1, len(tabla_var) + 1)
ejes[0].plot(k, pca.explained_variance_, "o-"); ejes[0].axhline(1, color="r", ls="--", label="Kaiser (λ = 1)")
ejes[0].set_title("Gráfica de sedimentación"); ejes[0].set_xlabel("Componente"); ejes[0].set_ylabel("Valor propio"); ejes[0].legend()
ejes[1].plot(k, tabla_var["% acumulado"], "o-"); ejes[1].axhline(90, color="r", ls="--", label="90%")
ejes[1].set_title("Varianza acumulada"); ejes[1].set_xlabel("Número de componentes"); ejes[1].set_ylabel("%"); ejes[1].legend()
plt.tight_layout(); plt.show()
```

Las dos primeras componentes ya explican más de la mitad de la varianza de 13 variables; Kaiser sugiere conservar 3. scikit-learn permite pedir directamente la proporción de varianza deseada pasando un número entre 0 y 1:

```python
pca90 = make_pipeline(StandardScaler(), PCA(n_components=0.90)).fit(X_v)
print("Componentes para explicar el 90%:", pca90[-1].n_components_)
```

### Interpretar las componentes: las cargas

Cada componente es una **combinación lineal** de las variables originales estandarizadas:

$$\text{PC}_j = v_{1j}\,z_1 + v_{2j}\,z_2 + \cdots + v_{pj}\,z_p.$$

Los coeficientes $v_{ij}$ se llaman **cargas** (*loadings*). Una carga grande en valor absoluto significa que la variable pesa mucho en esa componente; el signo indica la dirección.

```python
cargas = pd.DataFrame(pca.components_[:3].T, index=X_v.columns, columns=["PC1", "PC2", "PC3"])
fig, eje = plt.subplots(figsize=(5.5, 6.5))
im = eje.imshow(cargas, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
eje.set_yticks(range(len(cargas)), cargas.index, fontsize=8); eje.set_xticks(range(3), cargas.columns)
for i in range(len(cargas)):
    for j in range(3):
        eje.text(j, i, f"{cargas.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
eje.grid(False); plt.colorbar(im); plt.title("Cargas de las primeras 3 componentes"); plt.tight_layout(); plt.show()
```

Para cada componente, busca el **grupo** de variables con cargas grandes y del mismo signo: ese grupo es lo que la componente "mide". En los vinos, PC1 tiene cargas positivas grandes en flavonoides, fenoles totales, proantocianinas y OD280, y negativas en fenoles no flavonoides y ácido málico: podríamos llamarla un eje de **"riqueza en compuestos fenólicos"**. PC2 está dominada por la intensidad del color, el alcohol, la prolina y el magnesio: un eje de **"cuerpo e intensidad"**. La interpretación es un arte: requiere conocimiento del dominio y no siempre es posible.

### Visualizar: el *biplot*

Un *biplot* muestra a la vez los *scores* de las observaciones y las cargas de las variables (como flechas) en el plano de las dos primeras componentes:

```python
fig, eje = plt.subplots(figsize=(8.5, 7))
for c in sorted(vino["target"].unique()):
    m = (vino["target"] == c).values
    eje.scatter(scores[m, 0], scores[m, 1], s=16, alpha=0.7, label=f"cultivar {c}")
escala = np.abs(scores[:, :2]).max() * 0.8
for var, (a, b) in zip(X_v.columns, pca.components_[:2].T):
    eje.arrow(0, 0, a * escala, b * escala, color="k", alpha=0.6, width=0.01, head_width=0.08)
    eje.text(a * escala * 1.15, b * escala * 1.15, var, fontsize=7, ha="center")
eje.set_xlabel(f"PC1 ({tabla_var['% varianza'].iloc[0]:.1f}%)"); eje.set_ylabel(f"PC2 ({tabla_var['% varianza'].iloc[1]:.1f}%)")
eje.legend(); eje.set_title("Biplot de los vinos"); plt.show()
```

Flechas que apuntan en la misma dirección indican variables correlacionadas positivamente; en direcciones opuestas, negativamente; perpendiculares, poco correlacionadas. Y aunque PCA **no usó la etiqueta**, los tres cultivares quedan casi perfectamente separados en el plano: la estructura química de los vinos está dominada por las diferencias entre cultivares.

### Cuando PCA no ayuda

PCA solo comprime si hay **redundancia**. El conjunto `practica_pca.csv` (240 personas, 15 mediciones de salud, hábitos y economía) es un buen contraejemplo:

```python
salud = pd.read_csv("data/practica_pca.csv")
X_s = salud.drop(columns="objetivo")
p_salud = make_pipeline(StandardScaler(), PCA()).fit(X_s)[-1]
print("Correlación absoluta media entre variables:",
      np.abs(X_s.corr().values[np.triu_indices(X_s.shape[1], 1)]).mean().round(3))
print("% de varianza por componente:", (100 * p_salud.explained_variance_ratio_).round(1))
plt.plot(np.arange(1, 16), p_salud.explained_variance_, "o-", label="practica_pca (sin redundancia)")
plt.plot(np.arange(1, 14), pca.explained_variance_, "s-", label="vinos (con redundancia)")
plt.axhline(1, color="r", ls="--"); plt.xlabel("Componente"); plt.ylabel("Valor propio"); plt.legend()
plt.title("Gráficas de sedimentación comparadas"); plt.show()
```

Las variables están prácticamente incorrelacionadas, así que cada componente explica casi lo mismo (~1/15 de la varianza) y la gráfica de sedimentación es plana: **no hay codo**. Para explicar el 90% necesitaríamos casi todas las componentes. Reducir dimensiones aquí solo tiraría información. Antes de aplicar PCA, mira la matriz de correlaciones.

## 8.6 Reconstrucción y compresión

Proyectar sobre $k$ componentes es $T_k = ZV_k$; podemos volver al espacio original con la **transformación inversa** $\hat Z = T_kV_k^T$. La diferencia entre $Z$ y $\hat Z$ es el **error de reconstrucción**, y PCA es justamente la proyección lineal que lo minimiza:

$$V_k = \arg\min_{V^TV=I_k}\ \|Z - ZVV^T\|_F^2, \qquad \|Z - \hat Z\|_F^2 = (n-1)\sum_{i>k}\lambda_i.$$

Veámoslo con imágenes de dígitos escritos a mano (8×8 = 64 píxeles):

```python
from sklearn.datasets import load_digits

digitos = load_digits()
X_dig = digitos.data
fig, ejes = plt.subplots(5, 8, figsize=(11, 7.2))
niveles = [1, 2, 5, 10, 20, 40, 64]
for fila, idx in enumerate([0, 7, 22, 33, 44]):
    ejes[fila, 0].imshow(X_dig[idx].reshape(8, 8), cmap="gray_r"); ejes[fila, 0].set_title("original" if fila == 0 else "")
    for col, k in enumerate(niveles, start=1):
        p = PCA(n_components=k).fit(X_dig)
        rec = p.inverse_transform(p.transform(X_dig[[idx]]))
        ejes[fila, col].imshow(rec.reshape(8, 8), cmap="gray_r")
        if fila == 0: ejes[fila, col].set_title(f"k={k}")
for e in ejes.ravel(): e.axis("off")
plt.suptitle("Reconstrucción de dígitos con k componentes principales"); plt.tight_layout(); plt.show()
```

```python
p_dig = PCA().fit(X_dig)
k95 = np.argmax(np.cumsum(p_dig.explained_variance_ratio_) >= 0.95) + 1
print(f"Para conservar el 95% de la varianza bastan {k95} de 64 dimensiones "
      f"(compresión a {k95 / 64:.0%} del tamaño original).")
```

También podemos visualizar las componentes mismas como imágenes: son los "patrones base" con los que se construye cada dígito (las **eigen-imágenes**):

```python
fig, ejes = plt.subplots(2, 8, figsize=(12, 3.4))
for i, eje in enumerate(ejes.ravel()):
    eje.imshow(p_dig.components_[i].reshape(8, 8), cmap="RdBu_r"); eje.set_title(f"PC{i+1}"); eje.axis("off")
plt.tight_layout(); plt.show()
```

### Visualización de los dígitos en 2D

```python
proy = PCA(n_components=2).fit_transform(X_dig)
plt.figure(figsize=(8, 6.5))
sc = plt.scatter(proy[:, 0], proy[:, 1], c=digitos.target, cmap="tab10", s=8, alpha=0.7)
plt.colorbar(sc, ticks=range(10), label="dígito"); plt.xlabel("PC1"); plt.ylabel("PC2")
plt.title("Dígitos proyectados en las dos primeras componentes"); plt.show()
```

Algunos dígitos (0, 4, 6) forman grupos claros; otros se traslapan. Dos componentes explican solo ~29% de la varianza: es una vista muy parcial.

## 8.7 PCA como paso previo a un modelo

PCA puede acelerar el entrenamiento y reducir ruido. Tratemos el número de componentes como hiperparámetro:

```python
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression

pipe = make_pipeline(StandardScaler(), PCA(), LogisticRegression(max_iter=5000))
busq = GridSearchCV(pipe, {"pca__n_components": [2, 5, 10, 20, 30, 40, 64]}, cv=5)
busq.fit(X_dig, digitos.target)
res = pd.DataFrame(busq.cv_results_)[["param_pca__n_components", "mean_test_score", "mean_fit_time"]]
res.columns = ["componentes", "exactitud (VC)", "tiempo de ajuste (s)"]
res.round(4)
```

> **Advertencia.** PCA es **no supervisado**: elige direcciones de máxima varianza, no las más útiles para predecir. A veces la información relevante para la etiqueta está en una componente de poca varianza, y descartarla perjudica al modelo. No uses PCA por reflejo: úsalo si ayuda (verificándolo con validación cruzada), si necesitas velocidad o si quieres visualizar.

## 8.8 Variantes de PCA

* **PCA aleatorizado** (`svd_solver="randomized"`): un algoritmo estocástico que encuentra rápidamente una aproximación de las primeras $k$ componentes. Su costo es $O(n\,p\,k)$ en lugar de $O(n\,p^2 + p^3)$; scikit-learn lo elige automáticamente cuando conviene.
* **PCA incremental** (`IncrementalPCA`): procesa los datos por lotes con `partial_fit`; útil cuando no caben en memoria.
* **Kernel PCA** (`KernelPCA`): aplica el **truco del kernel** (que veremos con las SVM, cap. 14) para realizar proyecciones **no lineales**. Es capaz de "desdoblar" estructuras curvas:

```python
from sklearn.decomposition import KernelPCA
from sklearn.datasets import make_circles

X_circ, y_circ = make_circles(n_samples=600, factor=0.3, noise=0.06, random_state=0)
fig, ejes = plt.subplots(1, 3, figsize=(15, 4))
ejes[0].scatter(X_circ[:, 0], X_circ[:, 1], c=y_circ, cmap="coolwarm", s=10); ejes[0].set_title("Datos originales")
lin = PCA(n_components=2).fit_transform(X_circ)
ejes[1].scatter(lin[:, 0], lin[:, 1], c=y_circ, cmap="coolwarm", s=10); ejes[1].set_title("PCA lineal (solo rota)")
kp = KernelPCA(n_components=2, kernel="rbf", gamma=5).fit_transform(X_circ)
ejes[2].scatter(kp[:, 0], kp[:, 1], c=y_circ, cmap="coolwarm", s=10); ejes[2].set_title("Kernel PCA (RBF): separables en PC1")
plt.tight_layout(); plt.show()
```

## 8.9 Técnicas no lineales para visualizar: t-SNE

**t-SNE** (*t-distributed Stochastic Neighbor Embedding*, van der Maaten y Hinton, 2008) busca una representación en 2D o 3D donde **los vecinos cercanos en el espacio original sigan siendo vecinos**. Es excelente para visualizar grupos, pero:

* es **solo para visualizar**: no tiene `transform` para datos nuevos;
* las distancias entre grupos y el tamaño de los grupos en la gráfica **no tienen significado** cuantitativo;
* depende de un hiperparámetro, la **perplejidad** (~número efectivo de vecinos).

```python
from sklearn.manifold import TSNE

emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X_dig)
plt.figure(figsize=(8, 6.5))
sc = plt.scatter(emb[:, 0], emb[:, 1], c=digitos.target, cmap="tab10", s=8, alpha=0.8)
for d in range(10):
    cx, cy = np.median(emb[digitos.target == d], axis=0)
    plt.text(cx, cy, str(d), fontsize=16, weight="bold", ha="center", va="center",
             bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
plt.title("t-SNE de los dígitos: grupos mucho más nítidos que con PCA"); plt.show()
```

Otras técnicas de la misma familia: **Isomap**, **LLE** (*Locally Linear Embedding*) y **UMAP** (biblioteca `umap-learn`), más rápida que t-SNE y que sí ofrece `transform`.

## Resumen

* En alta dimensión los datos son escasos y las distancias pierden sentido: es la **maldición de la dimensionalidad**.
* **PCA** encuentra direcciones ortogonales de máxima varianza: los **vectores propios** de la matriz de covarianza, ordenados por sus valores propios (Rayleigh-Ritz y Courant-Fischer). Se calcula con la **SVD**.
* Las componentes no están correlacionadas y la proporción de varianza explicada por la $i$-ésima es $\lambda_i/\sum_j\lambda_j$.
* **Estandariza** antes de PCA si las variables tienen unidades distintas.
* Elige el número de componentes con varianza acumulada, codo, Kaiser o, si es para un modelo, validación cruzada.
* Las **cargas** permiten interpretar las componentes; `inverse_transform` reconstruye los datos.
* Para estructuras no lineales: **Kernel PCA**; para visualizar: **t-SNE**/UMAP.

## Ejercicios

1. ¿Por qué PCA sobre datos sin estandarizar suele estar dominado por una sola variable? ¿En qué caso **no** conviene estandarizar? (Pista: píxeles de una imagen).
2. Demuestra que la suma de las varianzas de las componentes principales es igual a la suma de las varianzas de las variables originales.
3. Repite a mano el ejemplo de la sección 8.3 con los datos $(1,2), (2,1), (3,4), (4,3)$. ¿Qué porcentaje explica PC1?
4. **Práctica.** Con el conjunto de cáncer de mama (`load_breast_cancer`), aplica PCA estandarizado, haz el *biplot* coloreando por diagnóstico e interpreta PC1 y PC2 con las cargas.
5. **Práctica.** Compara el tiempo de entrenamiento y la exactitud de una `SVC` sobre los dígitos con y sin `PCA(n_components=0.95)`.
6. **Práctica.** Aplica t-SNE con perplejidades 5, 30 y 100 a los dígitos. ¿Cómo cambia la gráfica?

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. Porque PCA maximiza varianza y la varianza depende de las unidades. No conviene estandarizar cuando todas las variables están en la misma unidad y sus varianzas son significativas (píxeles: un píxel de borde siempre blanco no debe pesar igual que uno central).
2. $\sum_i\lambda_i = \text{tr}(\Lambda) = \text{tr}(V^TSV) = \text{tr}(SVV^T) = \text{tr}(S) = \sum_j s_{jj}$.
3. $S = \begin{bmatrix}5/3 & 1\\ 1 & 5/3\end{bmatrix}$, valores propios $8/3$ y $2/3$: PC1 explica el 80%.
4. PC1 agrupa casi todas las medidas de tamaño y forma del tumor (radio, perímetro, área, concavidad): un eje de "tamaño/irregularidad" que separa bien los diagnósticos.
5. Con PCA, el entrenamiento suele ser más rápido y la exactitud similar.
6. Perplejidad baja: muchos grupos pequeños y fragmentados; alta: estructura más global y grupos más difusos.
</details>
