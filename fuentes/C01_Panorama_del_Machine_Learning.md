# Capítulo 1. El panorama del Machine Learning

> *"Un programa aprende de la experiencia E respecto a una tarea T y una medida de desempeño P, si su desempeño en T, medido por P, mejora con la experiencia E."* — Tom Mitchell (1997)

Cuando la mayoría de las personas escucha "Machine Learning" imagina robots, autos que se conducen solos o asistentes que conversan. Pero el aprendizaje automático lleva décadas entre nosotros de formas mucho más discretas: el filtro que manda a la papelera los correos fraudulentos, el sistema que detecta un cargo sospechoso en tu tarjeta, el que te recomienda una película o el que reconoce tu voz en el teléfono.

En este capítulo construiremos el mapa completo del territorio antes de recorrerlo. Al terminarlo sabrás:

* qué es (y qué no es) el aprendizaje automático y cuándo conviene usarlo;
* cómo se clasifican los sistemas de ML según la supervisión, la forma en que aprenden y la forma en que generalizan;
* cuáles son los principales retos que enfrenta cualquier proyecto (datos escasos, sesgados o sucios; modelos demasiado simples o demasiado complejos);
* por qué es indispensable separar los datos en entrenamiento, validación y prueba;
* cómo está organizada la API de scikit-learn, la herramienta que usaremos en todo el libro.

Es un capítulo con mucha intuición y poco formalismo. Los siguientes capítulos irán agregando las matemáticas necesarias.

```python
# Configuración común a todo el libro
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)

import sklearn
print("NumPy", np.__version__, "| pandas", pd.__version__, "| scikit-learn", sklearn.__version__)
```

## 1.1 ¿Qué es el Machine Learning?

El **aprendizaje automático** (*Machine Learning*, ML) es la ciencia —y el arte— de programar computadoras para que **aprendan a partir de datos**. En lugar de escribir explícitamente las reglas que resuelven una tarea, le damos al programa ejemplos y un procedimiento que le permite *descubrir* esas reglas por sí mismo.

La definición de Mitchell del epígrafe tiene tres ingredientes que conviene identificar en cualquier problema:

| Ingrediente | Pregunta que responde | Ejemplo: filtro de spam |
|---|---|---|
| **Tarea T** | ¿Qué debe hacer el sistema? | Marcar cada correo como spam o no spam |
| **Experiencia E** | ¿De qué datos aprende? | Miles de correos etiquetados por usuarios |
| **Desempeño P** | ¿Cómo sabemos si lo hace bien? | Proporción de correos clasificados correctamente |

A los ejemplos con los que aprende el sistema se les llama **conjunto de entrenamiento** (*training set*), y a cada ejemplo individual, **instancia** u **observación**. La parte del sistema que aprende y hace predicciones se llama **modelo**.

> **Nota.** Descargar toda Wikipedia en tu disco duro le da a tu computadora muchísimos datos, pero no la vuelve mejor en ninguna tarea. Eso *no* es Machine Learning. Sin tarea y sin medida de desempeño que mejore, no hay aprendizaje.

### Programación tradicional frente a aprendizaje automático

Pensemos cómo escribiríamos un filtro de spam con programación tradicional:

1. Estudiaríamos cómo luce un correo basura: palabras como "gratis", "urgente", "gana dinero", muchos signos de exclamación, remitentes extraños…
2. Escribiríamos una regla para cada patrón detectado.
3. Probaríamos el programa y repetiríamos los pasos 1 y 2 hasta que funcione razonablemente bien.

El resultado es una larga lista de reglas difíciles de mantener. Peor aún: en cuanto los spammers noten que "gratis" los delata, empezarán a escribir "gr4tis", y habrá que volver a programar.

Un filtro basado en ML, en cambio, **aprende automáticamente** qué palabras y frases son buenos predictores de spam comparando su frecuencia en correos legítimos y en correos basura. El programa es más corto, más fácil de mantener y, casi siempre, más preciso. Si los spammers cambian de táctica, basta con reentrenar el modelo con correos nuevos.

Veamos esta diferencia con un ejemplo minúsculo. Tenemos mensajes cortos etiquetados (1 = spam, 0 = legítimo):

```python
mensajes = [
    ("gana dinero gratis ahora", 1), ("oferta gratis haz clic urgente", 1),
    ("premio urgente reclama tu dinero", 1), ("clic aquí y gana un premio", 1),
    ("gr4tis dinero facil haz clic", 1), ("credito aprobado sin buro urgente", 1),
    ("nos vemos mañana en la reunión", 0), ("te mando el reporte del proyecto", 0),
    ("la clase de hoy se cambia de salón", 0), ("gracias por la reunión de ayer", 0),
    ("adjunto el reporte de ventas", 0), ("¿comemos mañana?", 0),
]
textos = [m for m, _ in mensajes]
y = np.array([e for _, e in mensajes])

# Enfoque tradicional: reglas escritas a mano
def filtro_con_reglas(texto):
    palabras_prohibidas = ["gratis", "urgente", "premio"]
    return int(any(p in texto for p in palabras_prohibidas))

pred_reglas = np.array([filtro_con_reglas(t) for t in textos])
print("Aciertos con reglas:", (pred_reglas == y).mean())
```

Las reglas fallan con "gr4tis" y con mensajes que usan palabras que no anticipamos. Ahora dejemos que un modelo aprenda las palabras relevantes:

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

vectorizador = CountVectorizer()           # convierte texto en conteos de palabras
X = vectorizador.fit_transform(textos)
modelo = MultinomialNB().fit(X, y)          # aprende qué palabras indican spam

# ¿Qué palabras considera el modelo más "spammeras"?
log_ratio = modelo.feature_log_prob_[1] - modelo.feature_log_prob_[0]
palabras = np.array(vectorizador.get_feature_names_out())
print("Palabras más asociadas a spam:", palabras[np.argsort(log_ratio)[-8:]][::-1])

nuevos = ["dinero facil haz clic", "mañana te mando el reporte"]
print(dict(zip(nuevos, modelo.predict(vectorizador.transform(nuevos)))))
```

Nadie le dijo al modelo que "clic" o "dinero" eran sospechosas: lo descubrió en los datos. Este es el corazón del ML.

### ¿Cuándo conviene usar Machine Learning?

El aprendizaje automático brilla en cuatro tipos de situaciones:

* **Problemas cuya solución tradicional exige muchas reglas o ajustes finos.** Un modelo suele simplificar el código y funcionar mejor.
* **Problemas complejos sin solución analítica conocida.** Por ejemplo, reconocer voz o rostros: nadie sabe escribir las reglas que distinguen una cara de otra.
* **Entornos cambiantes.** Un sistema de ML puede reentrenarse con datos nuevos y adaptarse.
* **Obtener conocimiento de grandes volúmenes de datos.** Inspeccionar lo que aprendió un modelo puede revelar patrones insospechados. A esto se le llama *minería de datos*.

Y no conviene cuando existe una regla sencilla y conocida (calcular el IVA no requiere una red neuronal), cuando no hay datos, o cuando un error es inaceptable y el modelo no puede auditarse.

### Ejemplos de aplicaciones

| Aplicación | Tipo de problema | Técnicas típicas |
|---|---|---|
| Detectar tumores en mamografías | Clasificación de imágenes | Redes convolucionales |
| Predecir el precio de una casa | Regresión | Regresión lineal, bosques aleatorios, boosting |
| Segmentar clientes por comportamiento | Agrupamiento (clustering) | K-medias, DBSCAN, mezclas gaussianas |
| Detectar transacciones fraudulentas | Detección de anomalías | Isolation Forest, autoencoders |
| Visualizar datos de 50 variables | Reducción de dimensionalidad | PCA, t-SNE, UMAP |
| Recomendar productos | Sistemas de recomendación | Factorización de matrices, redes neuronales |
| Clasificar reseñas como positivas o negativas | Procesamiento de lenguaje natural | Bolsa de palabras, *transformers* |
| Entrenar un agente que juegue | Aprendizaje por refuerzo | Q-learning, gradiente de política |

## 1.2 Una brevísima historia

* **1950.** Alan Turing propone el *juego de la imitación* para preguntarse si una máquina puede comportarse de forma inteligente.
* **1957–1959.** Frank Rosenblatt construye el **perceptrón**; Arthur Samuel programa un jugador de damas que mejora con la práctica y acuña el término *Machine Learning*.
* **1969–1980.** Minsky y Papert muestran las limitaciones del perceptrón simple: llega el primer "invierno de la IA".
* **1986.** Rumelhart, Hinton y Williams popularizan la **retropropagación**, que permite entrenar redes de varias capas.
* **1990–2000.** Dominan los métodos con fundamento estadístico: **máquinas de soporte vectorial**, **árboles de decisión**, **bosques aleatorios** y **boosting**.
* **2006–2012.** Renace el **aprendizaje profundo**; en 2012 la red AlexNet gana la competencia ImageNet por un margen enorme.
* **2017 en adelante.** La arquitectura *transformer* abre la puerta a los grandes modelos de lenguaje.

Este libro se concentra en el ML "clásico" (capítulos 1 a 17), que sigue siendo la mejor opción para la gran mayoría de los problemas con **datos tabulares**, y termina con una introducción a las redes neuronales (capítulo 18).

## 1.3 Tipos de sistemas de Machine Learning

Hay tantos sistemas de ML que conviene clasificarlos según tres criterios independientes entre sí:

1. **¿Cuánta supervisión reciben durante el entrenamiento?** (supervisado, no supervisado, semisupervisado, autosupervisado, por refuerzo).
2. **¿Pueden aprender de forma incremental?** (por lotes frente a en línea).
3. **¿Cómo generalizan?** (basados en instancias frente a basados en modelos).

Un filtro de spam moderno puede ser, a la vez, supervisado, en línea y basado en modelos.

### Aprendizaje supervisado

En el aprendizaje supervisado, cada ejemplo de entrenamiento viene acompañado de la respuesta deseada, llamada **etiqueta** u **objetivo** (*target*). Las dos tareas supervisadas típicas son:

* **Clasificación:** la etiqueta es una categoría (spam/no spam, especie de flor, dígito del 0 al 9).
* **Regresión:** la etiqueta es un número (precio de una casa, temperatura de mañana).

A las columnas que describen cada instancia se les llama **características**, **atributos**, **variables predictoras** o *features*. Usaremos la notación:

* $X \in \mathbb{R}^{n\times p}$: la **matriz de diseño**, con $n$ filas (instancias) y $p$ columnas (características). La fila $i$ es el vector $\mathbf{x}^{(i)}$.
* $\mathbf{y}\in\mathbb{R}^n$: el vector de etiquetas; $y^{(i)}$ es la etiqueta de la instancia $i$.
* $\hat{y}$: la **predicción** del modelo.

El objetivo es encontrar una función $h$ (la **hipótesis**) tal que $h(\mathbf{x}) \approx y$ no solo en los datos de entrenamiento, sino en instancias que el modelo nunca ha visto.

Algunos algoritmos supervisados que estudiaremos: regresión lineal (cap. 9), regresión logística (cap. 11), k vecinos más cercanos (cap. 12), árboles de decisión (cap. 13), máquinas de soporte vectorial (cap. 14), ensambles (cap. 15) y redes neuronales (cap. 18).

### Aprendizaje no supervisado

Aquí los datos **no tienen etiquetas**: el sistema debe encontrar estructura por sí mismo. Las tareas más comunes son:

* **Agrupamiento (clustering):** descubrir grupos de instancias similares (cap. 16 y 17).
* **Reducción de dimensionalidad:** simplificar los datos sin perder demasiada información, por ejemplo fusionando variables correlacionadas (cap. 8).
* **Detección de anomalías:** identificar instancias inusuales, como transacciones fraudulentas o defectos de fabricación.
* **Aprendizaje de reglas de asociación:** descubrir relaciones del tipo "quien compra pañales también compra cerveza".

El siguiente ejemplo muestra la diferencia entre ver los datos *con* y *sin* etiquetas:

```python
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

X_blobs, y_blobs = make_blobs(n_samples=300, centers=3, cluster_std=1.1, random_state=7)
grupos = KMeans(n_clusters=3, n_init="auto", random_state=0).fit_predict(X_blobs)

fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2))
ejes[0].scatter(X_blobs[:, 0], X_blobs[:, 1], c=y_blobs, cmap="viridis", s=18)
ejes[0].set_title("Supervisado: conocemos la clase de cada punto")
ejes[1].scatter(X_blobs[:, 0], X_blobs[:, 1], c="gray", s=18, alpha=0.4)
ejes[1].scatter(X_blobs[:, 0], X_blobs[:, 1], c=grupos, cmap="Set1", s=6)
ejes[1].set_title("No supervisado: K-medias descubre los grupos")
plt.tight_layout(); plt.show()
```

### Aprendizaje semisupervisado y autosupervisado

Etiquetar datos es caro (alguien tiene que revisar cada ejemplo). En el **aprendizaje semisupervisado** se tienen muchos datos sin etiquetar y unos cuantos etiquetados; por ejemplo, un servicio de fotos agrupa automáticamente las caras (no supervisado) y te pide que digas el nombre de una sola persona por grupo (supervisado).

En el **aprendizaje autosupervisado** se fabrican etiquetas a partir de los propios datos: por ejemplo, se tapa una palabra de una frase y se entrena al modelo para adivinarla. Así se preentrenan los grandes modelos de lenguaje.

### Aprendizaje por refuerzo

Un **agente** observa un **entorno**, elige **acciones** y recibe **recompensas** o penalizaciones. Debe aprender por sí mismo la mejor estrategia (**política**) para maximizar la recompensa acumulada. Así aprenden los robots a caminar y los programas que juegan Go o ajedrez. Este libro no profundiza en él.

### Aprendizaje por lotes frente a aprendizaje en línea

* En el **aprendizaje por lotes** (*batch*), el sistema se entrena con todos los datos disponibles de una vez, fuera de línea; luego se pone en producción y deja de aprender. Para incorporar datos nuevos hay que reentrenar desde cero. Es simple, pero puede ser costoso y el modelo envejece: el mundo cambia y el modelo no (**deriva de datos** o *data drift*).
* En el **aprendizaje en línea** (*online*), el sistema se entrena incrementalmente con instancias que llegan una a una o en pequeños lotes (*mini-batches*). Es ideal para flujos continuos de datos o para conjuntos que no caben en memoria. Un hiperparámetro clave es la **tasa de aprendizaje**: si es alta, el sistema se adapta rápido pero olvida pronto; si es baja, tiene más inercia y es menos sensible al ruido.

En scikit-learn, los estimadores que aprenden en línea ofrecen el método `partial_fit`:

```python
from sklearn.linear_model import SGDRegressor

rng = np.random.default_rng(0)
modelo_en_linea = SGDRegressor(learning_rate="constant", eta0=0.01, random_state=0)

# Simulamos 50 lotes que llegan con el tiempo; la relación verdadera es y = 3x + 2
for lote in range(50):
    x_lote = rng.uniform(-2, 2, size=(20, 1))
    y_lote = 3 * x_lote.ravel() + 2 + rng.normal(0, 0.3, size=20)
    modelo_en_linea.partial_fit(x_lote, y_lote)
    if lote in (0, 4, 49):
        print(f"Después del lote {lote+1:2d}: pendiente={modelo_en_linea.coef_[0]:.3f}, "
              f"intercepto={modelo_en_linea.intercept_[0]:.3f}")
```

### Aprendizaje basado en instancias frente a basado en modelos

¿Cómo hace un sistema para predecir sobre ejemplos que nunca vio? Hay dos enfoques:

* **Basado en instancias:** el sistema memoriza los ejemplos y, para predecir, busca los más **parecidos** según una medida de similitud (por ejemplo, la distancia). El representante clásico es *k vecinos más cercanos* (cap. 12).
* **Basado en modelos:** el sistema construye un modelo matemático (por ejemplo, una recta) a partir de los ejemplos y lo usa para predecir. Elegir el tipo de modelo es **seleccionar el modelo**; encontrar sus valores concretos es **entrenarlo**.

### Ejemplo completo: ¿cuánto cuesta una casa?

Usaremos los datos de **Saratoga** (1,728 casas del condado de Saratoga, Nueva York) para predecir el precio a partir de la superficie habitable. Primero, exploramos:

```python
casas = pd.read_csv("data/Saratoga/Saratoga.csv")
print(casas.shape)
casas[["livingArea", "price"]].describe().round(1)
```

```python
plt.scatter(casas["livingArea"], casas["price"] / 1000, s=8, alpha=0.4)
plt.xlabel("Superficie habitable (pies²)"); plt.ylabel("Precio (miles de USD)")
plt.title("Saratoga: precio frente a superficie"); plt.show()
```

La nube sugiere una tendencia aproximadamente lineal. Proponemos el **modelo lineal**

$$\text{precio} = \theta_0 + \theta_1 \cdot \text{superficie}.$$

Este modelo tiene dos **parámetros**, $\theta_0$ y $\theta_1$. Cada par de valores define una recta distinta. Para elegir la mejor necesitamos una medida de desempeño: una **función de utilidad** (qué tan bueno es) o, más comúnmente, una **función de costo** (qué tan malo es). Para la regresión lineal la función de costo usual mide la distancia entre las predicciones y los valores reales; el algoritmo de entrenamiento encuentra los parámetros que la minimizan. Comparemos con un enfoque basado en instancias (promediar el precio de las 10 casas más parecidas):

```python
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

X_casas = casas[["livingArea"]].values
y_casas = casas["price"].values

lineal = LinearRegression().fit(X_casas, y_casas)
vecinos = KNeighborsRegressor(n_neighbors=10).fit(X_casas, y_casas)

print(f"Modelo aprendido: precio = {lineal.intercept_:,.0f} + {lineal.coef_[0]:,.2f} × superficie")

casa_nueva = [[2000]]  # una casa de 2,000 pies²
print(f"Predicción lineal: {lineal.predict(casa_nueva)[0]:,.0f} USD")
print(f"Predicción 10-NN:  {vecinos.predict(casa_nueva)[0]:,.0f} USD")
```

```python
malla = np.linspace(X_casas.min(), X_casas.max(), 400).reshape(-1, 1)
plt.scatter(X_casas, y_casas / 1000, s=6, alpha=0.25, label="casas")
plt.plot(malla, lineal.predict(malla) / 1000, "r-", lw=2.5, label="regresión lineal (modelo)")
plt.plot(malla, vecinos.predict(malla) / 1000, "k-", lw=1.2, label="10 vecinos (instancias)")
plt.xlabel("Superficie habitable (pies²)"); plt.ylabel("Precio (miles de USD)")
plt.legend(); plt.show()
```

El modelo lineal resume los 1,728 ejemplos en **dos números**. El de vecinos no resume nada: guarda todos los datos y los consulta en cada predicción, lo que le da una curva más flexible (y más irregular).

En resumen, un proyecto típico de ML consiste en:

1. Estudiar los datos.
2. Seleccionar un modelo.
3. Entrenarlo con los datos de entrenamiento (el algoritmo busca los parámetros que minimizan la función de costo).
4. Aplicarlo para hacer predicciones sobre casos nuevos (**inferencia**), con la esperanza de que **generalice** bien.

## 1.4 Los principales retos del Machine Learning

Como nuestra tarea es elegir un algoritmo y entrenarlo con datos, solo hay dos cosas que pueden salir mal: **datos malos** o **algoritmo malo**.

### Cantidad insuficiente de datos

Un niño aprende qué es una manzana después de ver unas cuantas. Los algoritmos actuales necesitan muchos más ejemplos: miles para problemas sencillos y millones para problemas complejos como reconocer imágenes o voz.

Un célebre artículo de Banko y Brill (2001) mostró que, con datos suficientes, algoritmos muy distintos alcanzan desempeños parecidos en una tarea de lenguaje natural. Halevy, Norvig y Pereira lo bautizaron como *"la irrazonable efectividad de los datos"*. La lección: invertir en conseguir más y mejores datos suele rendir más que invertir en algoritmos más sofisticados.

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

X_dig, y_dig = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X_dig, y_dig, test_size=0.3, random_state=0, stratify=y_dig)

tamaños = [30, 60, 120, 250, 500, 1000, len(X_tr)]
modelos = {"Regresión logística": LogisticRegression(max_iter=2000),
           "Árbol de decisión": DecisionTreeClassifier(random_state=0),
           "5 vecinos": KNeighborsClassifier()}
for nombre, m in modelos.items():
    exactitudes = [m.fit(X_tr[:t], y_tr[:t]).score(X_te, y_te) for t in tamaños]
    plt.plot(tamaños, exactitudes, "o-", label=nombre)
plt.xscale("log"); plt.xlabel("Número de ejemplos de entrenamiento"); plt.ylabel("Exactitud en prueba")
plt.title("Más datos → mejores modelos (dígitos escritos a mano)"); plt.legend(); plt.show()
```

### Datos de entrenamiento no representativos

Para generalizar bien, los datos de entrenamiento deben ser **representativos** de los casos a los que se aplicará el modelo. Si la muestra es pequeña habrá **ruido de muestreo** (datos no representativos por azar); pero incluso muestras enormes pueden estar sesgadas si el método de recolección es defectuoso: es el **sesgo de muestreo**.

El caso histórico más famoso es la encuesta de la revista *Literary Digest* en 1936: envió diez millones de cuestionarios, recibió 2.4 millones de respuestas y predijo con gran confianza que Landon derrotaría a Roosevelt. Roosevelt ganó con el 61% de los votos. Las direcciones salían de directorios telefónicos y listas de suscriptores, que en plena Gran Depresión sobrerrepresentaban a los ricos; además, solo respondió una fracción de la gente (**sesgo de no respuesta**).

Veamos qué pasa con nuestro modelo de casas si solo lo entrenamos con casas pequeñas:

```python
pequeñas = casas["livingArea"] < 1500
sesgado = LinearRegression().fit(X_casas[pequeñas], y_casas[pequeñas])

plt.scatter(X_casas, y_casas / 1000, s=6, alpha=0.2, color="gray", label="todas las casas")
plt.scatter(X_casas[pequeñas], y_casas[pequeñas] / 1000, s=6, alpha=0.4, label="muestra sesgada (< 1500 pies²)")
plt.plot(malla, lineal.predict(malla) / 1000, "r-", lw=2, label="modelo con todos los datos")
plt.plot(malla, sesgado.predict(malla) / 1000, "b--", lw=2, label="modelo con muestra sesgada")
plt.xlabel("Superficie (pies²)"); plt.ylabel("Precio (miles de USD)"); plt.legend(); plt.show()
print(f"Pendiente con todos los datos: {lineal.coef_[0]:.1f} USD/pie²; con muestra sesgada: {sesgado.coef_[0]:.1f} USD/pie²")
```

El modelo sesgado subestima sistemáticamente el precio de las casas grandes: nunca vio una.

### Datos de mala calidad

Si los datos están llenos de errores, valores atípicos y ruido (por mediciones deficientes, capturas manuales, sensores averiados), será más difícil detectar los patrones. Los científicos de datos dedican buena parte de su tiempo a limpiar datos:

* Si algunas instancias son claramente atípicas, se pueden descartar o corregir.
* Si a algunas instancias les faltan valores, hay que decidir si se ignora la característica, se ignoran esas instancias o se **imputan** los valores faltantes (cap. 6).

### Características irrelevantes

*Basura entra, basura sale.* El sistema solo aprenderá si los datos contienen suficientes características relevantes. A elegir un buen conjunto de características se le llama **ingeniería de características**, y comprende:

* **Selección de características:** quedarse con las más útiles.
* **Extracción de características:** combinar las existentes para obtener otras más útiles (la reducción de dimensionalidad ayuda).
* **Creación de características nuevas** recopilando datos adicionales.

### Sobreajuste de los datos de entrenamiento

Si en un viaje un taxista te estafa, quizá concluyas que *todos* los taxistas de esa ciudad son ladrones. Generalizar de más a partir de muy poca evidencia es algo que los humanos hacemos a menudo… y las máquinas también. En ML se llama **sobreajuste** (*overfitting*): el modelo funciona muy bien con los datos de entrenamiento, pero no generaliza.

Los modelos complejos (polinomios de grado alto, árboles muy profundos, redes neuronales enormes) pueden detectar patrones sutiles, pero si los datos son ruidosos o escasos terminan **memorizando el ruido**. Observa:

```python
rng = np.random.default_rng(3)
x = np.sort(rng.uniform(0, 1, 15))
y_ruido = np.sin(2 * np.pi * x) + rng.normal(0, 0.25, size=x.size)   # verdad: una senoidal
x_fino = np.linspace(0, 1, 300)

fig, ejes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for eje, grado in zip(ejes, [1, 3, 14]):
    coefs = np.polyfit(x, y_ruido, grado)
    eje.scatter(x, y_ruido, color="k", zorder=3, label="datos")
    eje.plot(x_fino, np.sin(2 * np.pi * x_fino), "g--", alpha=0.6, label="función verdadera")
    eje.plot(x_fino, np.polyval(coefs, x_fino), "r-", label=f"polinomio grado {grado}")
    eje.set_ylim(-2, 2); eje.legend(loc="lower left", fontsize=8)
ejes[0].set_title("Subajuste"); ejes[1].set_title("Buen ajuste"); ejes[2].set_title("Sobreajuste")
plt.tight_layout(); plt.show()
```

El polinomio de grado 14 pasa por *todos* los puntos (error de entrenamiento cero), pero entre ellos oscila sin control: no aprendió la senoidal, aprendió el ruido.

El sobreajuste ocurre cuando el modelo es demasiado complejo **en relación con la cantidad y el ruido de los datos**. Las soluciones posibles son:

* **Simplificar el modelo:** menos parámetros (un modelo lineal en vez de un polinomio de grado alto), menos características o restricciones sobre el modelo.
* **Conseguir más datos** de entrenamiento.
* **Reducir el ruido** en los datos (corregir errores, eliminar atípicos).

A restringir un modelo para hacerlo más simple y reducir el riesgo de sobreajuste se le llama **regularización**. La cantidad de regularización se controla con un **hiperparámetro**: un parámetro del *algoritmo de aprendizaje*, no del modelo, que se fija **antes** de entrenar y permanece constante durante el entrenamiento. Ajustar hiperparámetros es una parte importante de cualquier proyecto (cap. 3).

> **Parámetro frente a hiperparámetro.** Los *parámetros* (como $\theta_0, \theta_1$) los aprende el algoritmo a partir de los datos. Los *hiperparámetros* (como el grado del polinomio, el número de vecinos o la fuerza de la regularización) los elige el científico de datos.

### Subajuste de los datos de entrenamiento

El **subajuste** (*underfitting*) es lo contrario: el modelo es demasiado simple para captar la estructura de los datos. La recta de la figura anterior nunca podrá imitar una senoidal, por más datos que le demos. Las soluciones son:

* Elegir un modelo más poderoso, con más parámetros.
* Darle mejores características (ingeniería de características).
* Reducir las restricciones (disminuir la regularización).

## 1.5 Probar y validar

La única forma de saber qué tan bien generaliza un modelo es **probarlo con casos nuevos**. Como no conviene hacerlo directamente con usuarios reales, se dividen los datos en dos conjuntos: el de **entrenamiento** y el de **prueba** (*test*). Al error sobre casos nuevos se le llama **error de generalización** (o error fuera de muestra), y el conjunto de prueba nos da una estimación de él.

* Si el error de entrenamiento es bajo pero el de generalización es alto, el modelo **sobreajusta**.
* Si ambos son altos, el modelo **subajusta**.

Lo habitual es reservar el 20% de los datos para prueba, aunque depende del tamaño: con 10 millones de instancias, el 1% (100,000) es una prueba más que suficiente.

### Ajuste de hiperparámetros y selección de modelos

Supongamos que dudamos entre un modelo lineal y uno polinomial. Podríamos entrenar ambos y comparar su error en el conjunto de prueba. Y para elegir la fuerza de la regularización, podríamos probar 100 valores y quedarnos con el que dé menor error de prueba… Pero al ponerlo en producción el error resulta 15% mayor de lo esperado. ¿Qué pasó?

Medimos el error de generalización **muchas veces sobre el mismo conjunto de prueba** y adaptamos el modelo a *ese* conjunto en particular. El conjunto de prueba dejó de ser "nuevo".

La solución es la **validación con reserva** (*holdout validation*): se aparta una parte del conjunto de entrenamiento, llamada **conjunto de validación** (o de desarrollo, *dev set*), para comparar modelos e hiperparámetros. Después se reentrena el mejor modelo con el conjunto de entrenamiento completo y **solo al final** se evalúa una única vez en el conjunto de prueba.

```text
┌──────────────────────── todos los datos ────────────────────────┐
│        entrenamiento (≈ 60–70%)        │ validación │   prueba   │
│   se usa para ajustar los parámetros   │ elegir el  │ evaluación │
│                                        │   modelo   │   final    │
└────────────────────────────────────────┴────────────┴────────────┘
```

Si el conjunto de validación es demasiado pequeño, la comparación será imprecisa; si es demasiado grande, el conjunto de entrenamiento restante será mucho menor que el completo. Una solución elegante es la **validación cruzada**: muchas particiones pequeñas de validación, cada modelo se evalúa una vez por partición y se promedian los resultados. La estudiaremos a fondo en el capítulo 3.

### El teorema de "no hay almuerzo gratis"

Un modelo es una versión simplificada de los datos. Para simplificar hay que hacer **suposiciones**: un modelo lineal supone que la relación es lineal; un modelo de vecinos supone que puntos cercanos tienen etiquetas parecidas.

David Wolpert demostró en 1996 que, si no haces ninguna suposición sobre los datos, **no hay razón para preferir un modelo sobre otro**. Es el teorema *No Free Lunch*: ningún modelo es mejor *a priori* para todos los problemas. Para algunos conjuntos de datos el mejor modelo es lineal; para otros, una red neuronal. La única forma de saberlo con certeza sería evaluarlos todos; en la práctica, hacemos suposiciones razonables sobre los datos y evaluamos un puñado de modelos sensatos.

## 1.6 Herramientas: el ecosistema científico de Python

| Biblioteca | Para qué la usaremos |
|---|---|
| **NumPy** | Arreglos multidimensionales y álgebra lineal eficiente |
| **pandas** | Tablas (`DataFrame`), lectura de CSV, limpieza y exploración |
| **Matplotlib** | Gráficas |
| **scikit-learn** | Preprocesamiento, modelos, validación y métricas |
| **SciPy** | Estadística y optimización |
| **TensorFlow/Keras** (opcional) | Redes neuronales profundas (cap. 18) |

### La API de scikit-learn en cinco ideas

La gran virtud de scikit-learn es su diseño **consistente**: una vez que aprendes a usar un modelo, sabes usarlos todos.

1. **Estimadores.** Cualquier objeto que aprende parámetros a partir de datos es un estimador. El aprendizaje se hace con `fit(X, y)` (o `fit(X)` en no supervisado). Los hiperparámetros se pasan al construir el objeto: `KNeighborsClassifier(n_neighbors=5)`.
2. **Transformadores.** Estimadores que además transforman datos con `transform(X)`; `fit_transform(X)` hace ambas cosas a la vez. Ejemplos: `StandardScaler`, `OneHotEncoder`, `PCA`.
3. **Predictores.** Estimadores que hacen predicciones con `predict(X)`, y suelen ofrecer `score(X, y)` para medir el desempeño. Algunos también dan probabilidades con `predict_proba(X)`.
4. **Inspección.** Los hiperparámetros se consultan como atributos públicos (`modelo.n_neighbors`) y los **parámetros aprendidos llevan un guion bajo al final** (`modelo.coef_`, `scaler.mean_`).
5. **Composición.** Los bloques se combinan en `Pipeline` y `ColumnTransformer` (cap. 7).

```python
from sklearn.preprocessing import StandardScaler

escalador = StandardScaler()                 # transformador; aún no ha aprendido nada
datos = np.array([[1.0, 100.0], [2.0, 200.0], [3.0, 600.0]])
print("¿Tiene mean_ antes de fit?", hasattr(escalador, "mean_"))
escalador.fit(datos)                         # aprende media y desviación de cada columna
print("Parámetros aprendidos -> mean_:", escalador.mean_, "| scale_:", escalador.scale_.round(2))
print(escalador.transform(datos).round(3))   # aplica lo aprendido
```

### Un primer vistazo a los datos: Iris

El conjunto **Iris** (Fisher, 1936) contiene 150 flores de tres especies con cuatro medidas. Es pequeño, limpio y perfecto para practicar. En el repositorio hay una versión con dos columnas categóricas adicionales que usaremos más adelante:

```python
iris = pd.read_csv("data/iris_dataset.csv")
print(iris.shape)
iris.head()
```

```python
iris.info()
```

```python
iris.describe().T.round(2)
```

```python
iris["Class"].value_counts()
```

```python
fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
for especie, sub in iris.groupby("Class"):
    ejes[0].scatter(sub["SepalLength"], sub["SepalWidth"], label=especie, s=18, alpha=0.8)
    ejes[1].scatter(sub["PetalLength"], sub["PetalWidth"], label=especie, s=18, alpha=0.8)
ejes[0].set_xlabel("Largo del sépalo (cm)"); ejes[0].set_ylabel("Ancho del sépalo (cm)")
ejes[1].set_xlabel("Largo del pétalo (cm)"); ejes[1].set_ylabel("Ancho del pétalo (cm)")
ejes[1].legend(); plt.suptitle("Iris: los pétalos separan mejor las especies que los sépalos")
plt.tight_layout(); plt.show()
```

La gráfica ya nos dice algo valioso: con las medidas del pétalo, *setosa* queda perfectamente separada y las otras dos especies se traslapan solo un poco. Entrenemos nuestro primer clasificador, aplicando todo lo que vimos en el capítulo:

```python
X_iris = iris[["SepalLength", "SepalWidth", "PetalLength", "PetalWidth"]]
y_iris = iris["Class"]

# 1) Separar entrenamiento y prueba ANTES de cualquier otra cosa
X_tr, X_te, y_tr, y_te = train_test_split(X_iris, y_iris, test_size=0.25, random_state=42, stratify=y_iris)

# 2) Elegir un modelo y entrenarlo
clf = KNeighborsClassifier(n_neighbors=5)
clf.fit(X_tr, y_tr)

# 3) Evaluar en datos que el modelo nunca vio
print(f"Exactitud en entrenamiento: {clf.score(X_tr, y_tr):.3f}")
print(f"Exactitud en prueba:        {clf.score(X_te, y_te):.3f}")

# 4) Predecir una flor nueva
flor = pd.DataFrame([[6.1, 2.9, 4.7, 1.4]], columns=X_iris.columns)
print("Especie predicha:", clf.predict(flor)[0])
```

## 1.7 El flujo de trabajo de un proyecto de ML

Los proyectos reales siguen, a grandes rasgos, estas etapas. El capítulo 2 las recorre todas con un caso completo:

1. **Enmarcar el problema y definir la métrica.** No es lo mismo predecir si un correo es spam que estimar un precio; tampoco es lo mismo optimizar exactitud que exhaustividad. Antes de tocar los datos, hay que saber qué decisión se tomará con el modelo y cuánto cuesta cada tipo de error.
2. **Obtener los datos** y apartar de inmediato un conjunto de prueba.
3. **Explorar los datos** para ganar intuición (visualizaciones, correlaciones).
4. **Preparar los datos:** limpieza, imputación, codificación, escalado, ingeniería de características; todo encapsulado en *pipelines* reproducibles.
5. **Entrenar una línea base** (un modelo sencillo o incluso uno "tonto") y luego varios modelos prometedores.
6. **Ajustar** los mejores con validación cruzada y búsqueda de hiperparámetros.
7. **Evaluar una sola vez** en el conjunto de prueba.
8. **Desplegar, monitorear y mantener** el sistema: los datos cambian, y el modelo debe reentrenarse.

> **Analogía.** Un estudiante que se prepara para un examen sigue el mismo camino: primero averigua qué le van a preguntar y cómo lo calificarán (1); consigue una guía de estudio representativa (2–4); hace un examen de práctica "como pueda" para saber de dónde parte (5); practica con variantes de los ejercicios en lugar de memorizar respuestas (6); presenta el examen real una sola vez (7) y, después de la escuela, sigue aprendiendo porque el mundo cambia (8).

## Resumen

* El ML consiste en hacer que las máquinas **mejoren en una tarea aprendiendo de datos**, en lugar de programar reglas explícitas.
* Es útil en problemas complejos, con muchas reglas, entornos cambiantes o grandes volúmenes de datos.
* Los sistemas se clasifican por **supervisión** (supervisado, no supervisado, semisupervisado, autosupervisado, refuerzo), por **forma de aprender** (por lotes o en línea) y por **forma de generalizar** (basados en instancias o en modelos).
* Los retos principales son **datos** insuficientes, no representativos, de mala calidad o con características irrelevantes, y **modelos** que sobreajustan (demasiado complejos) o subajustan (demasiado simples).
* Para estimar el error de generalización se usa un **conjunto de prueba** que no se toca hasta el final; para elegir modelos e hiperparámetros se usa un **conjunto de validación** o validación cruzada.
* Ningún modelo es universalmente mejor (*No Free Lunch*).

## Ejercicios

1. ¿Cómo definirías el Machine Learning con tus propias palabras?
2. Menciona cuatro tipos de problemas en los que el ML destaque.
3. ¿Qué es un conjunto de entrenamiento etiquetado?
4. ¿Cuáles son las dos tareas supervisadas más comunes? Da un ejemplo de cada una.
5. Menciona cuatro tareas no supervisadas comunes.
6. ¿Qué tipo de algoritmo usarías para que un robot camine sobre terrenos desconocidos?
7. ¿Qué tipo de algoritmo usarías para segmentar a tus clientes en varios grupos?
8. ¿Plantearías la detección de spam como un problema supervisado o no supervisado?
9. ¿Qué es un sistema de aprendizaje en línea? ¿Qué es el aprendizaje fuera de núcleo (*out-of-core*)?
10. ¿Qué tipo de algoritmo se apoya en una medida de similitud para hacer predicciones?
11. ¿Cuál es la diferencia entre un parámetro del modelo y un hiperparámetro?
12. Si tu modelo funciona muy bien con los datos de entrenamiento pero generaliza mal, ¿qué está pasando? Menciona tres soluciones.
13. ¿Para qué sirve el conjunto de prueba? ¿Por qué no usarlo para ajustar hiperparámetros?
14. **Práctica.** Repite el ejemplo de los polinomios con 100 puntos en lugar de 15. ¿Sigue sobreajustando el polinomio de grado 14? ¿Por qué?
15. **Práctica.** Con los datos de Saratoga, entrena `KNeighborsRegressor` con `n_neighbors` igual a 1, 10 y 200. Grafica las tres curvas. ¿Cuál sobreajusta y cuál subajusta?

<details>
<summary><b>Respuestas sugeridas</b> (haz clic para desplegar)</summary>

1. Es construir sistemas que mejoran su desempeño en una tarea a partir de datos, sin reglas programadas explícitamente.
2. Problemas sin solución algorítmica conocida (reconocer voz), problemas con largas listas de reglas (spam), entornos cambiantes (fraude) y extraer conocimiento de grandes datos (minería de datos).
3. Un conjunto de ejemplos en el que cada instancia incluye la respuesta deseada (etiqueta).
4. Clasificación (¿el tumor es maligno?) y regresión (¿cuánto cuesta esta casa?).
5. Agrupamiento, reducción de dimensionalidad, detección de anomalías y reglas de asociación.
6. Aprendizaje por refuerzo.
7. Agrupamiento (no supervisado); si ya tuvieras grupos definidos y etiquetados, clasificación.
8. Supervisado: se aprende de correos etiquetados como spam o no spam.
9. Uno que aprende incrementalmente de lotes pequeños de datos a medida que llegan. El aprendizaje fuera de núcleo usa el mismo mecanismo para entrenar con conjuntos de datos que no caben en memoria.
10. Un algoritmo basado en instancias, como k vecinos más cercanos.
11. Los parámetros los aprende el algoritmo (los coeficientes de una recta); los hiperparámetros los fija el usuario antes de entrenar (el número de vecinos, la fuerza de la regularización).
12. Sobreajuste. Simplificar o regularizar el modelo, conseguir más datos, reducir el ruido.
13. Para estimar el error de generalización. Si se usa para elegir hiperparámetros, el modelo se adapta a ese conjunto y la estimación se vuelve optimista.
14. Con muchos más puntos el polinomio queda mucho más restringido y sobreajusta menos: la complejidad del modelo es relativa a la cantidad de datos.
15. `n_neighbors=1` sobreajusta (curva muy irregular); `n_neighbors=200` tiende a subajustar en los extremos; 10 es un compromiso razonable.
</details>
