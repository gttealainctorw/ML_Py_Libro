# Capítulo 10. Clasificación y cómo evaluarla

En el capítulo 9 predijimos números. Ahora predeciremos **categorías**: ¿este tumor es maligno o benigno?, ¿qué dígito está escrito en esta imagen?, ¿este billete es falso? Es la tarea de **clasificación**, la más común del aprendizaje supervisado.

Entrenar un clasificador es fácil; **evaluarlo bien** es sorprendentemente difícil, y es el tema central de este capítulo. Veremos por qué la exactitud puede ser engañosa y aprenderemos el arsenal completo de métricas:

* la **matriz de confusión** y sus cuatro tipos de resultados;
* **precisión**, **exhaustividad** (recall), **F1** y el **umbral de decisión**;
* las curvas **precisión-exhaustividad** y **ROC**, y el área bajo la curva;
* cómo elegir el umbral según el **costo** de cada tipo de error;
* clasificación **multiclase**: estrategias uno-contra-todos y uno-contra-uno, promedios macro y micro, análisis de errores;
* clases **desbalanceadas** y la **calibración** de probabilidades.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(42)
```

## 10.1 Los datos: dígitos escritos a mano

Usaremos el conjunto **digits** de scikit-learn: 1,797 imágenes de 8×8 píxeles de dígitos escritos a mano, con intensidades de 0 a 16. Es una versión pequeña del famoso MNIST (70,000 imágenes de 28×28), el "hola mundo" del aprendizaje automático.

```python
from sklearn.datasets import load_digits

digitos = load_digits()
X, y = digitos.data, digitos.target
print(X.shape, y.shape)

fig, ejes = plt.subplots(3, 10, figsize=(12, 4))
for eje, imagen, etiqueta in zip(ejes.ravel(), X, y):
    eje.imshow(imagen.reshape(8, 8), cmap="binary"); eje.set_title(etiqueta); eje.axis("off")
plt.tight_layout(); plt.show()
```

Cada imagen es un vector de 64 características. Apartamos un conjunto de prueba (estratificado) antes de cualquier otra cosa:

```python
from sklearn.model_selection import train_test_split

X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
```

## 10.2 Un clasificador binario

Simplifiquemos el problema: solo queremos **detectar el dígito 5**. Es un **clasificador binario**: "5" (clase positiva) frente a "no 5" (clase negativa).

> **Positivo y negativo no significan bueno y malo.** "Positivo" es simplemente la clase que queremos detectar: el tumor maligno, la transacción fraudulenta, el correo spam.

```python
y_ent_5 = (y_ent == 5)
y_pru_5 = (y_pru == 5)
print(f"Proporción de cincos: {y_ent_5.mean():.1%}")
```

Empecemos con un clasificador lineal entrenado con descenso de gradiente estocástico (`SGDClassifier`), rápido y capaz de manejar conjuntos enormes:

```python
from sklearn.linear_model import SGDClassifier

sgd = SGDClassifier(random_state=42)
sgd.fit(X_ent, y_ent_5)
print("Predicciones para las primeras 10 imágenes:", sgd.predict(X_ent[:10]))
print("Etiquetas verdaderas:                       ", y_ent_5[:10])
```

## 10.3 La exactitud y su trampa

La **exactitud** (*accuracy*) es la proporción de predicciones correctas. Evaluémosla con validación cruzada:

```python
from sklearn.model_selection import cross_val_score

print("Exactitud (VC):", cross_val_score(sgd, X_ent, y_ent_5, cv=3, scoring="accuracy").round(4))
```

¡Más de 95%! Antes de celebrar, probemos un clasificador "tonto" que **siempre** dice "no es un 5":

```python
from sklearn.dummy import DummyClassifier

tonto = DummyClassifier(strategy="most_frequent")
print("Exactitud del clasificador tonto (VC):", cross_val_score(tonto, X_ent, y_ent_5, cv=3).round(4))
```

¡90% de exactitud sin aprender nada! Como solo ~10% de las imágenes son cincos, adivinar siempre "no 5" acierta el 90% de las veces. Por eso **la exactitud no es una buena métrica cuando las clases están desbalanceadas**: una prueba de detección de una enfermedad rara (1 de cada 1,000) que siempre dice "sano" tiene 99.9% de exactitud… y es completamente inútil.

## 10.4 La matriz de confusión

Una forma mucho más informativa de evaluar un clasificador es contar **cuántas veces se confunde cada clase con cada otra**. Para eso necesitamos predicciones "limpias" sobre el conjunto de entrenamiento sin tocar el de prueba: `cross_val_predict` hace validación cruzada y devuelve, para cada instancia, la predicción del modelo que **no** la vio durante el entrenamiento.

```python
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

y_pred_5 = cross_val_predict(sgd, X_ent, y_ent_5, cv=3)
mc = confusion_matrix(y_ent_5, y_pred_5)
print(mc)
ConfusionMatrixDisplay(mc, display_labels=["no 5", "5"]).plot(cmap="Blues"); plt.grid(False); plt.show()
```

Cada **fila** corresponde a una clase **real** y cada **columna** a una clase **predicha**. En clasificación binaria:

| | Predicho negativo | Predicho positivo |
|---|---|---|
| **Real negativo** | **VN**: verdaderos negativos | **FP**: falsos positivos (error tipo I) |
| **Real positivo** | **FN**: falsos negativos (error tipo II) | **VP**: verdaderos positivos |

* **Verdadero positivo (VP):** era 5 y dijimos 5.
* **Falso positivo (FP):** no era 5 y dijimos 5 (una "falsa alarma").
* **Verdadero negativo (VN):** no era 5 y dijimos que no.
* **Falso negativo (FN):** era 5 y dijimos que no (un "caso perdido").

Un clasificador perfecto solo tendría valores en la diagonal principal.

## 10.5 Precisión, exhaustividad y F1

De la matriz de confusión se derivan métricas más finas:

**Precisión** (*precision*): de todo lo que el modelo marcó como positivo, ¿qué proporción realmente lo era?

$$\text{precisión} = \frac{VP}{VP + FP}.$$

**Exhaustividad**, **sensibilidad** o **tasa de verdaderos positivos** (*recall*, TPR): de todos los positivos reales, ¿qué proporción detectó?

$$\text{exhaustividad} = \frac{VP}{VP + FN}.$$

Ambas son necesarias. Un clasificador puede tener precisión perfecta haciendo **una sola** predicción positiva (y acertarla): precisión 100%, pero exhaustividad ínfima. Y puede tener exhaustividad perfecta diciendo **siempre** "positivo": no se le escapa ninguno, pero su precisión es pésima.

**Especificidad** o tasa de verdaderos negativos (TNR): $\frac{VN}{VN+FP}$, la "exhaustividad de la clase negativa".

```python
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

vn, fp, fn, vp = mc.ravel()
print(f"VP={vp}, FP={fp}, FN={fn}, VN={vn}")
print(f"Precisión     a mano: {vp / (vp + fp):.4f}   scikit-learn: {precision_score(y_ent_5, y_pred_5):.4f}")
print(f"Exhaustividad a mano: {vp / (vp + fn):.4f}   scikit-learn: {recall_score(y_ent_5, y_pred_5):.4f}")
print(f"Especificidad a mano: {vn / (vn + fp):.4f}")
```

### La puntuación F1

Para resumir precisión y exhaustividad en un solo número se usa la **puntuación F1**, su **media armónica**:

$$F_1 = \frac{2}{\frac{1}{\text{precisión}} + \frac{1}{\text{exhaustividad}}} = 2\cdot\frac{\text{precisión}\cdot\text{exhaustividad}}{\text{precisión} + \text{exhaustividad}} = \frac{VP}{VP + \frac{FN + FP}{2}}.$$

¿Por qué la armónica y no la aritmética? Porque la media armónica da mucho más peso a los valores bajos: un clasificador solo obtiene un F1 alto si **ambas** métricas son altas. Con precisión 1.0 y exhaustividad 0.01, la media aritmética sería 0.505 (¡parece aceptable!), pero F1 = 0.0198.

```python
print(f"F1: {f1_score(y_ent_5, y_pred_5):.4f}")
p_, r_ = 1.0, 0.01
print(f"Precisión 1.0 y exhaustividad 0.01 → media aritmética: {(p_ + r_) / 2:.3f}, F1: {2 * p_ * r_ / (p_ + r_):.4f}")
```

Cuando una de las dos importa más, se usa $F_\beta$, que pondera la exhaustividad $\beta$ veces más que la precisión:

$$F_\beta = (1+\beta^2)\frac{\text{precisión}\cdot\text{exhaustividad}}{\beta^2\,\text{precisión} + \text{exhaustividad}}.$$

$F_2$ favorece la exhaustividad (detección de enfermedades); $F_{0.5}$, la precisión.

### ¿Qué importa más? Depende del costo de los errores

* Un filtro que decide qué videos son **aptos para niños**: preferimos rechazar muchos videos buenos (baja exhaustividad) con tal de que los que aprueba sean seguros (alta precisión).
* Un sistema que detecta **ladrones en cámaras de seguridad**: preferimos muchas falsas alarmas (baja precisión) con tal de atrapar a casi todos (alta exhaustividad).
* **Diagnóstico de cáncer**: un falso negativo (no detectar un cáncer) suele ser mucho más grave que un falso positivo (que lleva a más pruebas). Prioridad: exhaustividad.
* **Tratamiento agresivo con efectos secundarios graves**: un falso positivo (tratar a alguien sano) puede ser inaceptable. Prioridad: precisión.

Desafortunadamente, no se pueden tener ambas a la vez: aumentar la precisión reduce la exhaustividad y viceversa. Es el **compromiso precisión/exhaustividad**.

## 10.6 El umbral de decisión

Para entender el compromiso, veamos cómo decide el clasificador. Para cada instancia calcula una **puntuación** (*score*) $s$ con su **función de decisión**. Si $s\ge\alpha$, predice positivo; si no, negativo. El número $\alpha$ es el **umbral de decisión**. Puedes pensar en él como "qué tan exigente soy para decir *positivo*":

* Al **subir** $\alpha$ se predicen **menos** positivos: VP y FP bajan (o se mantienen); VN y FN suben. La precisión suele subir; la exhaustividad baja.
* Al **bajar** $\alpha$ ocurre lo contrario.
* Casos extremos: con $\alpha > \max(s)$ todo es negativo (VP = FP = 0); con $\alpha\le\min(s)$ todo es positivo (VN = FN = 0).

```python
puntuaciones = cross_val_predict(sgd, X_ent, y_ent_5, cv=3, method="decision_function")
print("Puntuaciones de las primeras 5 instancias:", puntuaciones[:5].round(1))

for umbral in [-2000, 0, 2000]:
    pred = puntuaciones >= umbral
    print(f"umbral={umbral:>6}: positivos predichos={pred.sum():>4}, "
          f"precisión={precision_score(y_ent_5, pred, zero_division=0):.3f}, exhaustividad={recall_score(y_ent_5, pred):.3f}")
```

### La curva precisión-exhaustividad

`precision_recall_curve` calcula ambas métricas para **todos** los umbrales posibles:

```python
from sklearn.metrics import precision_recall_curve

precisiones, exhaustividades, umbrales = precision_recall_curve(y_ent_5, puntuaciones)

# Umbral más bajo que garantiza al menos 95% de precisión
idx_95 = np.argmax(precisiones >= 0.95)
umbral_95 = umbrales[idx_95]

fig, ejes = plt.subplots(1, 2, figsize=(14, 4.5))
ejes[0].plot(umbrales, precisiones[:-1], "b--", label="precisión")
ejes[0].plot(umbrales, exhaustividades[:-1], "g-", label="exhaustividad")
ejes[0].axvline(umbral_95, color="k", ls=":", label=f"umbral para 95% de precisión")
ejes[0].set_xlabel("Umbral"); ejes[0].legend(); ejes[0].set_title("Precisión y exhaustividad según el umbral")
ejes[1].plot(exhaustividades, precisiones, "b-")
ejes[1].plot(exhaustividades[idx_95], precisiones[idx_95], "ko", label="95% de precisión")
ejes[1].set_xlabel("Exhaustividad"); ejes[1].set_ylabel("Precisión"); ejes[1].set_title("Curva precisión-exhaustividad"); ejes[1].legend()
plt.tight_layout(); plt.show()

pred_95 = puntuaciones >= umbral_95
print(f"Con umbral {umbral_95:.0f}: precisión = {precision_score(y_ent_5, pred_95):.3f}, "
      f"exhaustividad = {recall_score(y_ent_5, pred_95):.3f}")
```

Observa que la curva de precisión es más "rugosa": al subir el umbral la precisión **casi** siempre sube, pero a veces baja (si el positivo que se pierde era correcto). La exhaustividad, en cambio, solo puede bajar.

> **"Necesito 99% de precisión".** Ante una petición así, la respuesta debe ser: *¿con qué exhaustividad?* Es fácil construir un clasificador con cualquier precisión que quieras; basta con subir el umbral lo suficiente.

## 10.7 La curva ROC

La curva **ROC** (*Receiver Operating Characteristic*, nacida en el análisis de radares de la Segunda Guerra Mundial) grafica la **tasa de verdaderos positivos** (exhaustividad) frente a la **tasa de falsos positivos** $\text{FPR} = \frac{FP}{FP+VN} = 1-\text{especificidad}$, para todos los umbrales.

* Un clasificador perfecto pasa por la esquina superior izquierda (TPR = 1, FPR = 0).
* Un clasificador aleatorio sigue la diagonal.

El **área bajo la curva ROC** (AUC) resume la curva en un número: 1 es perfecto; 0.5, aleatorio. Tiene una interpretación probabilística preciosa:

$$\text{AUC} = P\big(s(\text{positivo al azar}) > s(\text{negativo al azar})\big),$$

la probabilidad de que el modelo dé una puntuación mayor a un positivo elegido al azar que a un negativo elegido al azar. Es decir, mide qué tan bien **ordena** el modelo, independientemente del umbral.

```python
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

fpr, tpr, _ = roc_curve(y_ent_5, puntuaciones)
bosque = RandomForestClassifier(random_state=42)
prob_bosque = cross_val_predict(bosque, X_ent, y_ent_5, cv=3, method="predict_proba")[:, 1]
fpr_b, tpr_b, _ = roc_curve(y_ent_5, prob_bosque)

plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f"SGD (AUC = {roc_auc_score(y_ent_5, puntuaciones):.4f})")
plt.plot(fpr_b, tpr_b, label=f"Bosque aleatorio (AUC = {roc_auc_score(y_ent_5, prob_bosque):.4f})")
plt.plot([0, 1], [0, 1], "k--", label="aleatorio (AUC = 0.5)")
plt.xlabel("Tasa de falsos positivos"); plt.ylabel("Tasa de verdaderos positivos (exhaustividad)")
plt.title("Curvas ROC"); plt.legend(); plt.show()

# Verificamos la interpretación probabilística
pos, neg = puntuaciones[y_ent_5], puntuaciones[~y_ent_5]
print(f"P(s_pos > s_neg) estimada a mano: {(pos[:, None] > neg[None, :]).mean():.4f}")
```

### ¿ROC o precisión-exhaustividad?

Regla práctica: **prefiere la curva precisión-exhaustividad cuando la clase positiva es rara** o cuando te importan más los falsos positivos que los falsos negativos. La ROC puede verse engañosamente bien con muchos negativos: una FPR de 1% parece pequeña, pero con 1,000,000 de negativos son 10,000 falsas alarmas. El resumen numérico de la curva PR es la **precisión promedio** (`average_precision_score`).

```python
from sklearn.metrics import average_precision_score, PrecisionRecallDisplay

fig, eje = plt.subplots(figsize=(6, 5))
PrecisionRecallDisplay.from_predictions(y_ent_5, puntuaciones, name="SGD", ax=eje)
PrecisionRecallDisplay.from_predictions(y_ent_5, prob_bosque, name="Bosque aleatorio", ax=eje)
plt.title("Curvas precisión-exhaustividad"); plt.show()
```

El bosque aleatorio domina claramente al SGD en ambas curvas.

## 10.8 Elegir el umbral según los costos: un caso médico

Pasemos a un problema donde los errores tienen consecuencias reales: el diagnóstico de **cáncer de mama** (569 tumores, 30 medidas de las células). Supongamos que el equipo médico estima que **no detectar un tumor maligno es 10 veces peor** que una falsa alarma (que solo conduce a una biopsia adicional).

```python
from sklearn.datasets import load_breast_cancer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

cancer = load_breast_cancer()
# En este conjunto, 0 = maligno y 1 = benigno. Lo invertimos para que el positivo sea "maligno".
Xc, yc = cancer.data, 1 - cancer.target
Xc_ent, Xc_pru, yc_ent, yc_pru = train_test_split(Xc, yc, test_size=0.3, stratify=yc, random_state=0)

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xc_ent, yc_ent)
prob_val = cross_val_predict(clf, Xc_ent, yc_ent, cv=5, method="predict_proba")[:, 1]

costo_fn, costo_fp = 10, 1
umbrales_c = np.linspace(0.01, 0.99, 99)
costos = []
for u in umbrales_c:
    vn_, fp_, fn_, vp_ = confusion_matrix(yc_ent, prob_val >= u).ravel()
    costos.append(costo_fn * fn_ + costo_fp * fp_)
u_opt = umbrales_c[np.argmin(costos)]

plt.plot(umbrales_c, costos); plt.axvline(0.5, color="gray", ls="--", label="umbral por defecto (0.5)")
plt.axvline(u_opt, color="r", ls=":", label=f"umbral de mínimo costo ({u_opt:.2f})")
plt.xlabel("Umbral sobre la probabilidad de malignidad"); plt.ylabel("Costo total (validación cruzada)"); plt.legend(); plt.show()
```

El umbral óptimo es mucho menor que 0.5: como los falsos negativos son caros, conviene decir "maligno" con menos evidencia. Evaluemos ambos umbrales en el conjunto de prueba:

```python
prob_pru = clf.predict_proba(Xc_pru)[:, 1]
for nombre, u in [("0.50 (por defecto)", 0.5), (f"{u_opt:.2f} (mínimo costo)", u_opt)]:
    pred = prob_pru >= u
    vn_, fp_, fn_, vp_ = confusion_matrix(yc_pru, pred).ravel()
    print(f"Umbral {nombre}: FN={fn_}, FP={fp_}, exhaustividad={recall_score(yc_pru, pred):.3f}, "
          f"precisión={precision_score(yc_pru, pred):.3f}, costo={costo_fn * fn_ + costo_fp * fp_}")
```

> **Teoría de la decisión.** Si las probabilidades están bien calibradas, el umbral que minimiza el costo esperado tiene una fórmula: conviene predecir positivo cuando $p\cdot C_{FN} > (1-p)\cdot C_{FP}$, es decir, cuando $p > \frac{C_{FP}}{C_{FP}+C_{FN}} = \frac{1}{11}\approx 0.09$. El umbral empírico encontrado arriba suele estar en esa vecindad.

scikit-learn automatiza la búsqueda del umbral con validación cruzada en `TunedThresholdClassifierCV`:

```python
from sklearn.model_selection import TunedThresholdClassifierCV
from sklearn.metrics import make_scorer

def costo_negativo(y_real, y_pred):
    vn_, fp_, fn_, vp_ = confusion_matrix(y_real, y_pred, labels=[0, 1]).ravel()
    return -(costo_fn * fn_ + costo_fp * fp_)

afinado = TunedThresholdClassifierCV(clf, scoring=make_scorer(costo_negativo), cv=5).fit(Xc_ent, yc_ent)
print(f"Umbral elegido por TunedThresholdClassifierCV: {afinado.best_threshold_:.3f}")
print("Matriz de confusión en prueba:\n", confusion_matrix(yc_pru, afinado.predict(Xc_pru)))
```

## 10.9 Clasificación multiclase

Los clasificadores **multiclase** distinguen más de dos clases. Algunos lo hacen de forma nativa (regresión logística multinomial, árboles, bosques, k-NN, Naive Bayes); otros son estrictamente binarios (SVM, `SGDClassifier`) y se extienden combinando varios clasificadores binarios:

* **Uno contra todos** (*One-vs-Rest*, OvR): entrenar un clasificador por clase (¿es un 0?, ¿es un 1?, …) y elegir la clase con mayor puntuación. Para 10 clases, 10 clasificadores.
* **Uno contra uno** (*One-vs-One*, OvO): entrenar un clasificador por cada **par** de clases (0 vs 1, 0 vs 2, …, 8 vs 9) y elegir la clase que gana más duelos. Para $K$ clases, $K(K-1)/2$ clasificadores (¡45 para 10 dígitos!), pero cada uno se entrena solo con los datos de dos clases. Conviene para algoritmos que escalan mal con el tamaño del conjunto (como las SVM).

scikit-learn elige automáticamente: `SVC` usa OvO internamente; `SGDClassifier`, OvR. También se puede forzar con `OneVsRestClassifier` y `OneVsOneClassifier`:

```python
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier

svc = SVC(random_state=42).fit(X_ent, y_ent)
print("Puntuaciones de decisión para una imagen:", svc.decision_function(X_pru[:1]).round(2))
print("Clase predicha:", svc.predict(X_pru[:1]), "| real:", y_pru[:1])

ovr = OneVsRestClassifier(SVC(random_state=42)).fit(X_ent, y_ent)
ovo = OneVsOneClassifier(SVC(random_state=42)).fit(X_ent, y_ent)
print(f"Número de clasificadores → OvR: {len(ovr.estimators_)}, OvO: {len(ovo.estimators_)}")
print(f"Exactitud en prueba → OvR: {ovr.score(X_pru, y_pru):.4f}, OvO: {ovo.score(X_pru, y_pru):.4f}")
```

### Análisis de errores

Supongamos que ya tenemos un modelo prometedor y queremos mejorarlo. Una forma excelente es **analizar los tipos de errores** que comete, empezando por la matriz de confusión multiclase:

```python
sgd_multi = make_pipeline(StandardScaler(), SGDClassifier(random_state=42))
y_pred_multi = cross_val_predict(sgd_multi, X_ent, y_ent, cv=3)

fig, ejes = plt.subplots(1, 2, figsize=(14, 5.5))
ConfusionMatrixDisplay.from_predictions(y_ent, y_pred_multi, ax=ejes[0], cmap="Blues", colorbar=False)
ejes[0].set_title("Conteos"); ejes[0].grid(False)
pesos_error = (y_pred_multi != y_ent)
ConfusionMatrixDisplay.from_predictions(y_ent, y_pred_multi, sample_weight=pesos_error, normalize="true",
                                        values_format=".0%", ax=ejes[1], cmap="Reds", colorbar=False)
ejes[1].set_title("Solo errores, normalizado por fila"); ejes[1].grid(False)
plt.tight_layout(); plt.show()
```

La gráfica de la derecha muestra, para cada clase real, **cómo se distribuyen sus errores**. Las celdas más oscuras revelan las confusiones sistemáticas: qué dígitos se toman por cuáles. Con esa información podemos actuar: conseguir más ejemplos de esos dígitos, crear características nuevas (por ejemplo, el número de "lazos" cerrados: 8 tiene dos, 6 y 9 uno, 1 ninguno), o preprocesar las imágenes (centrarlas, enderezarlas).

### Métricas multiclase: promedios

Precisión, exhaustividad y F1 se definen por clase. Para resumirlas hay tres promedios:

* **Macro:** promedio simple de las métricas de cada clase. Trata a todas las clases por igual (las raras pesan lo mismo que las frecuentes).
* **Ponderado** (*weighted*): promedio ponderado por el número de instancias de cada clase (*soporte*).
* **Micro:** suma VP, FP y FN de todas las clases y calcula la métrica global. En multiclase, la precisión, exhaustividad y F1 micro coinciden con la exactitud.

```python
from sklearn.metrics import classification_report

print(classification_report(y_ent, y_pred_multi, digits=3))
```

## 10.10 Clases desbalanceadas

Muchos problemas reales están desbalanceados: fraude, fallas de equipo, enfermedades raras. Usemos el conjunto de **billetes** (autenticación de billetes a partir de características de imágenes) y desbalancéemoslo artificialmente para que solo el 5% sean falsos:

```python
billetes = pd.read_csv("data/billetes/data_banknote_authentication.csv")
print(billetes["class"].value_counts().to_dict())
rng = np.random.default_rng(0)
falsos = billetes[billetes["class"] == 1]
verdaderos = billetes[billetes["class"] == 0]
desb = pd.concat([verdaderos, falsos.sample(int(len(verdaderos) * 0.05 / 0.95), random_state=0)])
Xb, yb = desb.drop(columns="class").values, desb["class"].values
print(f"Conjunto desbalanceado: {len(yb)} billetes, {yb.mean():.1%} falsos")
```

Estrategias para manejar el desbalance:

1. **Usar métricas adecuadas:** F1, precisión promedio, **exactitud balanceada** (promedio de la exhaustividad de cada clase), **coeficiente de correlación de Matthews** (MCC). Nunca la exactitud a secas.
2. **Estratificar** las particiones.
3. **Ponderar las clases** en la función de costo: `class_weight="balanced"` multiplica la pérdida de cada instancia por $\frac{n}{K\cdot n_k}$, de modo que la clase rara pesa más.
4. **Ajustar el umbral** (sección 10.8).
5. **Remuestrear**: submuestrear la clase mayoritaria o sobremuestrear la minoritaria (con copias o con ejemplos sintéticos como SMOTE, de la biblioteca `imbalanced-learn`). **Siempre dentro del pipeline y solo en entrenamiento**: nunca remuestrees antes de partir los datos.

```python
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold

def evaluar_desbalance(modelo, nombre):
    pred = cross_val_predict(modelo, Xb, yb, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    return {"modelo": nombre, "exactitud": accuracy_score(yb, pred), "exactitud balanceada": balanced_accuracy_score(yb, pred),
            "precisión": precision_score(yb, pred), "exhaustividad": recall_score(yb, pred),
            "F1": f1_score(yb, pred), "MCC": matthews_corrcoef(yb, pred)}

filas = [
    evaluar_desbalance(DummyClassifier(strategy="most_frequent"), "Siempre 'verdadero'"),
    evaluar_desbalance(make_pipeline(StandardScaler(), LogisticRegression(C=0.05)), "Logística"),
    evaluar_desbalance(make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced")), "Logística balanceada"),
]
pd.DataFrame(filas).set_index("modelo").round(3)
```

El clasificador tonto tiene 95% de exactitud y es inútil (exhaustividad 0, MCC 0). Ponderar las clases aumenta la exhaustividad, a cambio de algo de precisión.

> **El coeficiente de Matthews** es la correlación entre etiquetas reales y predichas: $\text{MCC} = \frac{VP\cdot VN - FP\cdot FN}{\sqrt{(VP+FP)(VP+FN)(VN+FP)(VN+FN)}}\in[-1,1]$. Usa las cuatro celdas de la matriz de confusión y es robusto al desbalance: muchos autores lo recomiendan como resumen único para clasificación binaria.

## 10.11 Probabilidades calibradas

Muchos clasificadores ofrecen `predict_proba`. Pero ¿son **probabilidades** de verdad? Un clasificador está **calibrado** si, entre todas las instancias a las que asigna probabilidad 0.8, aproximadamente el 80% son positivas. La regresión logística suele estar bien calibrada; Naive Bayes tiende a ser demasiado confiado (probabilidades cerca de 0 y 1); los bosques aleatorios, demasiado tímidos; las SVM ni siquiera producen probabilidades de forma natural.

```python
from sklearn.calibration import CalibrationDisplay, CalibratedClassifierCV
from sklearn.naive_bayes import GaussianNB

fig, eje = plt.subplots(figsize=(6.5, 6))
for nombre, modelo in [("Regresión logística", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
                       ("Naive Bayes", GaussianNB()),
                       ("Naive Bayes calibrado", CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5))]:
    modelo.fit(Xc_ent, yc_ent)
    CalibrationDisplay.from_estimator(modelo, Xc_pru, yc_pru, n_bins=6, name=nombre, ax=eje)
plt.title("Curvas de calibración (cáncer de mama)"); plt.show()
```

La diagonal representa la calibración perfecta. `CalibratedClassifierCV` corrige las probabilidades de cualquier clasificador mediante una regresión sigmoide (*Platt scaling*) o isotónica. La calibración importa siempre que uses la probabilidad como tal: para decidir con costos, para priorizar casos o para comunicar riesgos.

## 10.12 Otras variantes: multietiqueta y multisalida

* **Clasificación multietiqueta:** cada instancia puede tener **varias** etiquetas a la vez (una foto con Alicia y Beto: [Alicia=1, Beto=1, Carla=0]). Algunos clasificadores lo soportan de forma nativa (k-NN, árboles); para otros existe `MultiOutputClassifier` o `ClassifierChain`.
* **Clasificación multisalida:** generalización en la que cada etiqueta puede ser multiclase (por ejemplo, predecir la intensidad de cada píxel de una imagen limpia a partir de una con ruido).

```python
from sklearn.neighbors import KNeighborsClassifier

y_multietiqueta = np.c_[y_ent >= 7, y_ent % 2 == 1]       # ¿es grande (≥7)? ¿es impar?
knn = KNeighborsClassifier().fit(X_ent, y_multietiqueta)
print("Imagen de un", y_pru[0], "→ [grande, impar] =", knn.predict(X_pru[:1]))
print(f"F1 macro de las dos etiquetas (VC): "
      f"{f1_score(y_multietiqueta, cross_val_predict(knn, X_ent, y_multietiqueta, cv=3), average='macro'):.3f}")
```

## Resumen

* La **exactitud** engaña con clases desbalanceadas; compara siempre con un clasificador tonto.
* La **matriz de confusión** (VP, FP, VN, FN) es la base de todas las métricas.
* **Precisión**: calidad de las alarmas; **exhaustividad**: cobertura de los positivos; **F1**: su media armónica.
* El **umbral de decisión** regula el compromiso entre precisión y exhaustividad; elígelo según el **costo** de cada error (`TunedThresholdClassifierCV`).
* La curva **ROC** y su **AUC** miden la capacidad de ordenar; con clases raras, prefiere la curva **precisión-exhaustividad**.
* Multiclase: **OvR** y **OvO**; promedios **macro**, **ponderado** y **micro**; analiza la matriz de confusión para encontrar errores sistemáticos.
* Desbalance: métricas adecuadas, estratificación, `class_weight`, ajuste de umbral y remuestreo dentro del *pipeline*.
* Si usas probabilidades como tales, verifica su **calibración**.

## Ejercicios

1. Un clasificador tiene VP = 40, FP = 10, FN = 20, VN = 930. Calcula exactitud, precisión, exhaustividad, especificidad, F1 y MCC.
2. ¿Por qué la precisión no es monótona respecto al umbral pero la exhaustividad sí?
3. Un detector de fraude marca 1,000 transacciones al día y el equipo solo puede revisar 100. ¿Qué métrica optimizarías y cómo elegirías el umbral?
4. Demuestra que, en clasificación multiclase, la precisión micro es igual a la exactitud.
5. **Práctica.** Construye un clasificador para los dígitos que logre más de 98% de exactitud en prueba (pista: `KNeighborsClassifier` o `SVC` con búsqueda en malla).
6. **Práctica.** *Aumento de datos*: crea copias de las imágenes de entrenamiento desplazadas un píxel en cada dirección (`scipy.ndimage.shift`) y reentrena. ¿Mejora la exactitud?
7. **Práctica.** Con `data/diabetes/diabetes.csv`, define como positivo `target > 200` y construye el mejor clasificador posible según F1. Reporta la matriz de confusión en prueba y elige un umbral para una exhaustividad de al menos 80%.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. Exactitud = 970/1000 = 0.97; precisión = 40/50 = 0.80; exhaustividad = 40/60 = 0.667; especificidad = 930/940 = 0.989; F1 = 0.727; MCC = (40·930 − 10·20)/√(50·60·940·950) ≈ 0.715.
2. Al subir el umbral se eliminan positivos predichos; si el que se elimina era un VP, la precisión puede bajar. La exhaustividad tiene denominador fijo (VP + FN) y su numerador solo puede disminuir.
3. Precisión en las 100 primeras (*precision@k*): ordena por puntuación y toma el umbral que deja exactamente 100 alertas.
4. Sumando sobre clases, cada error es un FP para una clase (la predicha), así que $\sum_k VP_k + \sum_k FP_k = n$ y la precisión micro es $\sum_k VP_k / n$.
5. `GridSearchCV(KNeighborsClassifier(), {"n_neighbors": [1,3,5], "weights": ["uniform","distance"]})`.
6. Suele mejorar algunas décimas: el modelo se vuelve más tolerante a desplazamientos.
7. Usa `class_weight="balanced"`, compara modelos con F1 en validación cruzada y elige el umbral con `precision_recall_curve`.
</details>
