# Business Prop SRL — Predicción de pago de comisión

Primer parcial de **Ciencia de Datos** (UNLaM, 2.º cuatrimestre 2026). Es un problema de **clasificación binaria desbalanceada con una métrica de negocio**: a partir de avisos de casas en venta, hay que predecir cuáles **pagan comisión** (`paga_comision`) y elegir los modelos según cuánto dinero ganan, no según su *accuracy*.

| | |
|---|---|
| **Datos** | 61.577 avisos etiquetados (`casas_entrenamiento.csv`) y 41.054 a predecir (`casas_predecir.csv`) |
| **Clase positiva** | "paga": 11,1 % de los avisos |
| **Métrica** | ganancia = 100 · VP − 50 · FP (US$) |
| **Objetivo de aprobación** | más de US$ 300.000 sobre `casas_predecir.csv` (US$ 7,31 por aviso) |
| **Resultado en test** | US$ 144.850 y 143.350 (≈ US$ 7,9 por aviso, 71 % de la ganancia máxima posible) |
| **Ganancia esperada en la entrega** | entre US$ 324.400 y 340.800 (8 % a 14 % por encima del objetivo) |
| **Herramientas** | Python, `numpy`, `pandas`, `scikit-learn` ≥ 1.4, `matplotlib`, `seaborn` |

El enunciado completo está en [`enunciado.md`](enunciado.md).

---

## Contenido del repositorio

```
├── enunciado.md                  Consigna del parcial (con los valores corregidos)
├── dataset/
│   ├── casas_entrenamiento.csv   Avisos etiquetados
│   └── casas_predecir.csv        Avisos a predecir (sin etiqueta)
├── primer_parcial.ipynb          Notebook completo: EDA, preparación, modelado y entrega (~20 min)
├── modelos_finales.ipynb         Solo reentrena los dos modelos finales y genera las entregas (~1 min)
├── primer_parcial_colab.ipynb    Versión del notebook completo para Google Colab
├── modelos_finales_colab.ipynb   Versión del notebook corto para Google Colab
├── casas_entrega.csv             Entrega 1: modelo de máxima ganancia (4.903 avisos "paga")
└── casas_entrega_2.csv           Entrega 2: modelo parsimonioso (4.804 avisos "paga")
```

- **`primer_parcial.ipynb`** es el trabajo principal. Está organizado en 4 partes y 34 secciones, cada una con su justificación y sus conclusiones.
- **`modelos_finales.ipynb`** sirve para verificar de dónde salen los CSV entregados. Copia textualmente las funciones de preparación y fija como constantes las decisiones que el notebook completo toma con validación cruzada (variables, hiperparámetros y umbrales). Genera archivos **idénticos byte a byte** a los del notebook completo.
- Las versiones **`_colab`** descargan los CSV desde Google Drive a `/content/` y se ejecutan con *Run all*, sin montar Drive.

## Cómo ejecutarlo

```bash
pip install numpy pandas "scikit-learn>=1.4" matplotlib seaborn
jupyter notebook primer_parcial.ipynb   # o modelos_finales.ipynb para generar solo las entregas
```

Ejecutar todas las celdas en orden. La primera celda verifica las dependencias y, si falta alguna, indica cómo instalarla. Los notebooks buscan los datos en `dataset/` (o junto al notebook) y guardan las entregas en la misma carpeta que el notebook.

---

## El problema y la función de ganancia

Por cada aviso marcado "paga" que efectivamente paga se cobran **US$ 100**, y por cada aviso marcado "paga" que no paga se devuelven **US$ 50**:

$$\text{ganancia} = 100 \cdot VP - 50 \cdot FP$$

De esta función salen varias ideas que guían todo el trabajo:

- **El *accuracy* no sirve.** Responder siempre "no paga" tiene 88,9 % de *accuracy* y gana US$ 0. Marcar todo como "paga" pierde más de US$ 2 millones.
- **Umbral de decisión de 1/3, no 0,5.** Conviene marcar "paga" cuando la ganancia esperada es positiva: $100\,p - 50\,(1-p) > 0 \iff p > 1/3$. Después se ajusta con validación cruzada (sección 24).
- **La vara es la ganancia por aviso.** La referencia del enunciado (US$ 90.000 en un 30 % de test) es más laxa que el objetivo real: superar US$ 300.000 en 41.054 avisos exige **US$ 7,31 por aviso**, alrededor de US$ 132.900 en el test de 18.184 avisos.
- **Qué precisión y *recall* hacen falta.** Aun con un modelo perfecto, la ganancia máxima en `casas_predecir.csv` es de unos US$ 456.000. Para aprobar hace falta capturar alrededor del 66 % de ese máximo (por ejemplo, 80 % de precisión con 75 % de *recall*), y con menos de ~60 % de precisión el objetivo es inalcanzable.

**Corrección del enunciado.** La primera versión decía que la comisión se paga con precios superiores a US$ 300.000 y fijaba un objetivo de US$ 500.000. El análisis mostró que los dos valores estaban invertidos: el precio extraído de los títulos separa las clases en **US$ 500.000**, y ni un modelo perfecto podría ganar US$ 500.000 en `casas_predecir.csv`. El docente lo confirmó y el enunciado se corrigió.

---

## Metodología

### Parte 1 — Análisis exploratorio (secciones 1 a 12)

- **Calidad de datos:** 851 copias exactas, ~12 % de republicaciones de la misma propiedad, valores imposibles (dormitorios negativos, superficies de 0 m² o de 235.000 m², superficie cubierta mayor que la total) y coordenadas inválidas (el (85; −180) de un geocodificador que falló).
- **Poder predictivo univariado** con el **AUC** de cada variable: `surface_covered` (0,92) y `bathrooms` (0,85) son las más informativas; `lat`/`lon` crudas casi no discriminan (0,55), porque la señal geográfica es local y no lineal.
- **Faltantes informativos (no aleatorios):** que falten las coordenadas o las superficies cambia la tasa de "paga", y algunos datos faltan en bloque.
- **Ubicación:** tasas muy distintas por zona (Palermo/Belgrano 73–78 %, Nordelta 56 %, G.B.A. Zona Oeste 4 %). G.B.A. Zona Norte concentra el 51 % de los "paga".
- **Extracción del precio del título con expresiones regulares.** El dataset no tiene columna de precio, pero el 17 % de los títulos lo menciona (`U$S 190000`, `US$42,000`). En esos avisos, la regla "paga ⇔ precio > US$ 500.000" acierta en el **99,97 %** de los casos. Es el hallazgo central del análisis.
- **Texto:** palabras clave con *lift* alto (*nordelta*, *golf*, *exclusivo*) o casi nulo (*dúplex*, *PH*, *apto crédito*). Los dormitorios, ambientes y m² que aparecen en el título permiten completar miles de faltantes.
- **Correlaciones de Spearman**, robustas a las colas largas de las superficies.

El análisis termina con seis **hipótesis** (H1 a H6) y una tabla de **decisiones de preprocesamiento**, que se ponen a prueba en las partes siguientes.

### Parte 2 — Preparación de los datos y *feature engineering* (secciones 13 a 18)

El eje de esta parte es **evitar la fuga de información (*data leakage*)**:

- **Separación entrenamiento / test por propiedad.** Cada casa se identifica con un hash de su título, ubicación y características, y todas sus publicaciones quedan del mismo lado de la separación 70/30 estratificada. Con una separación aleatoria, el 13 % del test tendría una "gemela" en el entrenamiento y la evaluación sería optimista.
- **Transformaciones fila a fila** (limpieza, variables del propio aviso), que se aplican igual a cualquier conjunto, y **transformaciones aprendidas** solo del entrenamiento.
- **Cálculo *out-of-fold* por propiedad.** Las variables que usan la etiqueta se calculan, para cada partición del entrenamiento, con las otras cuatro (el mismo esquema del `TargetEncoder` de scikit-learn). Así ningún aviso "ve" su propia etiqueta. Al final se verifica que el AUC de cada variable sea igual en entrenamiento y en test.

Variables construidas:

| Variable | Técnica |
|---|---|
| `l1_*`, `l2_*` | *One-hot encoding* agrupando las regiones poco frecuentes |
| `te_l3`, `te_l4`, `te_l5` | ***Target encoding* jerárquico suavizado**: cada barrio se acerca a la tasa de su ciudad según la cantidad de avisos que tiene, $\frac{\text{pagan} + m \cdot \text{te}(\text{padre})}{n + m}$, con $m = 20$ |
| `tasa_vecinos` | Tasa de "paga" de los **30 vecinos más cercanos** con distancia ***haversine***. Le ganó a los clusters de KMeans (AUC 0,861 contra 0,799) |
| `log_precio_estimado` | **Tasación por comparables**: mediana del US$/m² de las 20 referencias con precio más cercanas × superficie cubierta (AUC 0,94) |
| `score_titulo` | **TF-IDF** de palabras y bigramas + **regresión logística** que resume el título en una probabilidad (*feature embedding*, AUC 0,91) |
| `log_precio_titulo`, palabras clave | Precio extraído con regex y variables binarias por palabra |
| Indicadores de faltante | Uno por par en coordenadas y superficies |

Además se corrigen las coordenadas mal geocodificadas (a más de 50 km del centro de su ciudad) y se intercambian las superficies invertidas, una decisión que se toma comparando AUC. Todo queda encapsulado en **`PreparadorCasas`**, un transformador compatible con `Pipeline` de scikit-learn, cuyo `fit_transform` devuelve las variables *out-of-fold*.

### Parte 3 — Modelado (secciones 19 a 28)

- **Validación cruzada agrupada** (`StratifiedGroupKFold`, 5 particiones por propiedad). El preparador se ajusta dentro de cada partición. El test se usa **una sola vez**, al final.
- **Comparación de seis algoritmos** (regresión logística, Naive Bayes, KNN, árbol de decisión, *random forest* y `HistGradientBoostingClassifier`) con cinco conjuntos de variables, que funciona como prueba de las hipótesis: el título y la ubicación suman, las fechas no. Los ensambles de árboles quedan arriba.
- **Variabilidad por semilla.** Antes de comparar se mide cuánto cambia la ganancia solo por azar (5 semillas). De ahí sale una **tolerancia de US$ 1.500**, por debajo de la cual una diferencia no alcanza para preferir un modelo sobre otro.
- **Selección de variables** por **importancia por permutación medida en ganancia**, dentro de la validación cruzada. Para evaluar cada partición se usa el ranking calculado con las otras cuatro, y se reentrena con las N mejores para N = 5 … todas.
- **Ajuste de hiperparámetros** con búsqueda aleatoria (`ParameterSampler`), revisando los bordes de la grilla y midiendo el **optimismo** de quedarse con la mejor de 15 configuraciones.
- **Ensamble por votación suave** (`VotingClassifier`) de *gradient boosting* y *random forest*.
- **Dos modelos con criterios fijados antes de ver los resultados:**
  - **Máxima ganancia:** ensamble con las 78 variables (CV US$ 139.100, umbral 0,30).
  - **Parsimonioso:** *random forest* con 15 variables (CV US$ 137.700, umbral 0,33), dentro de la tolerancia y con muchas menos variables.
- **Umbral y calibración:** curva de ganancia según el umbral, suavizada con un promedio móvil, y curva de calibración.
- **Evaluación en test:** US$ 144.850 y 143.350, **+23 %** sobre el modelo original (*gradient boosting* con las variables base). Con precio en el título los modelos son casi perfectos; casi todos los errores están en el 83 % de avisos sin precio.
- **Interpretación** con importancia por permutación en el test: precio del título, `score_titulo`, baños, `tasa_vecinos`, precio estimado y superficie cubierta. Cuatro de las seis principales se crearon en la Parte 2.
- **Curva de aprendizaje:** la ganancia sube unos US$ 7.000 cada vez que se duplican los datos, así que los modelos finales se reentrenan con todos los avisos etiquetados.

### Parte 4 — Predicción y entrega (secciones 29 a 34)

- **Verificaciones del entregable:** mismas columnas, ids sin repetir y ninguno perteneciente al entrenamiento.
- **Validación adversaria:** un clasificador que intenta distinguir los avisos de entrenamiento de los de `casas_predecir.csv` obtiene AUC 0,502, igual que con dos mitades al azar (0,501). Los dos archivos vienen del mismo universo.
- **Regla de propiedades ya etiquetadas:** el 15,6 % de los avisos a predecir son republicaciones de casas con etiqueta conocida y consistente, y se copia esa etiqueta. Se validó con 6 separaciones aleatorias y mejoró la ganancia en las 6.
- **Ganancia esperada** estimada de dos formas: con la ganancia por aviso proyectada por la curva de aprendizaje y con las probabilidades calibradas. Este segundo método se probó antes en el test, donde subestimó la ganancia real en un 4,5 %.

---

## Resultados

El enunciado permite entregar dos predicciones, y los dos modelos elegidos buscan cosas distintas:

- **Máxima ganancia:** el candidato que más gana en validación cruzada, sin importar cuántas variables use.
- **Parsimonioso:** sigue el **principio de parsimonia**. Entre los modelos que ganan casi lo mismo que el primero, se queda con el más simple: una ganancia apenas menor (US$ 1.400 menos en validación cruzada, alrededor del 1 %) con un solo *random forest* de **15 variables** en lugar de un ensamble de dos modelos (*gradient boosting* y *random forest*) con **78 variables**. Un modelo más simple tiene en general menos riesgo de sobreajustar, depende de menos datos que podrían cambiar o faltar en `casas_predecir.csv` y es más fácil de explicar. En este caso, la validación cruzada por propiedad no llegó a mostrar que generalice mejor que el modelo grande.

Como cuenta la mejor de las dos entregas, presentar ambas cubre los dos riesgos: que la ventaja chica del modelo grande no se repita, o que el modelo simple pierda algo de señal.

| Entrega | Modelo | Umbral | CV (5 semillas) | Test | Avisos "paga" | Ganancia esperada |
|---|---|---|---|---|---|---|
| `casas_entrega.csv` | Ensamble HGB + RF, 78 variables | 0,30 | US$ 139.100 | US$ 144.850 | 4.903 | US$ 326.600 – 340.800 |
| `casas_entrega_2.csv` | *Random forest*, 15 variables | 0,33 | US$ 137.700 | US$ 143.350 | 4.804 | US$ 324.400 – 335.400 |

### Hipótesis

| Hipótesis | Resultado |
|---|---|
| **H1** — "paga" ⇔ precio > US$ 500.000 | Confirmada: el precio del título es la variable más importante de los dos modelos |
| **H2** — El tamaño sustituye al precio | Confirmada: baños y superficie cubierta, entre las seis más importantes |
| **H3** — La ubicación multiplica el valor | Confirmada: el precio por comparables y `tasa_vecinos`, entre las cinco más importantes |
| **H4** — Los faltantes informan | En parte: los árboles los aprovechan sin necesidad de indicadores explícitos |
| **H5** — El título aporta información del segmento | Confirmada: `score_titulo`, entre las tres más importantes |
| **H6** — Las fechas aportan poco | Confirmada: quedan fuera de los modelos |

### Limitaciones

- Los errores se concentran en los avisos **sin precio en el título**, donde los modelos logran alrededor del 65 % de la ganancia máxima. Mejorar ahí probablemente requiera datos que el dataset no tiene.
- Las diferencias entre los mejores candidatos son del orden del azar entre semillas.
- La selección de variables evita la fuga más directa, pero no es una validación cruzada anidada completa.
- La validación adversaria comprueba que las variables tienen la misma distribución, pero no puede comprobar que las etiquetas de `casas_predecir.csv` sigan la misma lógica.

---

## Conceptos trabajados

Clasificación desbalanceada · métrica de negocio y umbral óptimo · EDA con AUC univariado · faltantes no aleatorios · extracción de información con regex · *data leakage* y separación agrupada · *target encoding* jerárquico *out-of-fold* · KNN geográfico con distancia haversine · tasación por comparables · TF-IDF + regresión logística como *feature embedding* · transformadores propios de scikit-learn y `Pipeline` · `StratifiedGroupKFold` · varianza por semilla y tolerancia · importancia por permutación · búsqueda aleatoria de hiperparámetros · ensambles (*bagging*, *boosting*, votación suave) · calibración de probabilidades · curva de aprendizaje · validación adversaria · reproducibilidad de las entregas.
