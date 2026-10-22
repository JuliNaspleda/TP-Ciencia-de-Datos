# Pendientes del primer parcial

Cosas que faltan probar en `primer_parcial.ipynb`, con la sección donde irían.

## 1. Agregar Naive Bayes y KNN a la comparación de algoritmos

**Dónde:** sección 21 ("Comparación de algoritmos y de conjuntos de variables"), celda `p3-08`, en el diccionario `ALGORITMOS`.

**Qué hacer:**

- Agregar dos entradas, con imputación (y escalado en KNN) igual que la regresión logística, porque ninguno acepta faltantes:
  - `make_pipeline(SimpleImputer(strategy="median", add_indicator=True), GaussianNB())`
  - `make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), KNeighborsClassifier(...))` (probar algún `n_neighbors`, por ejemplo 30 o 50)
- Importar `GaussianNB` (`sklearn.naive_bayes`) y `KNeighborsClassifier` (`sklearn.neighbors`) en la celda `p3-02`.
- Agregar sus colores y marcadores en `ESTILO_ALGORITMO` (celda `p3-09`).
- Actualizar la tabla de algoritmos del markdown `p3-07` y las conclusiones de `p3-10`.

**Qué se espera y por qué comentarlo:**

- Naive Bayes supone variables independientes dentro de cada clase, y acá hay muchas correlacionadas (superficies, precio estimado, palabras del título y `score_titulo`).
- KNN sufre con 78 dimensiones, necesita escalado y es lento para predecir. Además, la idea de vecinos ya está en la variable `tasa_vecinos` (KNN geográfico con k = 30).
- Aunque se espere que queden abajo, conviene **medirlo** en lugar de suponerlo.

## 2. Selección de variables individuales (top N por importancia)

**Dónde:** una sección nueva **después de la 22 o la 23** (por ejemplo, "Selección de variables"), con el _gradient boosting_ ajustado ya elegido. La sección 21 se deja como está (grupos), porque responde otra pregunta (qué aporta cada fuente de información, hipótesis H1–H6) y en ese punto todavía no hay modelo elegido con el cual calcular importancias.

**Qué hacer:**

1. **Ranking dentro de la validación cruzada (no en el test):** en cada una de las 5 particiones, entrenar el modelo elegido con los 4 folds de entrenamiento y calcular la importancia por permutación medida en **ganancia** sobre el fold de validación. Promediar los 5 rankings.
2. **Probar distintos N:** para N = 5, 7, 10, 15, 20, 37 y 78, reentrenar con las N mejores variables y medir la ganancia _out-of-fold_ (con `predecir_oof` / `resumir`).
3. **Elegir** el N más chico cuya ganancia no baje más que el ruido entre particiones (≈ US$ 1.000–2.000). Si ninguno iguala al modelo completo, quedarse con las 78.
4. Opcional (más robusto): eliminación hacia atrás, sacando la menos importante, reentrenando y recalculando el ranking en cada paso.

**Cuidados:**

- **No** usar el ranking de la sección 26: está calculado sobre el test y elegir variables con él sería una fuga.
- La importancia por permutación subestima variables redundantes (si se desordena una, el modelo usa la otra) y no es aditiva: siempre hay que **reentrenar** con las N elegidas, no deducir el resultado del ranking.
- Si el ranking y la evaluación usan los mismos folds, la estimación queda levemente optimista; lo estricto es validación cruzada anidada. Si se hace la versión simple, aclararlo como limitación.
- No ordenar por correlación con el target: es lineal y univariada, no ve interacciones (por ejemplo `lat` y `lon` juntas), se calcula mal con faltantes (`log_precio_titulo` falta en el 83 %) y no detecta redundancia.

**Si se adopta un N reducido:** actualizar las secciones siguientes que usan `GRUPOS_MODELO` / `columnas_de` (umbral en la 24, test en la 25, interpretación en la 26 y modelo final en la 27), porque `PreparadorCasas` hoy selecciona por grupos y no por variables sueltas.

## 3. Análisis de sobreajuste (_overfitting_)

**Dónde:** una subsección nueva **23.1 "¿El modelo sobreajusta?"**, al final de la sección 23 ("Comparación final y combinación de modelos"), una vez elegido el ensamble y **antes** del umbral (24) y del test (25). Usa solo el entrenamiento (las `particiones_cv`), así que no toca el test.

**Qué hay hoy y qué falta:**

- La 21.1 (semillas) mide el sobreajuste **a la validación**: el optimismo de quedarse con la mejor de 15 configuraciones (≈ −900).
- La 25 compara validación cruzada contra test (139,0k contra 145,2k): la validación no fue optimista.
- Falta el diagnóstico clásico: **rendimiento en entrenamiento contra validación** del modelo.

**Qué hacer:**

1. **Entrenamiento contra validación por partición.** Para el _gradient boosting_, el _random forest_ y el ensamble (con sus variables elegidas), entrenar en los 4 folds y calcular AUC y ganancia (escala del test, umbral 1/3) **en esos mismos 4 folds** y en el fold de validación. Mostrar una tabla con las dos columnas y la brecha, promediada sobre las 5 particiones. Las variables de `X_entrenamiento` ya se calculan _out-of-fold_ dentro de cada partición (sección 16.1), así que la comparación es justa. La ganancia en entrenamiento hay que llevarla a la misma escala (dividir por la cantidad de avisos o escalar al tamaño del test) para que sea comparable.
2. **Gradient boosting: ganancia según la cantidad de árboles.** Con `staged_predict_proba`, graficar la ganancia (y/o el AUC o la _log loss_) en entrenamiento y en validación a medida que se agregan árboles. Como se usa `early_stopping=False`, esto muestra si la cantidad de árboles elegida ya pasó el punto óptimo de validación (si la curva de validación baja al final, hay sobreajuste por exceso de árboles).
3. **Random forest: aclarar cómo leer su brecha.** Con hojas de 1 aviso va a dar casi perfecto en entrenamiento (AUC ≈ 1): es esperable y **no** indica sobreajuste, porque el promedio de árboles independientes compensa. Lo que importa es la validación; la búsqueda de hiperparámetros ya mostró que hojas más grandes empeoran la validación. Opcional: informar `oob_score=True` como medida interna.
4. **Conclusión que junte las tres comparaciones:** entrenamiento vs. validación cruzada (sobreajuste del modelo), una semilla vs. varias (sobreajuste de la selección, 21.1) y validación cruzada vs. test (25).

**Complemento opcional:** en la 27.1 (curva de aprendizaje) agregar también la curva de **entrenamiento**, para tener la versión clásica con las dos curvas: la brecha entre ellas indica si más datos van a seguir ayudando.

**Cuidados:** es un diagnóstico; si mostrara un sobreajuste fuerte (por ejemplo, que la validación del _gradient boosting_ cae con los últimos árboles), la corrección (menos árboles, más regularización) corresponde a la sección de hiperparámetros, no a esta.

## 4. Notas sobre el enfoque (solo referencia)

> **Nota:** esto queda solo como referencia personal. **No agregar nada de esta sección al notebook ni al informe final.**

- Explicar por qué no se usa `GridSearchCV`: la preparación de variables se calcula una vez por fold, el umbral se elige sobre las probabilidades _out-of-fold_ juntas y los grupos de variables también se comparan.
- Aclarar que la búsqueda es **secuencial** (algoritmo y variables → hiperparámetros → combinación → umbral) y no conjunta, y que el mejor umbral de cada combinación quedó siempre entre 0,30 y 0,35.
