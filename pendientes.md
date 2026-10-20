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

**Dónde:** una sección nueva **después de la 22 o la 23** (por ejemplo, "23 bis. Selección de variables"), con el *gradient boosting* ajustado ya elegido. La sección 21 se deja como está (grupos), porque responde otra pregunta (qué aporta cada fuente de información, hipótesis H1–H6) y en ese punto todavía no hay modelo elegido con el cual calcular importancias.

**Qué hacer:**
1. **Ranking dentro de la validación cruzada (no en el test):** en cada una de las 5 particiones, entrenar el modelo elegido con los 4 folds de entrenamiento y calcular la importancia por permutación medida en **ganancia** sobre el fold de validación. Promediar los 5 rankings.
2. **Probar distintos N:** para N = 5, 7, 10, 15, 20, 37 y 78, reentrenar con las N mejores variables y medir la ganancia *out-of-fold* (con `predecir_oof` / `resumir`).
3. **Elegir** el N más chico cuya ganancia no baje más que el ruido entre particiones (≈ US$ 1.000–2.000). Si ninguno iguala al modelo completo, quedarse con las 78.
4. Opcional (más robusto): eliminación hacia atrás, sacando la menos importante, reentrenando y recalculando el ranking en cada paso.

**Cuidados:**
- **No** usar el ranking de la sección 26: está calculado sobre el test y elegir variables con él sería una fuga.
- La importancia por permutación subestima variables redundantes (si se desordena una, el modelo usa la otra) y no es aditiva: siempre hay que **reentrenar** con las N elegidas, no deducir el resultado del ranking.
- Si el ranking y la evaluación usan los mismos folds, la estimación queda levemente optimista; lo estricto es validación cruzada anidada. Si se hace la versión simple, aclararlo como limitación.
- No ordenar por correlación con el target: es lineal y univariada, no ve interacciones (por ejemplo `lat` y `lon` juntas), se calcula mal con faltantes (`log_precio_titulo` falta en el 83 %) y no detecta redundancia.

**Qué se espera:** que con unas 20 variables se gane prácticamente lo mismo. Sirve como argumento de simplicidad e interpretación, pero probablemente no mejore la ganancia: el modelo ya está regularizado, no muestra sobreajuste (test 145.300 vs. 139.000 *out-of-fold*) y hay unos 42.500 avisos para 78 variables.

**Si se adopta un N reducido:** actualizar las secciones siguientes que usan `GRUPOS_MODELO` / `columnas_de` (umbral en la 24, test en la 25, interpretación en la 26 y modelo final en la 27), porque `PreparadorCasas` hoy selecciona por grupos y no por variables sueltas.

## 3. Notas sobre el enfoque (solo referencia)

> **Nota:** esto queda solo como referencia personal. **No agregar nada de esta sección al notebook ni al informe final.**

- Explicar por qué no se usa `GridSearchCV`: la preparación de variables se calcula una vez por fold, el umbral se elige sobre las probabilidades *out-of-fold* juntas y los grupos de variables también se comparan.
- Aclarar que la búsqueda es **secuencial** (algoritmo y variables → hiperparámetros → combinación → umbral) y no conjunta, y que el mejor umbral de cada combinación quedó siempre entre 0,30 y 0,35.
