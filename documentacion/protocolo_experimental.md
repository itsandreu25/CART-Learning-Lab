# CART Learning Lab — Protocolo experimental (C5)

## Ejecución
Desde la raíz, con `.venv` activado:

```powershell
python -m experimentos.experimentos_cart
```

También se puede ejecutar cada estudio individualmente con `python -m experimentos.01_profundidad`, `02_gini_entropia`, `03_ruido_etiquetas`, `04_min_samples_leaf` y `05_estabilidad` (cada nombre precedido por `experimentos.`). Los archivos consolidados se regeneran únicamente con el comando general. El notebook `notebooks/experimentos.ipynb` usa las mismas funciones; no contiene una segunda implementación del modelo.

## Diseño
- Iris: 150 observaciones, 4 características; Make Moons: 300 observaciones, 2 características, ruido gaussiano de las características = 0.20, semilla de generación fija = 42.
- Semillas de partición y de perturbación: 42, 123, 202, 340 y 999. División estratificada 80/20. Mismos datos y particiones para todas las configuraciones comparadas dentro de cada semilla; no se modifican las etiquetas de prueba. En el modelo actual el desempate es determinista, por lo que `random_state` no introduce aleatoriedad en el árbol.
- Todos los árboles usan `min_samples_split=2`. Salvo el experimento 4, `min_samples_leaf=1`; salvo los experimentos 1 y 4, `max_depth=5`; salvo el experimento 2, criterio Gini.
- Se reportan media y desviación estándar muestral (ddof=1) de cinco repeticiones, no intervalos de confianza. Las particiones de un mismo dataset pueden solaparse; no se consideran muestras independientes para una prueba de significación. No se elige un modelo final por su rendimiento de prueba: es un estudio descriptivo. Una selección final de hiperparámetros exigiría validación separada y una prueba reservada.

| Nº | Pregunta | Hipótesis de trabajo (no resultado anticipado) | Variable independiente | Dataset | Filas |
|---|---|---|---|---|---:|
| 1 | ¿Cómo cambia la generalización con la profundidad? | Mayor profundidad puede reducir el sesgo e incrementar el sobreajuste, aunque no necesariamente cae la exactitud de prueba. | max_depth: 1,2,3,4,5,8,10,15,None | Make Moons | 45 |
| 2 | ¿Qué diferencias aparecen entre criterios? | Ambos criterios podrían rendir de forma similar, con diferencias en reglas y complejidad. | criterion: gini, entropy | Iris y Make Moons, analizados por separado | 20 |
| 3 | ¿Qué efecto tiene el ruido en las etiquetas? | El rendimiento en prueba puede disminuir con mayor ruido. | 0,10,20 % de etiquetas de entrenamiento invertidas | Make Moons | 15 |
| 4 | ¿Cómo afecta el tamaño mínimo de hoja? | Un mínimo moderado podría mejorar generalización; uno excesivo podría causar subajuste. | min_samples_leaf: 1,2,5,10,15,20; profundidad sin límite | Make Moons | 30 |
| 5 | ¿Cómo responde el árbol a perturbaciones pequeñas de entrenamiento? | Algunas reglas y predicciones pueden cambiar, aun con exactitud similar. | 0,1,5,10 % de posiciones sustituidas | Make Moons | 20 |

## Precisiones sobre ruido y estabilidad
En el experimento 3 se invierte la etiqueta binaria de 24 o 48 muestras de entrenamiento, seleccionadas sin reemplazo. Las selecciones son anidadas para cada semilla: las 24 muestras alteradas al 10 % están incluidas en las 48 del 20 %. El conjunto de prueba no cambia. Se reporta `accuracy_train` frente a etiquetas originales y `accuracy_train_etiquetas_alteradas` frente a las etiquetas efectivamente usadas para entrenar.

En el experimento 5 se sustituyen posiciones del entrenamiento por copias de otras observaciones del mismo conjunto (remuestreo con reemplazo), manteniendo su tamaño. No se incorporan muestras de prueba. Se usa una referencia por semilla y las perturbaciones son anidadas. Al redondear, 1 % de 240 equivale a 2 posiciones (0,8333 %); se registra el porcentaje real. El desacuerdo es la proporción de predicciones diferentes en el mismo test. El cambio de raíz es 0/1 según variable y umbral; su media es una frecuencia descriptiva. La distancia de reglas internas es la fracción de rutas de la unión con regla distinta o ausente (tolerancia de umbral de 1e-12). No mide igualdad funcional del árbol. `accuracy_train` se calcula sobre el conjunto original; `accuracy_train_perturbado` sobre el usado para entrenar.

## Lectura de resultados
- `expXX_*_individual.csv`: una fila por configuración y semilla, 130 filas en conjunto.
- `expXX_*_resumen.csv`: una fila por configuración/dataset, 26 filas en conjunto. Columnas `_media` y `_de`.
- `resultados_individuales.csv` y `resultados_resumen.csv`: consolidación de todos los estudios. Las columnas no aplicables aparecen vacías, no equivalen a cero.
- `configuracion_experimentos.json`: configuración, versiones y número de filas.
- Gráficas PDF vectoriales y PNG a 300 dpi: media ± DE, exactitud y complejidad, además de desacuerdo estructural y predictivo en el experimento 5. Los valores de exactitud en CSV están entre 0 y 1; las gráficas los multiplican por 100.
- Tiempos en milisegundos: incluyen solamente `fit()` (incluidas las estadísticas del árbol), no la carga ni las gráficas. Dependen del equipo y no se usan para afirmar superioridad general.

El análisis debe distinguir observaciones de hipótesis, comentar la dispersión y evitar afirmar causalidad o generalización universal. El conteo de parámetros sigue la convención del proyecto, no una fórmula universal de CART.
