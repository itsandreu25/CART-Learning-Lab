# Guía de demostración técnica | CART Learning Lab

## Inicio
Desde la raíz del repositorio y con `.venv` activo:

```powershell
python -m jupyterlab
```

También se puede abrir `notebooks/demo.ipynb` directamente en VS Code y seleccionar `.venv\Scripts\python.exe` (Python 3.11). Ejecutar **Restart Kernel and Run All** y guardar el cuaderno con sus salidas. El cronómetro de la última celda mide desde la primera celda, no el arranque del kernel ni la carga del navegador. Para comprobar el requisito de 120 segundos, ejecutar sin pausas y verificar también el tiempo real de apertura y demostración en el portátil de defensa.

## Recorrido sugerido

| Sección | Qué explicar | Qué mostrar |
|---|---|---|
| 1–2 | Gini, entropía, umbrales, criterio voraz | Tabla de candidatos, ganancia, árbol de seis puntos |
| 3 | Clasificación supervisada, separación de datos | Matriz de confusión e importancia en Iris |
| 4–5 | Hiperparámetros y criterios de parada | Frontera y árbol por niveles en Make Moons |
| 6 | Recorrido y probabilidades | Ruta de una observación nueva |
| 7–8 | Generalización y rigor experimental | Comparación rápida y evidencias oficiales |

El notebook es un respaldo para la demostración, no un guion que deba leerse completo durante la exposición. Mantener el simulador preparado en otra pestaña.

## Cambios que puede pedir el docente

| Cambio (sección 4 salvo indicación) | Predicción justificada antes de ejecutar | Qué verificar |
|---|---|---|
| `PROFUNDIDAD = 1` | Como máximo una división; puede aumentar el subajuste | Nodos, hojas, accuracy |
| `PROFUNDIDAD = 0` | Una hoja; todas las predicciones corresponden a la mayoría global | Profundidad y probabilidades |
| `PROFUNDIDAD = 8` | Puede aumentar la complejidad y el ajuste de entrenamiento; no garantiza mejora en prueba | Brecha y nodos |
| `CRITERIO = "entropy"` | Cambia la función de impureza y pueden cambiar los umbrales | Árbol, métricas |
| `MIN_HOJA = 5` | Cada nuevo hijo requiere al menos cinco muestras; se restringen las divisiones | Hojas, estructura |
| `MIN_SPLIT = 30` | Nodos con menos de treinta muestras no pueden dividirse | Profundidad y nodos |
| `RUIDO_Y = 20` | Se invierten 48 etiquetas de entrenamiento; puede reducir el rendimiento en prueba | Cantidad alterada y métricas |
| `RUIDO_X = 0.40` | Mayor dispersión de características; puede dificultar la separación | Frontera y accuracy |
| `NIVEL_DESEADO = 0` (sección 5) | Solo se usa la raíz del árbol ya entrenado | Frontera de una clase |
| `PUNTO = [-0.5, 0.7]` (sección 6) | Seguir las condiciones visibles antes de predecir | Ruta, hoja, clase |

Modificar una variable por vez, ejecutar su celda y las siguientes que dependen de ella, y restaurar el valor inicial antes de probar otra modificación. No presentar una tendencia como certeza si los datos no la respaldan. Cambiar el ruido de características altera el dataset; cambiar el ruido de etiquetas mantiene X y las etiquetas de prueba intactas.

## Preguntas de dominio de código
- `fit` codifica clases, construye el árbol y calcula estadísticas; `predict` recorre las hojas y decodifica etiquetas.
- `predict_proba` devuelve frecuencias de clases de la hoja en el orden de `classes_`.
- `_candidate_splits` examina puntos medios de valores únicos consecutivos; `_best_split` escoge una ganancia positiva máxima con tolerancia.
- `_grow_tree` aplica las restricciones y construye los dos hijos recursivamente.
- `historial_` registra las divisiones; `historial_niveles_` contiene vistas por profundidad del árbol final.
- El conteo `2I + L(K-1)` es una convención del proyecto, no una cantidad universal de parámetros de CART.
- La búsqueda voraz y el rechazo de ganancia nula limitan el aprendizaje de XOR puro.
- La semilla se utiliza al generar y dividir los datos. El desempate del modelo es determinista.
- Las curvas de una semilla del notebook no sustituyen las medias y desviaciones estándar de los experimentos oficiales.

## Control final
- [ ] Ejecutar el notebook completo sin errores y verificar su tiempo.
- [ ] Guardar las salidas de la configuración inicial.
- [ ] Ensayar cambios de hiperparámetros y explicar sus consecuencias antes de ejecutarlos.
- [ ] Incorporar y contrastar el ejemplo definitivo del integrante 3 si difiere del provisional.
- [ ] Verificar funcionamiento del simulador sin Internet.
- [ ] Cada integrante practica con su propia copia del repositorio y sus aportes reales.
