# Entrega de resultados — fase 8

Desde la raíz del proyecto, ejecutar `python -m experimentos.organizar_resultados`.
El programa no entrena de nuevo ni modifica los archivos originales. Si encuentra una discrepancia, se detiene. Si ya existía un paquete de una ejecución anterior, no compartirlo hasta que la auditoría nueva indique éxito.

## Distribución
- Integrante 2: `documentacion/protocolo_experimental.md`, `resultados/tablas/configuracion_experimentos.json`, resumen y distribución de datasets ya generados en fase 4.
- Integrante 3: `resultados/verificacion/` (reporte, resumen, ejemplo provisional y tiempos). Contrastar con el ejemplo manual definitivo.
- Integrante 5: CSV individuales y resumidos, figuras de los cinco experimentos, resumen descriptivo generado. Redactar análisis, no copiar solo la tabla.
- Integrantes 1 y 4: hallazgos confirmados por el integrante 5, limitaciones y conclusiones.

## Criterios de interpretación
1. Profundidad: comparar entrenamiento y prueba, brecha, complejidad y dispersión entre semillas. No afirmar sobreajuste solo porque crece el árbol.
2. Gini y entropía: comparar dentro de cada dataset; no comparar magnitudes de impureza entre criterios como si tuvieran la misma escala.
3. Ruido de etiquetas: distinguir accuracy sobre etiquetas originales y sobre etiquetas alteradas; prueba intacta.
4. Tamaño mínimo de hojas: relacionar restricciones, complejidad y rendimiento.
5. Estabilidad: distinguir desacuerdo de predicciones, cambio de raíz y distancia de reglas internas. Una exactitud semejante no implica reglas iguales.

Las cinco particiones son comparaciones descriptivas emparejadas por semilla. No son cinco muestras independientes de una población ni prueba estadística de superioridad. No elegir hiperparámetros usando estos resultados y luego presentar las mismas particiones como evaluación externa independiente.

La auditoría revisa consistencia de archivos; no reemplaza la ejecución de las pruebas ni la revisión del código. El ejemplo de seis observaciones sigue siendo provisional.
