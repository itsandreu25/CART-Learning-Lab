# CART Learning Lab — Manual del simulador

## Instalación y ejecución (Windows)
Desde la raíz del proyecto y con el entorno virtual de Python 3.11 activo:

```powershell
python -m pip check
python -m streamlit run simulador/app.py
```

Abre la dirección Local URL que muestra la terminal (habitualmente http://localhost:8501). Detén el servidor con Ctrl+C. No se necesitan credenciales ni conexión externa para usar los datasets una vez instaladas las dependencias.

## Módulos
1. Exploración: selecciona Make Moons o Iris, semilla, ruido y observa las distribuciones. El ruido de etiquetas se aplica solo a entrenamiento.
2. Matemático: ajusta frecuencias de clases, calcula Gini y entropía mediante el modelo propio y selecciona un umbral del ejemplo provisional.
3. Entrenamiento: cambia un hiperparámetro, usa el selector de nivel y examina nodos y frontera. El nivel 0 es la raíz; los niveles son truncamientos del mismo árbol, no reentrenamientos.
4. Experimental: consulta los CSV de la fase 7 con barras de media ± desviación estándar; compara dos configuraciones en vivo con la misma partición. Son demostraciones, no sustituyen los resultados de cinco semillas.
5. Predicción: introduce X1 y X2, revisa las probabilidades y sigue el camino resaltado. Exporta reglas.
6. Verificación: consulta el reporte guardado de pruebas, el ejemplo provisional, parámetros y tiempos. Para actualizarlo, ejecuta `python -m experimentos.verificar_modelo` fuera de la aplicación.

## Decisiones y límites
- Se usa únicamente `ArbolDecisionPropio` para entrenar y predecir; scikit-learn solo se usa para datos y métricas.
- En demostraciones interactivas Iris utiliza dos variables seleccionadas, a diferencia de los experimentos oficiales con cuatro. Así la frontera es la del modelo realmente entrenado y no una proyección engañosa.
- Los mapas de color se calculan mediante predicciones sobre una cuadrícula; las líneas discontinuas representan los umbrales exactos. Los círculos representan entrenamiento (con etiquetas usadas al entrenar), las cruces prueba.
- La aplicación admite como máximo profundidad 8 en los controles principales para conservar legibilidad. La comparación de mínimos por hoja permite profundidad sin límite. Se recomienda reducir el nivel si hay muchas hojas.
- Las probabilidades son proporciones empíricas en las hojas, no garantías. La importancia de variables no demuestra causalidad.
- El historial de niveles representa el árbol final truncado; no es un orden temporal de las llamadas recursivas.
- El conteo P=2I+L(K-1) es una convención, no un conteo universal.
- El ejemplo definitivo del integrante 3 está pendiente de contrastar.

## Guion de demostración
1. Make Moons, 300 muestras, ruido 0.20, semilla 42. Abre módulo 2: muestra Gini 4/9, entropía 0.918296 y división X1 <= 3.5.
2. Módulo 3: Gini, profundidad 3, mínimo para dividir 2, mínimo por hoja 1. Cambia nivel 0, 1, 2, final. Explica cómo aparecen nuevas regiones.
3. Módulo 4: compara profundidad A=2 y B=5 sin cambiar los datos. Predice antes de ejecutar qué podría ocurrir con la complejidad y la generalización; contrasta con resultados guardados.
4. Módulo 5: consulta una observación, justifica las ramas y explica las probabilidades.
5. Módulo 6: muestra las pruebas y la convención de parámetros. No confundas el reporte guardado con una ejecución actual.

## Capturas para CoCalc
Captura los módulos 2, 3 y 5 con datos y configuración visibles, y una imagen del módulo 4. Guarda las capturas como PNG en la carpeta de figuras de tu informe. No presentes como resultados oficiales las métricas de las demostraciones de una sola semilla.
