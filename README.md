# CART Learning Lab

**Aprendizaje supervisado: fundamento matemático e implementación desde cero del árbol de decisión CART**

Escuela Superior Politécnica de Chimborazo (ESPOCH)

Carrera de Software

Base de Conocimiento

Grupo 1 

Septiembre 2026 – Febrero 2027

## Descripción

El proyecto estudia cómo un árbol de decisión aprende reglas a partir de observaciones etiquetadas. Se implementó un clasificador binario en sus divisiones, capaz de trabajar con dos o más clases, utilizando los criterios de impureza de Gini y entropía. El modelo busca umbrales entre valores consecutivos, selecciona la división con mayor reducción de impureza y construye el árbol de forma recursiva.

La clase `ArbolDecisionPropio` incluye `fit`, `predict` y `predict_proba`, criterios de prepoda, estadísticas estructurales, historial de divisiones y representaciones por niveles. No utiliza un clasificador de scikit-learn. Esta biblioteca se emplea fuera del modelo para obtener datos, dividirlos y calcular métricas.

El trabajo se organiza con CRISP-ML(Q), adaptada a un estudio experimental. El simulador permite consultar los cálculos, modificar hiperparámetros, observar las regiones de clasificación y seguir la ruta de una predicción.

## Integrantes

| Integrante | Aporte asignado |
|---|---|
| Anthony Fabricio Miranda Sinaluisa | Resumen, introducción, descripción y usos del modelo, anexo. |
| Carlos David Basantes Valdiviezo | Fundamento de impureza y metodología. |
| Juan Carlos López Cepeda | Fundamento de CART, ejemplo manual y verificación. |
| Anahí Micaela Quispillo Heredia | Generalización, conclusiones, limitaciones y revisión final. |
| Alejandro Sebastián Salazar Mantilla | Probabilidades, parámetros, análisis experimental y discusión. |
| Andrea Gabriela Astudillo Dávalos | Desarrollo práctico, pruebas, experimentos, notebooks y simulador; documentación de implementación e interfaz. |

La relación anterior corresponde a la distribución de apartados acordada. Los aportes finales se documentan en el anexo y en el historial Git de cada integrante.

## Instalación

Se utilizó Python 3.11.0 en Windows. Se recomienda Python 3.11 y un entorno virtual nuevo. Descarga o clona este repositorio y abre una terminal en su carpeta raíz. En la página del repositorio, el botón **Code** permite copiar la URL de clonación.

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Para los comandos siguientes puedes activar el entorno con `.\.venv\Scripts\Activate.ps1` o sustituir `python` por `.\.venv\Scripts\python.exe` si PowerShell impide activar scripts.

**Linux o macOS (con Python 3.11 instalado)**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Se necesita conexión para instalar dependencias si no están disponibles localmente. Una vez instaladas, Iris y Make Moons no requieren descargar datos adicionales. Las versiones de las dependencias se especifican en `requirements.txt` y las usadas en los experimentos se registran en el archivo de configuración de resultados.

## Ejecución

Ejecutar desde la raíz del repositorio con el entorno virtual activo.

### Simulador interactivo

```bash
python -m streamlit run simulador/app.py
```

Abrir la dirección local que indica la terminal (normalmente http://localhost:8501). El servidor se detiene con `Ctrl+C`.

| Módulo | Funcionalidad |
|---|---|
| Exploración de datos | Distribuciones, particiones y ruido. |
| Laboratorio matemático | Gini, entropía y divisiones candidatas. |
| Entrenamiento interactivo | Árbol, frontera de decisión y métricas por nivel. |
| Laboratorio experimental | Resultados guardados y comparación de configuraciones en vivo. |
| Predicción explicable | Probabilidades, reglas y recorrido hasta una hoja. |
| Verificación | Reportes guardados, parámetros y tiempos. |

En Iris, el simulador entrena con dos características seleccionadas para mostrar una frontera bidimensional; los experimentos oficiales usan las cuatro variables. Los niveles visibles representan truncamientos del mismo árbol entrenado, no nuevos entrenamientos.

### Pruebas y verificación

```bash
python -m unittest discover -s tests -v
python -m experimentos.verificar_modelo
```
El segundo comando genera los reportes en `resultados/verificacion/`.
La verificación final, realizada el 15 de diciembre de 2026,
registró 74 pruebas automatizadas sin fallos, errores ni
omisiones. Estas incluyen las pruebas de la implementación
original y las incorporadas por los integrantes 2 y 3.

El ejemplo matemático definitivo del informe se contrastó
mediante `tests/test_ejemplo_definitivo.py`, verificando las
divisiones candidatas, las ganancias de impureza, la estructura
del árbol, los parámetros aprendidos y las predicciones.

Las 16 comparaciones del ejemplo provisional se mantienen
como evidencia adicional de las pruebas realizadas durante
el desarrollo del modelo.

### Experimentos reproducibles

```bash
python -m datos.generar_datos
python -m experimentos.experimentos_cart
python -m experimentos.organizar_resultados
```

Los experimentos regeneran las tablas y gráficas; los tiempos pueden variar entre equipos. La auditoría organiza las evidencias de entrega. El archivo `documentacion/protocolo_experimental.md` describe los controles y las métricas.

### Notebooks

Abrir `notebooks/demo.ipynb` o `notebooks/experimentos.ipynb` en VS Code con la extensión Jupyter, seleccionar el intérprete de `.venv` y ejecutar las celdas en orden. También se pueden abrir con Jupyter si está instalado en el entorno. La demostración registró 1,30 s desde la primera celda en una ejecución local; este tiempo no incluye necesariamente el arranque del kernel ni es una garantía para otros equipos.

## Diseño experimental y resultados

Se trabajó con Iris (150 observaciones, cuatro características) y Make Moons (300 observaciones, dos características y ruido 0,20). Se utilizaron particiones estratificadas de 80 % para entrenamiento y 20 % para prueba, con semillas 42, 123, 202, 340 y 999. La generación del dataset sintético mantiene la semilla 42.

| Experimento | Variable analizada | Registros |
|---|---|---:|
| Profundidad | `max_depth` | 45 |
| Gini y entropía | `criterion` | 20 |
| Ruido en etiquetas | 0 %, 10 % y 20 % | 15 |
| Tamaño mínimo de hoja | `min_samples_leaf` | 30 |
| Estabilidad | 0 %, 1 %, 5 % y 10 % de posiciones sustituidas | 20 |
| **Total** | **26 configuraciones, cinco semillas** | **130** |

En los resultados iniciales, la exactitud media de prueba de Make Moons alcanzó 93,00 % desde la profundidad 8 (DE 4,47 puntos porcentuales). Con un mínimo de cinco muestras por hoja se observó 94,33 % (DE 4,01 pp). Al alterar el 20 % de las etiquetas de entrenamiento, la exactitud media pasó de 92,00 % a 81,67 %. Son comparaciones descriptivas de las configuraciones evaluadas, no pruebas de significación estadística ni selección definitiva de hiperparámetros.

Los resultados individuales y agregados están en `resultados/tablas/`; las figuras, en `resultados/graficas/`. Consultar [el resumen para el equipo](resultados/entrega/resumen_para_equipo.md) y [el protocolo](documentacion/protocolo_experimental.md).

## Organización del repositorio

```text
src/modelo_propio.py          # implementación desde cero
datos/                       # datos y generación reproducible
tests/                       # pruebas del modelo
experimentos/                # demostraciones, experimentos y auditoría
notebooks/                   # demo.ipynb y experimentos.ipynb
simulador/                   # interfaz, módulos y estilos
resultados/                  # CSV, JSON y figuras
documentacion/               # protocolo, guías e informe grupal
presentacion/                # diapositivas de defensa
requirements.txt             # dependencias con versiones
```

## Alcance y limitaciones

La implementación está orientada a clasificación con características numéricas finitas. Utiliza búsqueda voraz y prepoda, no pospoda. Descarta divisiones sin mejora positiva inmediata, por lo que no puede resolver algunos patrones como XOR puro. Las probabilidades son frecuencias empíricas en las hojas y no están calibradas. El conteo `P = 2I + L(K-1)` es una convención explícita del proyecto para elementos de decisión y grados de libertad de las probabilidades, no una fórmula universal de CART. La importancia de características no implica causalidad.

## Documentación y colaboración

- [Manual del simulador](documentacion/manual_simulador.md)
- [Guía de demostración](documentacion/guia_demo_defensa.md)
