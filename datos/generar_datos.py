
"""
CART Learning Lab
Asignatura: Base de Conocimiento
Grupo 1 - Aprendizaje supervisado
Responsable: Andrea Gabriela Astudillo Dávalos

Módulo de carga, generación, preparación y
visualización de conjuntos de datos.
"""

# ==========================================================
# 1. IMPORTACIÓN DE LIBRERÍAS
# ==========================================================

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris, make_moons
from sklearn.model_selection import train_test_split


# ==========================================================
# 2. CONFIGURACIÓN GENERAL
# ==========================================================

# Obtener automáticamente la carpeta principal del proyecto.
RAIZ = Path(__file__).resolve().parents[1]

DIR_DATOS = RAIZ / "datos"
DIR_GRAFICAS = RAIZ / "resultados" / "graficas"
DIR_TABLAS = RAIZ / "resultados" / "tablas"

# Semilla para garantizar la reproducibilidad.
SEMILLA = 42


# ==========================================================
# 3. CARGA DEL DATASET IRIS
# ==========================================================

def cargar_iris():
    """
    Carga el conjunto de datos Iris.

    Retorna:
        X: matriz de características.
        y: vector de etiquetas.
        caracteristicas: nombres de las variables.
        clases: nombres de las clases.
    """

    iris = load_iris()

    return (
        iris.data,
        iris.target,
        list(iris.feature_names),
        list(iris.target_names)
    )


# ==========================================================
# 4. GENERACIÓN DEL DATASET MAKE MOONS
# ==========================================================

def generar_lunas(
    n_samples=300,
    noise=0.20,
    random_state=SEMILLA
):
    """
    Genera datos sintéticos con forma de dos medias lunas.

    Parámetros:
        n_samples: número de observaciones.
        noise: desviación estándar del ruido gaussiano
               añadido a las características.
        random_state: semilla aleatoria.
    """

    X, y = make_moons(
        n_samples=n_samples,
        noise=noise,
        random_state=random_state
    )

    return X, y, ["X1", "X2"], ["Clase 0", "Clase 1"]


# ==========================================================
# 5. DIVISIÓN DE LOS DATOS
# ==========================================================

def dividir_datos(X, y, random_state=SEMILLA):
    """
    Divide los datos en entrenamiento (80 %)
    y prueba (20 %).

    La estratificación conserva las proporciones
    de las clases en ambos subconjuntos.
    """

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=random_state,
        stratify=y
    )


# ==========================================================
# 6. EXPORTACIÓN DE LOS DATASETS
# ==========================================================

def guardar_dataset(nombre, X, y, caracteristicas):
    """
    Guarda las características y etiquetas
    en un archivo CSV.
    """

    tabla = pd.DataFrame(X, columns=caracteristicas)

    tabla["clase"] = y

    tabla.to_csv(
        DIR_DATOS / f"{nombre}.csv",
        index=False
    )


# ==========================================================
# 7. VISUALIZACIÓN DE LOS DATOS
# ==========================================================

def graficar_datos(
    nombre,
    X,
    y,
    caracteristicas,
    clases,
    columnas=(0, 1)
):
    """
    Genera un gráfico de dispersión de dos características.

    Cada clase se representa con un color diferente.
    Las gráficas se exportan en PDF vectorial y PNG.
    """

    i, j = columnas

    fig, ax = plt.subplots(figsize=(7, 5))

    # Representar las observaciones de cada clase.
    for clase in np.unique(y):

        mascara = y == clase

        ax.scatter(
            X[mascara, i],
            X[mascara, j],
            label=clases[int(clase)],
            s=32,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.4
        )

    ax.set(
        xlabel=caracteristicas[i],
        ylabel=caracteristicas[j],
        title=f"Distribución de clases: {nombre}"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    # Formato vectorial para el informe LaTeX.
    fig.savefig(
        DIR_GRAFICAS / f"datos_{nombre}.pdf",
        bbox_inches="tight"
    )

    # Imagen de alta resolución para la presentación.
    fig.savefig(
        DIR_GRAFICAS / f"datos_{nombre}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# 8. PROGRAMA PRINCIPAL
# ==========================================================

def main():

    # Garantizar que existan los directorios de salida.
    for carpeta in (DIR_DATOS, DIR_GRAFICAS, DIR_TABLAS):
        carpeta.mkdir(parents=True, exist_ok=True)

    resumen = []
    distribucion = []

    # Datasets y características que se visualizarán.
    conjuntos = [
        ("iris", cargar_iris(), (2, 3)),
        ("make_moons", generar_lunas(), (0, 1))
    ]

    for nombre, datos, columnas in conjuntos:

        X, y, caracteristicas, clases = datos

        # Separación de entrenamiento y prueba.
        X_train, X_test, y_train, y_test = dividir_datos(X, y)

        # Guardar el conjunto de datos completo.
        guardar_dataset(nombre, X, y, caracteristicas)

        # Generar visualizaciones.
        graficar_datos(
            nombre,
            X,
            y,
            caracteristicas,
            clases,
            columnas
        )

        # Registrar información general del dataset.
        resumen.append({
            "dataset": nombre,
            "muestras": len(y),
            "caracteristicas": X.shape[1],
            "clases": len(np.unique(y)),
            "entrenamiento": len(y_train),
            "prueba": len(y_test),
            "semilla": SEMILLA
        })

        # Registrar la distribución de cada clase.
        for clase in np.unique(y):

            distribucion.append({
                "dataset": nombre,
                "clase": clases[int(clase)],
                "total": int(np.sum(y == clase)),
                "entrenamiento": int(np.sum(y_train == clase)),
                "prueba": int(np.sum(y_test == clase))
            })

    # Exportar tabla resumen.
    tabla = pd.DataFrame(resumen)

    tabla.to_csv(
        DIR_TABLAS / "resumen_datasets.csv",
        index=False
    )

    # Exportar distribución de clases.
    pd.DataFrame(distribucion).to_csv(
        DIR_TABLAS / "distribucion_clases.csv",
        index=False
    )

    # Mostrar resultados en la terminal.
    print(tabla.to_string(index=False))

    print("\nDatos, tablas y graficas generados correctamente.")


# ==========================================================
# 9. PUNTO DE ENTRADA
# ==========================================================

if __name__ == "__main__":
    main()
