
"""
Primera demostración del entrenamiento
del algoritmo CART desde cero.

Dataset: Iris.
"""

import pandas as pd

from datos.generar_datos import (
    cargar_iris,
    dividir_datos
)

from src.modelo_propio import ArbolDecisionPropio


def main():

    # ======================================================
    # 1. CARGAR LOS DATOS
    # ======================================================

    X, y, caracteristicas, clases = cargar_iris()

    X_train, X_test, y_train, y_test = dividir_datos(
        X,
        y,
        random_state=42
    )

    # ======================================================
    # 2. CONFIGURAR EL MODELO
    # ======================================================

    modelo = ArbolDecisionPropio(
        criterion="gini",
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )

    # ======================================================
    # 3. ENTRENAR EL MODELO
    # ======================================================

    modelo.fit(X_train, y_train)

    # ======================================================
    # 4. INFORMACIÓN DEL NODO RAÍZ
    # ======================================================

    raiz = modelo.tree_

    print("\n=== ENTRENAMIENTO CART ===\n")

    print("Dataset: Iris")
    print("Muestras de entrenamiento:", len(y_train))
    print("Muestras de prueba:", len(y_test))
    print("Caracteristicas:", modelo.n_features_in_)
    print("Clases:", clases)

    print("\n=== INFORMACION DE LA RAIZ ===\n")

    print("Muestras:", raiz.n_muestras)
    print("Impureza:", round(raiz.impureza, 6))

    if not raiz.es_hoja:

        print(
            "Caracteristica:",
            caracteristicas[raiz.variable]
        )

        print("Umbral:", raiz.umbral)

        print(
            "Reduccion de impureza:",
            round(raiz.ganancia, 6)
        )

    print(
        "Clase mayoritaria:",
        clases[raiz.prediccion]
    )

    print(
        "Probabilidades:",
        raiz.probabilidades
    )

    # ======================================================
    # 5. HISTORIAL DE DIVISIONES
    # ======================================================

    print("\n=== HISTORIAL DEL ENTRENAMIENTO ===\n")

    historial = pd.DataFrame(
        modelo.historial_
    )

    if not historial.empty:

        historial["caracteristica"] = historial[
            "variable"
        ].map(
            dict(enumerate(caracteristicas))
        )

        columnas = [
            "ruta",
            "profundidad",
            "n_muestras",
            "caracteristica",
            "umbral",
            "ganancia"
        ]

        print(
            historial[columnas].to_string(
                index=False
            )
        )

    else:

        print("No se realizaron divisiones.")

    print("\nEntrenamiento completado correctamente.")


if __name__ == "__main__":
    main()
