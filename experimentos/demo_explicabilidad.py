
"""
Demostración de estadísticas, importancia de
características y explicabilidad de CART.

CART Learning Lab - Grupo 1
"""

from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt

from datos.generar_datos import (
    cargar_iris,
    dividir_datos
)

from src.modelo_propio import ArbolDecisionPropio


RAIZ = Path(__file__).resolve().parents[1]

DIR_VERIFICACION = (
    RAIZ / "resultados" / "verificacion"
)

DIR_GRAFICAS = (
    RAIZ / "resultados" / "graficas"
)


# ==========================================================
# 1. VISUALIZACIÓN DE IMPORTANCIA
# ==========================================================

def graficar_importancias(tabla):

    tabla = tabla.sort_values(
        "importancia",
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(7, 4)
    )

    barras = ax.barh(

        tabla["caracteristica"],

        tabla["importancia"],

        color="#2878B5"

    )

    ax.bar_label(

        barras,

        labels=[
            f"{v:.1%}"
            for v in tabla["importancia"]
        ],

        padding=4

    )

    ax.set_xlabel(
        "Importancia normalizada"
    )

    ax.set_title(
        "Importancia de las caracteristicas - Iris"
    )

    ax.set_xlim(
        0,
        1.12
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(

        DIR_GRAFICAS /
        "demo_importancia_iris.pdf",

        bbox_inches="tight"

    )

    fig.savefig(

        DIR_GRAFICAS /
        "demo_importancia_iris.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close(fig)


# ==========================================================
# 2. EXPORTACIÓN DE ARCHIVOS JSON
# ==========================================================

def guardar_json(nombre, datos):

    ruta = DIR_VERIFICACION / nombre

    with ruta.open(
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(

            datos,

            archivo,

            indent=4,

            ensure_ascii=False

        )


# ==========================================================
# 3. PROGRAMA PRINCIPAL
# ==========================================================

def main():

    # Crear los directorios de salida.
    for carpeta in (
        DIR_VERIFICACION,
        DIR_GRAFICAS
    ):

        carpeta.mkdir(
            parents=True,
            exist_ok=True
        )

    # Cargar los datos.
    X, y, caracteristicas, clases = cargar_iris()

    X_train, X_test, y_train, y_test = dividir_datos(

        X,
        y,
        random_state=42

    )

    # Entrenar el modelo propio.
    modelo = ArbolDecisionPropio(

        criterion="gini",
        max_depth=3,
        random_state=42

    ).fit(
        X_train,
        y_train
    )

    # ======================================================
    # 4. ESTADÍSTICAS
    # ======================================================

    print("\n=== ESTADISTICAS DEL ARBOL ===\n")

    print("Nodos totales:", modelo.n_nodes_)
    print("Nodos internos:", modelo.n_internal_nodes_)
    print("Hojas:", modelo.n_leaves_)
    print("Profundidad:", modelo.depth_)

    estadisticas = {

        "nodos": modelo.n_nodes_,

        "nodos_internos": modelo.n_internal_nodes_,

        "hojas": modelo.n_leaves_,

        "profundidad": modelo.depth_

    }

    # ======================================================
    # 5. PARÁMETROS APRENDIDOS
    # ======================================================

    parametros = modelo.contar_parametros()

    print("\n=== PARAMETROS APRENDIDOS ===\n")

    for nombre, valor in parametros.items():

        print(f"{nombre}: {valor}")

    # ======================================================
    # 6. IMPORTANCIA DE CARACTERÍSTICAS
    # ======================================================

    tabla_importancias = pd.DataFrame({

        "caracteristica": caracteristicas,

        "importancia": (
            modelo.feature_importances_
        )

    })

    print("\n=== IMPORTANCIA ===\n")

    print(

        tabla_importancias.to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}"

        )

    )

    graficar_importancias(
        tabla_importancias
    )

    # ======================================================
    # 7. EXPLICACIÓN DE UNA PREDICCIÓN
    # ======================================================

    explicacion = modelo.explicar_prediccion(
        X_test[0]
    )

    print("\n=== RUTA DE PREDICCION ===\n")

    for paso in explicacion["pasos"]:

        variable = caracteristicas[
            paso["variable"]
        ]

        print(

            f'{paso["ruta"]}: '

            f'{variable} = '

            f'{paso["valor"]:.2f} | '

            f'Umbral: {paso["umbral"]:.4f} | '

            f'Rama: {paso["rama"]}'

        )

    print("\nHoja:", explicacion["hoja"])

    print(

        "Clase real:",

        clases[int(y_test[0])]

    )

    print(

        "Clase predicha:",

        clases[int(explicacion["clase"])]

    )

    print(

        "Probabilidades:",

        explicacion["probabilidades"]

    )

    # ======================================================
    # 8. REGLAS DE DECISIÓN
    # ======================================================

    reglas = modelo.exportar_reglas()

    print("\n=== REGLAS DE DECISION ===\n")

    for regla in reglas:

        condiciones = " Y ".join(
            regla["condiciones"]
        )

        if not condiciones:

            condiciones = "Sin condiciones"

        clase = clases[int(regla["clase"])]

        print(

            f"SI {condiciones} "

            f"ENTONCES clase = {clase}"

        )

    # ======================================================
    # 9. HISTORIAL POR NIVELES
    # ======================================================

    print("\n=== HISTORIAL POR NIVELES ===\n")

    for nivel, nodos in enumerate(
        modelo.historial_niveles_
    ):

        hojas = sum(

            nodo["es_hoja"]

            for nodo in nodos

        )

        print(

            f"Nivel {nivel}: "

            f"{len(nodos)} nodos, "

            f"{hojas} hojas visibles"

        )

    # ======================================================
    # 10. EXPORTAR EVIDENCIAS
    # ======================================================

    guardar_json(

        "demo_estadisticas_iris.json",

        {
            **estadisticas,
            "parametros": parametros
        }

    )

    guardar_json(

        "demo_historial_iris.json",

        modelo.historial_niveles_

    )

    guardar_json(

        "demo_explicacion_iris.json",

        explicacion

    )

    guardar_json(

        "demo_reglas_iris.json",

        reglas

    )

    tabla_importancias.to_csv(

        DIR_VERIFICACION /
        "demo_importancia_iris.csv",

        index=False

    )

    print(

        "\nEstadisticas y evidencias "

        "generadas correctamente."

    )


if __name__ == "__main__":
    main()
