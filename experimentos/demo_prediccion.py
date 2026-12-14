
"""
Demostración de predicción y evaluación del
algoritmo CART implementado desde cero.

CART Learning Lab - Grupo 1
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from datos.generar_datos import (
    cargar_iris,
    generar_lunas,
    dividir_datos
)

from src.modelo_propio import ArbolDecisionPropio


# ==========================================================
# 1. CONFIGURACIÓN GENERAL
# ==========================================================

RAIZ = Path(__file__).resolve().parents[1]

DIR_GRAFICAS = RAIZ / "resultados" / "graficas"

DIR_VERIFICACION = (
    RAIZ / "resultados" / "verificacion"
)

SEMILLA = 42


# ==========================================================
# 2. VISUALIZACIÓN DE LA MATRIZ DE CONFUSIÓN
# ==========================================================

def graficar_matriz(nombre, matriz, clases):
    """
    Genera una representación gráfica de la matriz
    de confusión obtenida por el modelo propio.
    """

    fig, ax = plt.subplots(figsize=(6, 5))

    imagen = ax.imshow(
        matriz,
        cmap="Blues"
    )

    fig.colorbar(
        imagen,
        ax=ax,
        label="Observaciones"
    )

    ax.set_xticks(range(len(clases)))
    ax.set_yticks(range(len(clases)))

    ax.set_xticklabels(
        clases,
        rotation=30,
        ha="right"
    )

    ax.set_yticklabels(clases)

    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")

    ax.set_title(
        f"Matriz de confusion - {nombre}"
    )

    # Mostrar la cantidad de observaciones
    # dentro de cada celda.
    for i in range(matriz.shape[0]):

        for j in range(matriz.shape[1]):

            valor = matriz[i, j]

            color = (
                "white"
                if valor > matriz.max() / 2
                else "black"
            )

            ax.text(
                j,
                i,
                str(valor),
                ha="center",
                va="center",
                color=color
            )

    fig.tight_layout()

    # Exportar para el informe LaTeX.
    fig.savefig(
        DIR_GRAFICAS /
        f"demo_confusion_{nombre}.pdf",
        bbox_inches="tight"
    )

    # Exportar para las diapositivas.
    fig.savefig(
        DIR_GRAFICAS /
        f"demo_confusion_{nombre}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# 3. ENTRENAMIENTO Y EVALUACIÓN
# ==========================================================

def evaluar_modelo(nombre, datos):

    X, y, caracteristicas, clases = datos

    # Dividir los datos en entrenamiento y prueba.
    X_train, X_test, y_train, y_test = dividir_datos(
        X,
        y,
        random_state=SEMILLA
    )

    # Configuración inicial de demostración.
    modelo = ArbolDecisionPropio(
        criterion="gini",
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=SEMILLA
    )

    # Entrenar exclusivamente con los datos de entrenamiento.
    modelo.fit(X_train, y_train)

    # Generar predicciones.
    y_pred_train = modelo.predict(X_train)
    y_pred_test = modelo.predict(X_test)

    # Calcular probabilidades de las muestras de prueba.
    probabilidades = modelo.predict_proba(X_test)

    # Calcular las métricas.
    accuracy_train = accuracy_score(
        y_train, y_pred_train
    )

    accuracy_test = accuracy_score(
        y_test, y_pred_test
    )

    precision = precision_score(
        y_test,
        y_pred_test,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred_test,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred_test,
        average="macro",
        zero_division=0
    )

    # Diferencia entre rendimiento de entrenamiento
    # y rendimiento de prueba.
    brecha = accuracy_train - accuracy_test

    # Generar la matriz de confusión.
    matriz = confusion_matrix(
        y_test,
        y_pred_test,
        labels=modelo.classes_
    )

    # Obtener los nombres de las clases según
    # el orden interno del modelo.
    nombres_clases = [
        clases[int(clase)]
        for clase in modelo.classes_
    ]

    # ======================================================
    # 4. PRESENTAR LOS RESULTADOS
    # ======================================================

    print("\n" + "=" * 60)
    print(f"DATASET: {nombre.upper()}")
    print("=" * 60)

    print("Muestras de entrenamiento:", len(y_train))
    print("Muestras de prueba:", len(y_test))

    print(f"\nAccuracy entrenamiento: {accuracy_train:.4f}")
    print(f"Accuracy prueba:        {accuracy_test:.4f}")
    print(f"Precision macro:        {precision:.4f}")
    print(f"Recall macro:           {recall:.4f}")
    print(f"F1-score macro:         {f1:.4f}")
    print(f"Brecha generalizacion:  {brecha:.4f}")

    print("\n=== REPORTE DE CLASIFICACION ===\n")

    print(
        classification_report(
            y_test,
            y_pred_test,
            labels=modelo.classes_,
            target_names=nombres_clases,
            zero_division=0
        )
    )

    print("=== MATRIZ DE CONFUSION ===\n")
    print(matriz)

    print("\n=== PRIMERAS CINCO PREDICCIONES ===\n")

    print("Etiquetas reales:   ", y_test[:5])
    print("Etiquetas predichas:", y_pred_test[:5])

    print("\nProbabilidades:")
    print(np.round(probabilidades[:5], 4))

    # Comprobar la suma de probabilidades.
    suma_correcta = np.allclose(
        probabilidades.sum(axis=1),
        1.0
    )

    print(
        "\nProbabilidades validas:",
        suma_correcta
    )

    # ======================================================
    # 5. EXPORTAR LAS EVIDENCIAS
    # ======================================================

    graficar_matriz(
        nombre,
        matriz,
        nombres_clases
    )

    # Exportar la matriz de confusión como CSV.
    pd.DataFrame(
        matriz,
        index=nombres_clases,
        columns=nombres_clases
    ).to_csv(
        DIR_VERIFICACION /
        f"demo_matriz_{nombre}.csv",
        index_label="clase_real"
    )

    # Guardar las predicciones individuales.
    tabla_predicciones = pd.DataFrame(
        X_test,
        columns=caracteristicas
    )

    tabla_predicciones["clase_real"] = y_test
    tabla_predicciones["clase_predicha"] = y_pred_test

    tabla_predicciones["prediccion_correcta"] = (
        y_test == y_pred_test
    )

    # Agregar la probabilidad de cada clase.
    for i, clase in enumerate(nombres_clases):

        tabla_predicciones[
            f"probabilidad_{clase}"
        ] = probabilidades[:, i]

    tabla_predicciones.to_csv(
        DIR_VERIFICACION /
        f"demo_predicciones_{nombre}.csv",
        index=False
    )

    # Devolver las métricas para la tabla resumen.
    return {
        "dataset": nombre,
        "semilla": SEMILLA,
        "criterio": modelo.criterion,
        "max_depth": modelo.max_depth,
        "min_samples_split": modelo.min_samples_split,
        "min_samples_leaf": modelo.min_samples_leaf,
        "accuracy_train": accuracy_train,
        "accuracy_test": accuracy_test,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "brecha_generalizacion": brecha,
        "probabilidades_validas": suma_correcta
    }


# ==========================================================
# 6. PROGRAMA PRINCIPAL
# ==========================================================

def main():

    for carpeta in (
        DIR_GRAFICAS,
        DIR_VERIFICACION
    ):
        carpeta.mkdir(
            parents=True,
            exist_ok=True
        )

    conjuntos = [
        ("iris", cargar_iris()),
        ("make_moons", generar_lunas())
    ]

    resultados = []

    for nombre, datos in conjuntos:

        resultado = evaluar_modelo(
            nombre,
            datos
        )

        resultados.append(resultado)

    tabla = pd.DataFrame(resultados)

    tabla.to_csv(
        DIR_VERIFICACION /
        "demo_metricas_prediccion.csv",
        index=False
    )

    print("\n=== RESUMEN DE RESULTADOS ===\n")

    columnas = [
        "dataset",
        "accuracy_train",
        "accuracy_test",
        "precision_macro",
        "recall_macro",
        "f1_macro"
    ]

    print(
        tabla[columnas].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nEvaluacion completada correctamente.")


if __name__ == "__main__":
    main()
