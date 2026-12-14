
"""
Demostración de la selección de divisiones CART.

Evalúa todos los umbrales candidatos mediante
Gini y entropía.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.modelo_propio import ArbolDecisionPropio


# ==========================================================
# CONJUNTO DE DATOS DEL EJEMPLO
# ==========================================================

X = np.array([
    [1, 2],
    [2, 1],
    [3, 2],
    [4, 2],
    [5, 1],
    [6, 1]
])

y = np.array([0, 0, 0, 1, 0, 1])


# ==========================================================
# EVALUACIÓN DE LOS CRITERIOS
# ==========================================================

resultados = []

for criterio in ["gini", "entropy"]:

    modelo = ArbolDecisionPropio(
        criterion=criterio,
        min_samples_leaf=1
    )

    candidatos = modelo._candidate_splits(X, y)
    mejor = modelo._best_split(X, y)

    for candidato in candidatos:

        resultados.append({
            "criterio": criterio,
            "caracteristica": (
                f'X{candidato["variable"] + 1}'
            ),
            "umbral": candidato["umbral"],
            "muestras_izquierda": candidato["n_izquierdo"],
            "muestras_derecha": candidato["n_derecho"],
            "impureza_padre": modelo._impurity(y),
            "impureza_izquierda": candidato[
                "impureza_izquierda"
            ],
            "impureza_derecha": candidato[
                "impureza_derecha"
            ],
            "ganancia": candidato["ganancia"],
            "seleccionada": candidato == mejor
        })


# ==========================================================
# PRESENTACIÓN DE LOS RESULTADOS
# ==========================================================

tabla = pd.DataFrame(resultados)

print("\n=== DIVISIONES CANDIDATAS ===\n")

print(tabla.to_string(
    index=False,
    float_format=lambda x: f"{x:.6f}"
))

print("\n=== MEJORES DIVISIONES ===\n")

print(
    tabla[tabla["seleccionada"]].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ==========================================================
# EXPORTACIÓN DE RESULTADOS
# ==========================================================

raiz = Path(__file__).resolve().parents[1]

carpeta = raiz / "resultados" / "verificacion"

carpeta.mkdir(
    parents=True,
    exist_ok=True
)

ruta = carpeta / "divisiones_ejemplo_provisional.csv"

tabla.to_csv(
    ruta,
    index=False
)

print(f"\nResultados guardados en: {ruta}")
