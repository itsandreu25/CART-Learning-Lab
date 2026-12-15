"""Demostración complementaria: clasificación de Iris con el modelo propio."""
from pathlib import Path
import numpy as np
import pandas as pd
from datos.generar_datos import cargar_iris, dividir_datos
from src.modelo_propio import ArbolDecisionPropio

RAIZ = Path(__file__).resolve().parents[1]
SEMILLA = 42
PROFUNDIDAD = 2
N_EJEMPLOS = 5


def main():
    # X tiene las cuatro características; y contiene las etiquetas originales.
    X, y, nombres, clases = cargar_iris()
    Xtr, Xte, ytr, yte = dividir_datos(X, y, random_state=SEMILLA)
    modelo = ArbolDecisionPropio(max_depth=PROFUNDIDAD, random_state=SEMILLA).fit(Xtr, ytr)
    # Evaluar solo muestras que no participaron en fit().
    pred = modelo.predict(Xte)
    n = min(N_EJEMPLOS, len(yte))
    tabla = pd.DataFrame(Xte[:n], columns=nombres)
    tabla["real"] = [clases[int(c)] for c in yte[:n]]
    tabla["predicha"] = [clases[int(c)] for c in pred[:n]]
    probabilidades = modelo.predict_proba(Xte[:n])
    for j, c in enumerate(modelo.classes_):
        tabla[f"p_{clases[int(c)]}"] = probabilidades[:, j]
    np.testing.assert_allclose(probabilidades.sum(axis=1), 1)
    print(f"Accuracy en todo el test: {np.mean(pred == yte):.2%}")
    print(tabla.to_string(index=False))
    salida = RAIZ / "resultados" / "tablas" / "i1_demo_iris.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(salida, index=False)
    print("Evidencia:", salida)


if __name__ == "__main__":
    main()
