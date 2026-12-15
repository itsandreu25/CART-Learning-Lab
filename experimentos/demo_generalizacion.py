"""Demostración de generalización y prepoda con una partición fija."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datos.generar_datos import generar_lunas, dividir_datos
from src.modelo_propio import ArbolDecisionPropio

RAIZ = Path(__file__).resolve().parents[1]
SEMILLA = 42


def main():
    X, y, _, _ = generar_lunas(n_samples=300, noise=0.20, random_state=42)
    Xtr, Xte, ytr, yte = dividir_datos(X, y, random_state=SEMILLA)
    filas = []
    # Las primeras tres configuraciones cambian profundidad; las dos últimas
    # (sin límite) permiten comparar el mínimo por hoja sin cambiar profundidad.
    for profundidad, minimo in [(1, 1), (3, 1), (None, 1), (None, 5)]:
        m = ArbolDecisionPropio(criterion="gini", max_depth=profundidad,
            min_samples_leaf=minimo, random_state=SEMILLA).fit(Xtr, ytr)
        a = np.mean(m.predict(Xtr) == ytr)
        b = np.mean(m.predict(Xte) == yte)
        filas.append(dict(config=f"d={profundidad}, hoja={minimo}", entrenamiento=a,
                          prueba=b, brecha=a-b, nodos=m.n_nodes_, hojas=m.n_leaves_))
    tabla = pd.DataFrame(filas)
    print(tabla.to_string(index=False))
    t = RAIZ / "resultados/tablas/i4_generalizacion.csv"
    g = RAIZ / "resultados/graficas/i4_generalizacion.pdf"
    t.parent.mkdir(parents=True, exist_ok=True)
    g.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(t, index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(tabla))
    ax.bar(x-.18, tabla.entrenamiento, .36, label="Entrenamiento")
    ax.bar(x+.18, tabla.prueba, .36, label="Prueba")
    ax.set_xticks(x, tabla.config, rotation=15)
    ax.set_ylabel("Exactitud")
    ax.set_ylim(0, 1.08)
    ax.legend()
    fig.tight_layout()
    fig.savefig(g)
    plt.close(fig)
    print("Evidencias:", t, g)


if __name__ == "__main__":
    main()
