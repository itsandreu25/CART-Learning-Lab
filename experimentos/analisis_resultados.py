"""Análisis complementario: exactitud frente a complejidad de los árboles."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]


def main():
    datos = pd.read_csv(RAIZ / "resultados/tablas/resultados_individuales.csv")
    # Verificar la brecha original antes de agrupar. No modificar los CSV fuente.
    datos["brecha"] = datos.accuracy_train - datos.accuracy_test
    np.testing.assert_allclose(datos.brecha, datos.brecha_generalizacion, atol=1e-12)
    # Variante i5: F1 macro ya registrado por semilla en el CSV fuente (no se
    # recalcula ni se inventa); se agrega su media/DE por configuración igual
    # que accuracy, para comparar ambas métricas sin re-ejecutar experimentos.
    assert datos.f1_macro.between(0, 1).all(), "f1_macro fuera de [0, 1]."
    tabla = datos.groupby(["experimento", "dataset", "orden", "valor"], sort=True).agg(
        semillas=("semilla", "nunique"), accuracy_media=("accuracy_test", "mean"),
        accuracy_de=("accuracy_test", "std"), f1_media=("f1_macro", "mean"),
        f1_de=("f1_macro", "std"), nodos_media=("nodos", "mean"),
        brecha_media=("brecha", "mean")).reset_index()
    # IC 95% para la media de accuracy: DE es la dispersión entre semillas;
    # el intervalo usa t de Student con gl = n-1 (n=5) y se recorta a [0, 1].
    tabla["accuracy_se"] = tabla.accuracy_de / np.sqrt(tabla.semillas)
    t_crit = stats.t.ppf(0.975, df=tabla.semillas - 1)
    tabla["accuracy_ic95_inferior"] = (tabla.accuracy_media - t_crit * tabla.accuracy_se).clip(0, 1)
    tabla["accuracy_ic95_superior"] = (tabla.accuracy_media + t_crit * tabla.accuracy_se).clip(0, 1)
    if len(datos) != 130 or len(tabla) != 26 or not (tabla.semillas == 5).all():
        raise ValueError("Revisar cantidad de registros, configuraciones y semillas.")
    print(tabla.to_string(index=False))
    # Comparación descriptiva por experimento y dataset, sin mezclar estudios.
    for (exp, dataset), grupo in tabla.groupby(["experimento", "dataset"]):
        mejor = grupo.accuracy_media.max()
        print(exp, dataset, "mayor media:", mejor, "valores:", grupo.loc[np.isclose(grupo.accuracy_media, mejor), "valor"].tolist())
    # Correlación descriptiva nodos vs. desempeño entre configuraciones de
    # cada estudio (no entre estudios): Pearson (lineal) y Spearman (rangos).
    # Con 2-9 configuraciones es solo descriptiva, sin pruebas de hipótesis.
    for (exp, dataset), grupo in tabla.groupby(["experimento", "dataset"]):
        if len(grupo) >= 3 and grupo.nodos_media.std() > 0:
            r_p = np.corrcoef(grupo.nodos_media, grupo.accuracy_media)[0, 1]
            r_s = stats.spearmanr(grupo.nodos_media, grupo.accuracy_media).statistic
            r_f1 = np.corrcoef(grupo.nodos_media, grupo.f1_media)[0, 1]
            print(exp, dataset, f"corr nodos-accuracy Pearson={r_p:.3f} Spearman={r_s:.3f}; "
                  f"nodos-F1 Pearson={r_f1:.3f} (n_config={len(grupo)})")
    t = RAIZ / "resultados/tablas/i5_analisis_complementario.csv"
    g = RAIZ / "resultados/graficas/i5_exactitud_complejidad.pdf"
    t.parent.mkdir(parents=True, exist_ok=True)
    g.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(t, index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for exp, nombre in [(1, "Profundidad"), (4, "Mínimo por hoja")]:
        q = tabla[(tabla.experimento == exp) & (tabla.dataset == "make_moons")]
        ax.errorbar(q.nodos_media, 100*q.accuracy_media, yerr=100*q.accuracy_de,
                    fmt="o", capsize=3, label=nombre)
    ax.set_xlabel("Número medio de nodos")
    ax.set_ylabel("Exactitud de prueba (%)")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(g)
    plt.close(fig)
    print("Evidencias:", t, g)


if __name__ == "__main__":
    main()
