"""Cinco experimentos controlados con el clasificador CART propio.

Ejecutar desde la raíz: python -m experimentos.experimentos_cart
Las funciones se reutilizan en el notebook, sin duplicar el algoritmo.
"""
from pathlib import Path
from time import perf_counter
from importlib.metadata import version
import json
import platform

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from datos.generar_datos import cargar_iris, generar_lunas, dividir_datos
from src.modelo_propio import ArbolDecisionPropio

RAIZ = Path(__file__).resolve().parents[1]
TABLAS = RAIZ / "resultados" / "tablas"
GRAFICAS = RAIZ / "resultados" / "graficas"
SEMILLAS = (42, 123, 202, 340, 999)
SEMILLA_DATOS = 42
N_LUNAS = 300
RUIDO_X = 0.20
NOMBRES = {1: "profundidad", 2: "criterios", 3: "ruido_etiquetas",
           4: "min_samples_leaf", 5: "estabilidad"}
METRICAS = ["accuracy_train", "accuracy_test", "precision_macro", "recall_macro",
            "f1_macro", "brecha_generalizacion", "nodos", "hojas", "profundidad_real",
            "parametros_convencion", "tiempo_entrenamiento_ms", "desacuerdo_predicciones",
            "cambio_raiz", "distancia_reglas"]


def datos_fijos(nombre):
    """Las semillas experimentales cambian la partición, no el dataset base."""
    if nombre == "iris":
        return cargar_iris()[:2]
    if nombre == "make_moons":
        return generar_lunas(n_samples=N_LUNAS, noise=RUIDO_X,
                             random_state=SEMILLA_DATOS)[:2]
    raise ValueError(f"Dataset desconocido: {nombre}")


def entrenar(Xtr, ytr, semilla, criterion="gini", max_depth=5, min_samples_leaf=1):
    """Cronometrar solo fit; nunca entrenar con datos de prueba."""
    modelo = ArbolDecisionPropio(criterion=criterion, max_depth=max_depth,
                                min_samples_split=2, min_samples_leaf=min_samples_leaf,
                                random_state=semilla)
    inicio = perf_counter()
    modelo.fit(Xtr, ytr)
    return modelo, (perf_counter() - inicio) * 1000


def medir(modelo, tiempo, Xtr, ytr, Xte, yte):
    """Accuracy train usa etiquetas originales (también cuando se alteran)."""
    pred_tr, pred_te = modelo.predict(Xtr), modelo.predict(Xte)
    at, ap = accuracy_score(ytr, pred_tr), accuracy_score(yte, pred_te)
    return dict(accuracy_train=at, accuracy_test=ap,
                precision_macro=precision_score(yte, pred_te, average="macro", zero_division=0),
                recall_macro=recall_score(yte, pred_te, average="macro", zero_division=0),
                f1_macro=f1_score(yte, pred_te, average="macro", zero_division=0),
                brecha_generalizacion=at-ap, nodos=modelo.n_nodes_, hojas=modelo.n_leaves_,
                profundidad_real=modelo.depth_, parametros_convencion=modelo.contar_parametros()["total"],
                tiempo_entrenamiento_ms=tiempo)


def fila(exp, dataset, semilla, valor, orden, modelo, tiempo, Xtr, ytr, Xte, yte, **extra):
    return dict(experimento=exp, dataset=dataset, semilla=semilla, valor=str(valor), orden=orden,
                criterio=modelo.criterion, max_depth="sin_limite" if modelo.max_depth is None else modelo.max_depth,
                min_samples_split=modelo.min_samples_split, min_samples_leaf=modelo.min_samples_leaf,
                n_train=len(ytr), n_test=len(yte),
                **medir(modelo, tiempo, Xtr, ytr, Xte, yte), **extra)


def reglas_internas(modelo):
    """Mapa ruta -> (variable, umbral); no compara etiquetas de hojas."""
    return {r["ruta"]: (int(r["variable"]), float(r["umbral"])) for r in modelo.historial_}


def misma_regla(a, b):
    if a is None or b is None:
        return a is None and b is None
    return a[0] == b[0] and bool(np.isclose(a[1], b[1], atol=1e-12, rtol=0))


def distancia_reglas(a, b):
    """Fracción de rutas internas de la unión con reglas distintas o ausentes."""
    rutas = set(a) | set(b)
    return sum(not misma_regla(a.get(r), b.get(r)) for r in rutas) / len(rutas) if rutas else 0.0


def ejecutar(numero, semillas=SEMILLAS):
    """Ejecuta un estudio. Una fila por configuración y semilla."""
    if numero not in NOMBRES:
        raise ValueError("Experimento debe estar entre 1 y 5")
    filas = []
    datasets = ("iris", "make_moons") if numero == 2 else ("make_moons",)
    for nombre in datasets:
        X, y = datos_fijos(nombre)
        for semilla in semillas:
            Xtr, Xte, ytr, yte = dividir_datos(X, y, random_state=semilla)
            # Mantener fija la partición dentro de cada semilla.
            if numero == 1:
                for orden, profundidad in enumerate([1, 2, 3, 4, 5, 8, 10, 15, None]):
                    m, t = entrenar(Xtr, ytr, semilla, max_depth=profundidad)
                    filas.append(fila(numero, nombre, semilla, profundidad if profundidad is not None else "Sin limite",
                                      orden, m, t, Xtr, ytr, Xte, yte))
            elif numero == 2:
                for orden, criterio in enumerate(["gini", "entropy"]):
                    m, t = entrenar(Xtr, ytr, semilla, criterion=criterio)
                    filas.append(fila(numero, nombre, semilla, criterio, orden, m, t, Xtr, ytr, Xte, yte))
            elif numero == 3:
                # Más ruido = conjunto anidado de etiquetas alteradas.
                # Make Moons es binario; cambiar 0 por 1 y viceversa.
                indices = np.random.default_rng(semilla).permutation(len(ytr))
                for orden, pct in enumerate([0, 10, 20]):
                    n = round(len(ytr) * pct / 100)
                    alteradas = ytr.copy()
                    alteradas[indices[:n]] = 1 - alteradas[indices[:n]]
                    m, t = entrenar(Xtr, alteradas, semilla)
                    filas.append(fila(numero, nombre, semilla, pct, orden, m, t, Xtr, ytr, Xte, yte,
                                      etiquetas_alteradas=n, porcentaje_real=100*n/len(ytr),
                                      accuracy_train_etiquetas_alteradas=accuracy_score(alteradas, m.predict(Xtr))))
            elif numero == 4:
                for orden, minimo in enumerate([1, 2, 5, 10, 15, 20]):
                    m, t = entrenar(Xtr, ytr, semilla, max_depth=None, min_samples_leaf=minimo)
                    filas.append(fila(numero, nombre, semilla, minimo, orden, m, t, Xtr, ytr, Xte, yte))
            else:
                # Referencia y perturbaciones sin tocar el test. Se sustituyen
                # posiciones por muestras de entrenamiento de otras posiciones.
                base, tiempo_base = entrenar(Xtr, ytr, semilla)
                pred_base = base.predict(Xte)
                reglas_base = reglas_internas(base)
                rng = np.random.default_rng(semilla)
                orden_pos = rng.permutation(len(ytr))
                max_n = round(len(ytr) * .10)
                # Donantes fuera de las posiciones que pueden ser sustituidas.
                donantes = rng.choice(orden_pos[max_n:], size=max_n, replace=True)
                for orden, pct in enumerate([0, 1, 5, 10]):
                    n = round(len(ytr)*pct/100)
                    Xp, yp = Xtr.copy(), ytr.copy()
                    Xp[orden_pos[:n]], yp[orden_pos[:n]] = Xtr[donantes[:n]], ytr[donantes[:n]]
                    m, t = (base, tiempo_base) if n == 0 else entrenar(Xp, yp, semilla)
                    reglas = reglas_internas(m)
                    filas.append(fila(numero, nombre, semilla, pct, orden, m, t, Xtr, ytr, Xte, yte,
                                      posiciones_sustituidas=n, porcentaje_real=100*n/len(ytr),
                                      desacuerdo_predicciones=float(np.mean(m.predict(Xte)!=pred_base)),
                                      cambio_raiz=int(not misma_regla(reglas_base.get("R"), reglas.get("R"))),
                                      distancia_reglas=distancia_reglas(reglas_base, reglas),
                                      accuracy_train_perturbado=accuracy_score(yp, m.predict(Xp))))
        print(f"Experimento {numero}: {nombre}, {len(semillas)} semillas completadas.")
    return pd.DataFrame(filas)


def resumir(tabla):
    """Media y desviación estándar muestral (ddof=1), por configuración."""
    columnas = [c for c in METRICAS + ["accuracy_train_etiquetas_alteradas", "accuracy_train_perturbado"]
                if c in tabla and tabla[c].notna().any()]
    grupos = tabla.groupby(["experimento", "dataset", "orden", "valor"], sort=False)
    resumen = grupos[columnas].agg(["mean", "std"])
    resumen.columns = [f"{m}_{'media' if e == 'mean' else 'de'}" for m,e in resumen.columns]
    resumen["repeticiones"] = grupos.size()
    return resumen.reset_index().sort_values(["dataset", "orden"])


def guardar_figura(fig, nombre):
    GRAFICAS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(GRAFICAS / f"{nombre}.pdf", bbox_inches="tight")
    fig.savefig(GRAFICAS / f"{nombre}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def graficar(numero, resumen):
    """Gráficas con media ± DE; los errores no son intervalos de confianza."""
    etiqueta = {1:"Profundidad máxima", 2:"Criterio de impureza", 3:"Etiquetas alteradas (%)",
                4:"Mínimo de muestras por hoja", 5:"Posiciones de entrenamiento sustituidas (%)"}[numero]
    base = f"exp{numero:02d}_{NOMBRES[numero]}"
    for dataset, s in resumen.groupby("dataset", sort=False):
        s = s.sort_values("orden")
        x = np.arange(len(s))
        suf = f"_{dataset}" if numero == 2 else ""
        for titulo, metricas, ylabel, nombre, escala in [
            ("Rendimiento de clasificación", [("accuracy_train", "Entrenamiento original"),
                ("accuracy_test", "Prueba")], "Exactitud (%)", "accuracy", 100),
            ("Complejidad del árbol", [("nodos", "Nodos"), ("hojas", "Hojas")], "Cantidad", "complejidad", 1),
        ] + ([("Estabilidad predictiva y estructural", [("desacuerdo_predicciones", "Desacuerdo de predicciones"),
                 ("distancia_reglas", "Reglas internas distintas"), ("cambio_raiz", "Frecuencia de cambio de raíz")],
                "Porcentaje (%)", "desacuerdo", 100)] if numero == 5 else []):
            fig, ax = plt.subplots(figsize=(7.2, 4.5))
            for met, leyenda in metricas:
                ax.errorbar(x, s[f"{met}_media"] * escala,
                            yerr=s[f"{met}_de"].fillna(0) * escala,
                            marker="o", capsize=4, linewidth=1.8, label=leyenda)
            ax.set_xticks(x, s["valor"].astype(str))
            ax.set_xlabel(etiqueta)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{titulo} — {dataset.replace('_',' ')}\nMedia ± DE ({int(s['repeticiones'].iloc[0])} semillas)", fontsize=12)
            ax.grid(axis="y", alpha=.22)
            ax.legend(fontsize=9)
            guardar_figura(fig, f"{base}{suf}_{nombre}")


def guardar_experimento(numero, tabla):
    TABLAS.mkdir(parents=True, exist_ok=True)
    base = f"exp{numero:02d}_{NOMBRES[numero]}"
    resumen = resumir(tabla)
    tabla.to_csv(TABLAS / f"{base}_individual.csv", index=False)
    resumen.to_csv(TABLAS / f"{base}_resumen.csv", index=False)
    graficar(numero, resumen)
    print(resumen[["dataset", "valor", "repeticiones", "accuracy_test_media", "accuracy_test_de"]].to_string(index=False))
    return resumen


def main():
    individuales, resumenes = [], []
    for numero in NOMBRES:
        tabla = ejecutar(numero)
        individuales.append(tabla)
        resumenes.append(guardar_experimento(numero, tabla))
    pd.concat(individuales, ignore_index=True).to_csv(TABLAS / "resultados_individuales.csv", index=False)
    pd.concat(resumenes, ignore_index=True).to_csv(TABLAS / "resultados_resumen.csv", index=False)
    metadatos = dict(semillas=list(SEMILLAS), semilla_datos=SEMILLA_DATOS, n_lunas=N_LUNAS,
                     ruido_caracteristicas=RUIDO_X, test_size=.20, desviacion_estandar="muestral, ddof=1",
                     python=platform.python_version(), plataforma=platform.platform(),
                     versiones={p:version(p) for p in ["numpy","pandas","matplotlib","scikit-learn"]},
                     total_ejecuciones=sum(len(t) for t in individuales))
    (TABLAS / "configuracion_experimentos.json").write_text(json.dumps(metadatos, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nExperimentos completados: {metadatos['total_ejecuciones']} filas. Resultados: {TABLAS}")


if __name__ == "__main__":
    main()
