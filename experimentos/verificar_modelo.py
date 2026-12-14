"""Genera evidencia real de verificación, ejemplo manual y tiempos.

Ejecutar desde la raíz: python -m experimentos.verificar_modelo
"""
from datetime import datetime, timezone
from importlib.metadata import version
from io import StringIO
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
import json
import platform
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from datos.generar_datos import cargar_iris, generar_lunas, dividir_datos
from src.modelo_propio import ArbolDecisionPropio

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "resultados" / "verificacion"


def ejecutar_pruebas():
    """Ejecuta todas las pruebas del repositorio y conserva la salida."""
    memoria = StringIO()
    suite = unittest.defaultTestLoader.discover(str(RAIZ / "tests"), pattern="test_*.py")
    inicio = perf_counter()
    resultado = unittest.TextTestRunner(stream=memoria, verbosity=2).run(suite)
    segundos = perf_counter() - inicio
    texto = memoria.getvalue()
    (SALIDA / "reporte_pruebas.txt").write_text(texto, encoding="utf-8")
    print(texto)
    resumen = {
        "fecha_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "scikit_learn": version("scikit-learn"),
        "pruebas_ejecutadas": resultado.testsRun,
        "fallos": len(resultado.failures),
        "errores": len(resultado.errors),
        "omitidas": len(resultado.skipped),
        "fallos_esperados": len(resultado.expectedFailures),
        "exitos_inesperados": len(resultado.unexpectedSuccesses),
        "duracion_segundos": segundos,
        "exitoso": resultado.testsRun > 0 and resultado.wasSuccessful()
    }
    (SALIDA / "resumen_pruebas.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumen["exitoso"]


def verificar_ejemplo():
    """Compara el ejemplo provisional calculado a mano con el modelo."""
    X = [[1, 2], [2, 1], [3, 2], [4, 2], [5, 1], [6, 1]]
    y = [0, 0, 0, 1, 0, 1]
    ganancias = {"gini": [2/9, 1/9, 0.5],
                 "entropy": [0.4591479170272448, 0.2516291673878229, 1.0]}
    filas = []
    for criterio, valores in ganancias.items():
        m = ArbolDecisionPropio(criterion=criterio).fit(X, y)
        for ruta, umbral, ganancia in zip(["R", "RD", "RDD"], [3.5, 4.5, 5.5], valores):
            hallados = [r for r in m.historial_ if r["ruta"] == ruta]
            r = hallados[0] if hallados else {}
            coincide = (r.get("variable") == 0 and
                        np.isclose(r.get("umbral", np.nan), umbral, atol=1e-12, rtol=0) and
                        np.isclose(r.get("ganancia", np.nan), ganancia, atol=1e-12, rtol=0))
            filas.append({"criterio": criterio, "ruta": ruta, "variable_esperada": 0,
                          "variable_obtenida": r.get("variable"), "umbral_esperado": umbral,
                          "umbral_obtenido": r.get("umbral"), "ganancia_esperada": ganancia,
                          "ganancia_obtenida": r.get("ganancia"), "coincide": bool(coincide)})
        for nombre, esperado, obtenido in [
            ("nodos", 7, m.n_nodes_), ("hojas", 4, m.n_leaves_),
            ("profundidad", 3, m.depth_), ("parametros_convencion", 10, m.contar_parametros()["total"]),
            ("aciertos_entrenamiento", 6, int(np.sum(m.predict(X) == y)))
        ]:
            filas.append({"criterio": criterio, "ruta": nombre,
                          "valor_esperado": esperado, "valor_obtenido": obtenido,
                          "coincide": esperado == obtenido})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SALIDA / "verificacion_manual_provisional.csv", index=False)
    print("\nComparaciones del ejemplo provisional:", int(tabla["coincide"].sum()), "/", len(tabla))
    return bool(tabla["coincide"].all())


def medir_tiempos():
    """Cinco repeticiones con datos y configuración fijos.

    Los tiempos son mediciones descriptivas de este equipo, no uno de los
    cinco experimentos obligatorios. No incluyen carga de datos ni gráficas.
    """
    filas, resumen = [], []
    for nombre, datos in [("iris", cargar_iris()), ("make_moons", generar_lunas())]:
        X, y, _, _ = datos
        Xtr, Xte, ytr, yte = dividir_datos(X, y, random_state=42)
        for criterio in ("gini", "entropy"):
            config = dict(criterion=criterio, max_depth=3, random_state=42)
            tiempos_fit, tiempos_predict = [], []
            # Una ejecución previa reduce el efecto del primer uso.
            ArbolDecisionPropio(**config).fit(Xtr, ytr).predict(Xte)
            for repeticion in range(1, 6):
                m = ArbolDecisionPropio(**config)
                inicio = perf_counter()
                m.fit(Xtr, ytr)
                t_fit = (perf_counter() - inicio) * 1000
                inicio = perf_counter()
                pred = m.predict(Xte)
                t_pred = (perf_counter() - inicio) * 1000
                tiempos_fit.append(t_fit)
                tiempos_predict.append(t_pred)
                filas.append({"dataset": nombre, "criterio": criterio, "semilla": 42,
                              "max_depth": 3, "repeticion": repeticion,
                              "n_entrenamiento": len(ytr), "n_prueba": len(yte),
                              "fit_ms": t_fit, "predict_ms": t_pred,
                              "accuracy_test": accuracy_score(yte, pred),
                              "nodos": m.n_nodes_, "hojas": m.n_leaves_, "profundidad": m.depth_})
            resumen.append({"dataset": nombre, "criterio": criterio, "repeticiones": 5,
                            "fit_media_ms": mean(tiempos_fit), "fit_sd_ms": stdev(tiempos_fit),
                            "predict_media_ms": mean(tiempos_predict), "predict_sd_ms": stdev(tiempos_predict)})
    pd.DataFrame(filas).to_csv(SALIDA / "tiempos_verificacion.csv", index=False)
    tabla = pd.DataFrame(resumen)
    tabla.to_csv(SALIDA / "resumen_tiempos_verificacion.csv", index=False)
    print("\n=== TIEMPOS (milisegundos) ===\n")
    print(tabla.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    if not ejecutar_pruebas():
        print("Hay pruebas pendientes o fallidas. No se regeneran las demás evidencias.")
        return 1
    if not verificar_ejemplo():
        print("El ejemplo manual no coincide. Revisar antes de experimentar.")
        return 1
    medir_tiempos()
    print("\nVerificacion completada. Archivos en:", SALIDA)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
