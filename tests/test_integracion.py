"""Verificación integral del modelo CART propio (fase 6)."""
from collections import Counter
from math import log2
import unittest

import numpy as np

from datos.generar_datos import cargar_iris, generar_lunas, dividir_datos
from src.modelo_propio import ArbolDecisionPropio


# Ejemplo provisional: sustituir o complementar cuando el grupo confirme
# el ejemplo matemático definitivo. Se conserva como caso de regresión.
X_MANUAL = np.array([[1, 2], [2, 1], [3, 2], [4, 2], [5, 1], [6, 1]])
Y_MANUAL = np.array([0, 0, 0, 1, 0, 1])


def impureza_referencia(y, criterio):
    """Cálculo independiente, sin llamar a los métodos del modelo."""
    p = [n / len(y) for n in Counter(y).values()]
    if criterio == "gini":
        return 1 - sum(v ** 2 for v in p)
    return -sum(v * log2(v) for v in p)


def visitar(nodo, X, y, ruta="R"):
    """Reconstruye los subconjuntos de entrenamiento de cada nodo."""
    yield ruta, nodo, X, y
    if not nodo.es_hoja:
        mascara = X[:, nodo.variable] <= nodo.umbral
        yield from visitar(nodo.izquierdo, X[mascara], y[mascara], ruta + "I")
        yield from visitar(nodo.derecho, X[~mascara], y[~mascara], ruta + "D")


class TestIntegracion(unittest.TestCase):
    """Nueve pruebas sobre el árbol completo y su comportamiento."""

    @classmethod
    def setUpClass(cls):
        # Cuatro árboles: ambos criterios y ambos conjuntos de datos.
        cls.casos = []
        for nombre, datos in [("iris", cargar_iris()), ("make_moons", generar_lunas())]:
            X, y, _, _ = datos
            Xtr, Xte, ytr, yte = dividir_datos(X, y, random_state=42)
            for criterio in ("gini", "entropy"):
                modelo = ArbolDecisionPropio(
                    criterion=criterio, max_depth=4,
                    min_samples_split=6, min_samples_leaf=3,
                    random_state=42
                ).fit(Xtr, ytr)
                cls.casos.append((nombre, criterio, modelo, Xtr, Xte, ytr, yte))

    def test_conservacion_muestras(self):
        for nombre, criterio, m, X, _, y, _ in self.casos:
            with self.subTest(dataset=nombre, criterio=criterio):
                total_hojas = 0
                for _, nodo, _, etiquetas in visitar(m.tree_, X, y):
                    self.assertEqual(nodo.n_muestras, len(etiquetas))
                    self.assertGreater(nodo.n_muestras, 0)
                    if nodo.es_hoja:
                        total_hojas += nodo.n_muestras
                    else:
                        self.assertIsNotNone(nodo.izquierdo)
                        self.assertIsNotNone(nodo.derecho)
                        self.assertEqual(nodo.n_muestras,
                            nodo.izquierdo.n_muestras + nodo.derecho.n_muestras)
                self.assertEqual(total_hojas, len(y))
                self.assertEqual(m.n_nodes_, 2 * m.n_internal_nodes_ + 1)
                self.assertEqual(m.n_leaves_, m.n_internal_nodes_ + 1)

    def test_probabilidades_e_impureza_independientes(self):
        for nombre, criterio, m, X, _, y, _ in self.casos:
            with self.subTest(dataset=nombre, criterio=criterio):
                for _, nodo, _, etiquetas in visitar(m.tree_, X, y):
                    p = np.array([np.mean(etiquetas == c) for c in m.classes_])
                    np.testing.assert_allclose(nodo.probabilidades, p, atol=1e-12)
                    self.assertAlmostEqual(float(p.sum()), 1.0)
                    self.assertEqual(nodo.prediccion, int(np.argmax(p)))
                    self.assertAlmostEqual(nodo.impureza,
                                           impureza_referencia(etiquetas, criterio))

    def test_division_optima_independiente(self):
        # Se vuelven a evaluar los umbrales con una fórmula independiente.
        for nombre, criterio, m, X, _, y, _ in self.casos:
            with self.subTest(dataset=nombre, criterio=criterio):
                for _, nodo, Xi, yi in visitar(m.tree_, X, y):
                    if nodo.es_hoja:
                        continue
                    padre = impureza_referencia(yi, criterio)
                    ganancias = []
                    for j in range(Xi.shape[1]):
                        valores = np.unique(Xi[:, j])
                        for a, b in zip(valores[:-1], valores[1:]):
                            mascara = Xi[:, j] <= (a + b) / 2
                            izq, der = yi[mascara], yi[~mascara]
                            if min(len(izq), len(der)) < m.min_samples_leaf:
                                continue
                            gan = padre - (len(izq) * impureza_referencia(izq, criterio)
                                          + len(der) * impureza_referencia(der, criterio)) / len(yi)
                            ganancias.append(gan)
                    self.assertTrue(ganancias)
                    self.assertGreater(nodo.ganancia, 1e-12)
                    mascara = Xi[:, nodo.variable] <= nodo.umbral
                    izq, der = yi[mascara], yi[~mascara]
                    gan_real = padre - (len(izq) * impureza_referencia(izq, criterio)
                                        + len(der) * impureza_referencia(der, criterio)) / len(yi)
                    self.assertAlmostEqual(nodo.ganancia, gan_real, delta=2e-12)
                    self.assertAlmostEqual(nodo.ganancia, max(ganancias), delta=2e-12)

    def test_criterios_de_parada(self):
        for nombre, criterio, m, X, _, y, _ in self.casos:
            with self.subTest(dataset=nombre, criterio=criterio):
                for ruta, nodo, _, _ in visitar(m.tree_, X, y):
                    self.assertLessEqual(nodo.profundidad, m.max_depth)
                    if ruta != "R":
                        self.assertGreaterEqual(nodo.n_muestras, m.min_samples_leaf)
                    if not nodo.es_hoja:
                        self.assertGreaterEqual(nodo.n_muestras, m.min_samples_split)
                        self.assertLess(nodo.profundidad, m.max_depth)
                        self.assertGreater(nodo.impureza, 0)

    def test_predicciones_y_rutas(self):
        for nombre, criterio, m, _, X, _, _ in self.casos:
            with self.subTest(dataset=nombre, criterio=criterio):
                pred = m.predict(X)
                proba = m.predict_proba(X)
                for i, x in enumerate(X):
                    nodo, ruta = m.tree_, "R"
                    while not nodo.es_hoja:
                        if x[nodo.variable] <= nodo.umbral:
                            nodo, ruta = nodo.izquierdo, ruta + "I"
                        else:
                            nodo, ruta = nodo.derecho, ruta + "D"
                    self.assertEqual(pred[i], m.classes_[nodo.prediccion])
                    np.testing.assert_allclose(proba[i], nodo.probabilidades)
                    explicacion = m.explicar_prediccion(x)
                    self.assertEqual(explicacion["hoja"], ruta)
                    self.assertEqual(explicacion["clase"], pred[i])
                    self.assertEqual(len(explicacion["pasos"]), len(ruta) - 1)
                np.testing.assert_allclose(proba.sum(axis=1), 1)

    def test_reproducibilidad(self):
        for nombre, criterio, m, X, Xte, y, _ in self.casos:
            with self.subTest(dataset=nombre, criterio=criterio):
                otro = ArbolDecisionPropio(
                    criterion=criterio, max_depth=4,
                    min_samples_split=6, min_samples_leaf=3,
                    random_state=42
                ).fit(X, y)
                self.assertEqual(m.exportar_reglas(), otro.exportar_reglas())
                np.testing.assert_array_equal(m.predict(Xte), otro.predict(Xte))
                np.testing.assert_allclose(m.predict_proba(Xte), otro.predict_proba(Xte))

    def test_reduccion_global_e_importancias(self):
        for nombre, criterio, m, X, _, y, _ in self.casos:
            with self.subTest(dataset=nombre, criterio=criterio):
                aportes = np.zeros(X.shape[1])
                impureza_hojas = 0.0
                for _, nodo, _, etiquetas in visitar(m.tree_, X, y):
                    peso = len(etiquetas) / len(y)
                    if nodo.es_hoja:
                        impureza_hojas += peso * nodo.impureza
                    else:
                        aportes[nodo.variable] += peso * nodo.ganancia
                self.assertAlmostEqual(aportes.sum(), m.tree_.impureza - impureza_hojas)
                esperado = aportes / aportes.sum() if aportes.sum() > 0 else aportes
                np.testing.assert_allclose(m.feature_importances_, esperado, atol=1e-12)

    def test_ejemplo_manual_ambos_criterios(self):
        esperadas = {"gini": [2/9, 1/9, 0.5],
                     "entropy": [0.4591479170272448, 0.2516291673878229, 1.0]}
        for criterio, ganancias in esperadas.items():
            with self.subTest(criterio=criterio):
                m = ArbolDecisionPropio(criterion=criterio).fit(X_MANUAL, Y_MANUAL)
                self.assertEqual([r["ruta"] for r in m.historial_], ["R", "RD", "RDD"])
                self.assertEqual([r["variable"] for r in m.historial_], [0, 0, 0])
                np.testing.assert_allclose([r["umbral"] for r in m.historial_], [3.5, 4.5, 5.5])
                np.testing.assert_allclose([r["ganancia"] for r in m.historial_], ganancias)
                np.testing.assert_array_equal(m.predict(X_MANUAL), Y_MANUAL)
                self.assertEqual((m.n_nodes_, m.n_leaves_, m.depth_), (7, 4, 3))
                self.assertEqual(m.contar_parametros()["total"], 10)

    def test_historial_y_prediccion_por_niveles(self):
        for nombre, criterio, m, X, Xte, y, _ in self.casos:
            with self.subTest(dataset=nombre, criterio=criterio):
                anteriores = set()
                for nivel in range(m.depth_ + 1):
                    registros = m.nodos_por_nivel(nivel)
                    rutas = {r["ruta"] for r in registros}
                    self.assertTrue(anteriores <= rutas)
                    self.assertEqual(sum(r["n_muestras"] for r in registros if r["es_hoja"]), len(y))
                    p = m.predict_proba_nivel(Xte, nivel)
                    np.testing.assert_allclose(p.sum(axis=1), 1)
                    np.testing.assert_array_equal(m.predict_nivel(Xte, nivel), m.classes_[p.argmax(axis=1)])
                    anteriores = rutas
                self.assertEqual(len(anteriores), m.n_nodes_)
                np.testing.assert_array_equal(m.predict_nivel(Xte, m.depth_), m.predict(Xte))
                np.testing.assert_allclose(m.predict_proba_nivel(Xte, m.depth_), m.predict_proba(Xte))


if __name__ == "__main__":
    unittest.main()
