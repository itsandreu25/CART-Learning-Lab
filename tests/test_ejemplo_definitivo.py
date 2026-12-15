"""Contraste del ejemplo de la sección 3.3 (tabla 1 del informe revisado)."""
import unittest
from math import log2
import numpy as np
from src.modelo_propio import ArbolDecisionPropio

# x0 y x1 del informe; no son los datos de la prueba provisional.
X = np.array([[1, 1], [2, 2], [3, 3], [4, 2], [5, 2], [6, 2]])
Y = np.array([0, 0, 0, 1, 0, 1])
H = -(2/3)*log2(2/3) - (1/3)*log2(1/3)


class TestEjemploDefinitivo(unittest.TestCase):
    def modelo(self, criterio):
        return ArbolDecisionPropio(criterion=criterio, max_depth=None,
            min_samples_split=2, min_samples_leaf=1, random_state=42)

    def test_candidatos_raiz(self):
        for criterio in ("gini", "entropy"):
            with self.subTest(criterio=criterio):
                c = self.modelo(criterio)._candidate_splits(X, Y)
                self.assertEqual([(r["variable"], r["umbral"]) for r in c],
                    [(0, 1.5), (0, 2.5), (0, 3.5), (0, 4.5), (0, 5.5), (1, 1.5), (1, 2.5)])
                self.assertAlmostEqual(max(r["ganancia"] for r in c), 2/9 if criterio == "gini" else H/2)

    def test_divisiones_y_ganancias(self):
        for criterio, ganancias in [("gini", [2/9, 1/9, 0.5]), ("entropy", [H/2, H-2/3, 1])]:
            with self.subTest(criterio=criterio):
                m = self.modelo(criterio).fit(X, Y)
                self.assertEqual([(r["ruta"], r["variable"], r["umbral"]) for r in m.historial_],
                    [("R", 0, 3.5), ("RD", 0, 4.5), ("RDD", 0, 5.5)])
                np.testing.assert_allclose([r["ganancia"] for r in m.historial_], ganancias, atol=1e-12, rtol=0)
                print(criterio, [(r["ruta"], r["umbral"], r["ganancia"]) for r in m.historial_])

    def test_estructura_y_parametros(self):
        for criterio in ("gini", "entropy"):
            with self.subTest(criterio=criterio):
                m = self.modelo(criterio).fit(X, Y)
                self.assertEqual((m.n_nodes_, m.n_internal_nodes_, m.n_leaves_, m.depth_), (7, 3, 4, 3))
                self.assertEqual(m.contar_parametros()["total"], 10)

    def test_predicciones_y_punto_nuevo(self):
        for criterio in ("gini", "entropy"):
            with self.subTest(criterio=criterio):
                m = self.modelo(criterio).fit(X, Y)
                np.testing.assert_array_equal(m.predict(X), Y)
                e = m.explicar_prediccion([4.8, 2.0])
                self.assertEqual((e["hoja"], e["clase"]), ("RDDI", 0))
                np.testing.assert_allclose(e["probabilidades"], [1, 0])
                print(criterio, "punto nuevo:", e)

    def test_frontera_umbral_raiz(self):
        """Comprueba que un punto en el umbral exacto x0 = 3.5 va a la izquierda (x0 <= 3.5)."""
        for criterio in ("gini", "entropy"):
            with self.subTest(criterio=criterio):
                m = self.modelo(criterio).fit(X, Y)
                e = m.explicar_prediccion([3.5, 2.0])
                self.assertEqual(e["pasos"][0]["rama"], "izquierda")
                self.assertEqual((e["hoja"], e["clase"]), ("RI", 0))
                np.testing.assert_allclose(e["probabilidades"], [1, 0])
                np.testing.assert_array_equal(m.predict([[3.5, 2.0]]), [0])
                print(criterio, "frontera x0=3.5:", e)


if __name__ == "__main__":
    unittest.main(verbosity=2)
