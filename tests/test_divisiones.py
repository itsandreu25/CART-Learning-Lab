
"""
Pruebas unitarias de la búsqueda de divisiones
del algoritmo CART.

CART Learning Lab - Grupo 1
"""

import unittest
import numpy as np

from src.modelo_propio import ArbolDecisionPropio


class TestDivisiones(unittest.TestCase):

    # ======================================================
    # CONFIGURACIÓN DEL EJEMPLO MATEMÁTICO
    # ======================================================

    def setUp(self):

        self.X = np.array([
            [1, 2],
            [2, 1],
            [3, 2],
            [4, 2],
            [5, 1],
            [6, 1]
        ])

        self.y = np.array([
            0, 0, 0, 1, 0, 1
        ])


    # ======================================================
    # PRUEBA 1: CANTIDAD DE DIVISIONES CANDIDATAS
    # ======================================================

    def test_cantidad_candidatos(self):

        modelo = ArbolDecisionPropio()

        candidatos = modelo._candidate_splits(
            self.X,
            self.y
        )

        self.assertEqual(len(candidatos), 6)


    # ======================================================
    # PRUEBA 2: MEJOR DIVISIÓN MEDIANTE GINI
    # ======================================================

    def test_mejor_division_gini(self):

        modelo = ArbolDecisionPropio(
            criterion="gini"
        )

        mejor = modelo._best_split(
            self.X,
            self.y
        )

        self.assertIsNotNone(mejor)
        self.assertEqual(mejor["variable"], 0)
        self.assertAlmostEqual(mejor["umbral"], 3.5)
        self.assertAlmostEqual(mejor["ganancia"], 2 / 9)


    # ======================================================
    # PRUEBA 3: MEJOR DIVISIÓN MEDIANTE ENTROPÍA
    # ======================================================

    def test_mejor_division_entropia(self):

        modelo = ArbolDecisionPropio(
            criterion="entropy"
        )

        mejor = modelo._best_split(
            self.X,
            self.y
        )

        self.assertIsNotNone(mejor)
        self.assertEqual(mejor["variable"], 0)
        self.assertAlmostEqual(mejor["umbral"], 3.5)

        self.assertAlmostEqual(
            mejor["ganancia"],
            0.4591479170272448
        )


    # ======================================================
    # PRUEBA 4: MÍNIMO DE MUESTRAS POR HOJA
    # ======================================================

    def test_min_samples_leaf(self):

        modelo = ArbolDecisionPropio(
            min_samples_leaf=2
        )

        candidatos = modelo._candidate_splits(
            self.X,
            self.y
        )

        self.assertEqual(len(candidatos), 4)

        for candidato in candidatos:

            self.assertGreaterEqual(
                candidato["n_izquierdo"], 2
            )

            self.assertGreaterEqual(
                candidato["n_derecho"], 2
            )


    # ======================================================
    # PRUEBA 5: CARACTERÍSTICAS CONSTANTES
    # ======================================================

    def test_caracteristicas_constantes(self):

        X = [[1], [1]]
        y = [0, 1]

        modelo = ArbolDecisionPropio()

        mejor = modelo._best_split(X, y)

        self.assertIsNone(mejor)


    # ======================================================
    # PRUEBA 6: DIVISIONES SIN GANANCIA POSITIVA
    # ======================================================

    def test_ganancia_cero(self):

        # Patrón XOR: ninguna división individual
        # en la raíz reduce la impureza.
        X = [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1]
        ]

        y = [0, 1, 1, 0]

        modelo = ArbolDecisionPropio()

        mejor = modelo._best_split(X, y)

        self.assertIsNone(mejor)


    # ======================================================
    # PRUEBA 7: DESEMPATE DETERMINISTA
    # ======================================================

    def test_desempate(self):

        X = [
            [1, 1],
            [2, 2],
            [3, 3]
        ]

        y = [0, 1, 0]

        modelo = ArbolDecisionPropio()

        mejor = modelo._best_split(X, y)

        # Ante igualdad de ganancia, se conserva
        # la primera división evaluada.
        self.assertEqual(mejor["variable"], 0)

        self.assertAlmostEqual(
            mejor["umbral"], 1.5
        )


    # ======================================================
    # PRUEBA 8: DIMENSIONES INCORRECTAS
    # ======================================================

    def test_dimensiones_invalidas(self):

        modelo = ArbolDecisionPropio()

        with self.assertRaises(ValueError):

            modelo._candidate_splits(
                [[1], [2]],
                [0]
            )


if __name__ == "__main__":
    unittest.main()
