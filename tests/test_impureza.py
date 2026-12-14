
"""
Pruebas unitarias del fundamento matemático
del algoritmo CART.

CART Learning Lab - Grupo 1
"""

import unittest

from src.modelo_propio import ArbolDecisionPropio


class TestImpureza(unittest.TestCase):

    # ======================================================
    # PRUEBA 1: GINI DE UN NODO PURO
    # ======================================================

    def test_gini_puro(self):

        resultado = ArbolDecisionPropio._gini(
            [0, 0, 0]
        )

        self.assertAlmostEqual(resultado, 0.0)


    # ======================================================
    # PRUEBA 2: GINI DE DOS CLASES EQUILIBRADAS
    # ======================================================

    def test_gini_equilibrado(self):

        resultado = ArbolDecisionPropio._gini(
            [0, 0, 1, 1]
        )

        self.assertAlmostEqual(resultado, 0.5)


    # ======================================================
    # PRUEBA 3: ENTROPÍA DE UN NODO PURO
    # ======================================================

    def test_entropia_pura(self):

        resultado = ArbolDecisionPropio._entropy(
            [1, 1, 1]
        )

        self.assertAlmostEqual(resultado, 0.0)


    # ======================================================
    # PRUEBA 4: ENTROPÍA DE DOS CLASES EQUILIBRADAS
    # ======================================================

    def test_entropia_equilibrada(self):

        resultado = ArbolDecisionPropio._entropy(
            [0, 0, 1, 1]
        )

        self.assertAlmostEqual(resultado, 1.0)


    # ======================================================
    # PRUEBA 5: REDUCCIÓN DE IMPUREZA CON GINI
    # ======================================================

    def test_ganancia_gini(self):

        modelo = ArbolDecisionPropio(
            criterion="gini"
        )

        resultado = modelo._information_gain(
            [0, 0, 0, 1, 0, 1],
            [0, 0, 0],
            [1, 0, 1]
        )

        self.assertAlmostEqual(resultado, 2 / 9)


    # ======================================================
    # PRUEBA 6: GANANCIA DE INFORMACIÓN CON ENTROPÍA
    # ======================================================

    def test_ganancia_entropia(self):

        modelo = ArbolDecisionPropio(
            criterion="entropy"
        )

        resultado = modelo._information_gain(
            [0, 0, 0, 1, 0, 1],
            [0, 0, 0],
            [1, 0, 1]
        )

        self.assertAlmostEqual(
            resultado,
            0.4591479170272448
        )


    # ======================================================
    # PRUEBA 7: DIVISIÓN INVÁLIDA
    # ======================================================

    def test_division_invalida(self):

        modelo = ArbolDecisionPropio()

        with self.assertRaises(ValueError):

            modelo._information_gain(
                [0, 1],
                [],
                [0, 1]
            )


    # ======================================================
    # PRUEBA 8: GINI MULTICLASE
    # ======================================================

    def test_gini_multiclase(self):

        resultado = ArbolDecisionPropio._gini(
            [0, 1, 2]
        )

        self.assertAlmostEqual(resultado, 2 / 3)


    # ======================================================
    # PRUEBA 9: VECTOR DE ETIQUETAS VACÍO
    # ======================================================

    def test_vector_vacio(self):

        with self.assertRaises(ValueError):

            ArbolDecisionPropio._gini([])


# ==========================================================
# EJECUCIÓN DE LAS PRUEBAS
# ==========================================================

if __name__ == "__main__":
    unittest.main()
