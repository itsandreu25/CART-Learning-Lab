
"""
Pruebas unitarias de la construcción recursiva
del árbol de decisión CART.

CART Learning Lab - Grupo 1
"""

import unittest
import numpy as np

from src.modelo_propio import ArbolDecisionPropio


class TestConstruccion(unittest.TestCase):

    # ======================================================
    # DATOS DEL EJEMPLO MATEMÁTICO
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
    # PRUEBA 1: CONSTRUCCIÓN DEL ÁRBOL COMPLETO
    # ======================================================

    def test_arbol_completo(self):

        modelo = ArbolDecisionPropio().fit(
            self.X,
            self.y
        )

        raiz = modelo.tree_

        self.assertEqual(raiz.variable, 0)
        self.assertAlmostEqual(raiz.umbral, 3.5)

        self.assertTrue(raiz.izquierdo.es_hoja)

        self.assertAlmostEqual(
            raiz.derecho.umbral,
            4.5
        )

        self.assertAlmostEqual(
            raiz.derecho.derecho.umbral,
            5.5
        )

        self.assertEqual(len(modelo.historial_), 3)


    # ======================================================
    # PRUEBA 2: PROFUNDIDAD MÁXIMA CERO
    # ======================================================

    def test_profundidad_cero(self):

        modelo = ArbolDecisionPropio(
            max_depth=0
        ).fit(self.X, self.y)

        self.assertTrue(modelo.tree_.es_hoja)


    # ======================================================
    # PRUEBA 3: PROFUNDIDAD MÁXIMA UNO
    # ======================================================

    def test_profundidad_uno(self):

        modelo = ArbolDecisionPropio(
            max_depth=1
        ).fit(self.X, self.y)

        raiz = modelo.tree_

        self.assertTrue(raiz.izquierdo.es_hoja)
        self.assertTrue(raiz.derecho.es_hoja)


    # ======================================================
    # PRUEBA 4: MÍNIMO DE MUESTRAS PARA DIVIDIR
    # ======================================================

    def test_min_samples_split(self):

        modelo = ArbolDecisionPropio(
            min_samples_split=7
        ).fit(self.X, self.y)

        self.assertTrue(modelo.tree_.es_hoja)


    # ======================================================
    # PRUEBA 5: MÍNIMO DE MUESTRAS POR HOJA
    # ======================================================

    def test_min_samples_leaf(self):

        modelo = ArbolDecisionPropio(
            min_samples_leaf=2
        ).fit(self.X, self.y)

        raiz = modelo.tree_

        self.assertTrue(raiz.izquierdo.es_hoja)
        self.assertTrue(raiz.derecho.es_hoja)


    # ======================================================
    # PRUEBA 6: ENTRENAMIENTO CON UN NODO PURO
    # ======================================================

    def test_nodo_puro(self):

        y_puro = np.zeros(6, dtype=int)

        modelo = ArbolDecisionPropio().fit(
            self.X,
            y_puro
        )

        self.assertTrue(modelo.tree_.es_hoja)


    # ======================================================
    # PRUEBA 7: PROBABILIDADES MULTICLASE
    # ======================================================

    def test_probabilidades_multiclase(self):

        X = [[0], [1], [2], [3]]

        y = ["a", "b", "b", "c"]

        modelo = ArbolDecisionPropio(
            max_depth=0
        ).fit(X, y)

        np.testing.assert_allclose(
            modelo.tree_.probabilidades,
            [0.25, 0.50, 0.25]
        )

        prediccion = modelo.classes_[
            modelo.tree_.prediccion
        ]

        self.assertEqual(prediccion, "b")


    # ======================================================
    # PRUEBA 8: HIPERPARÁMETROS INVÁLIDOS
    # ======================================================

    def test_hiperparametros_invalidos(self):

        configuraciones = [
            {"max_depth": -1},
            {"min_samples_split": 1},
            {"min_samples_leaf": 0},
            {"max_depth": True}
        ]

        for configuracion in configuraciones:

            with self.subTest(
                configuracion=configuracion
            ):

                with self.assertRaises(ValueError):

                    ArbolDecisionPropio(
                        **configuracion
                    ).fit(self.X, self.y)


    # ======================================================
    # PRUEBA 9: REENTRENAMIENTO DEL MODELO
    # ======================================================

    def test_reentrenamiento(self):

        modelo = ArbolDecisionPropio()

        modelo.fit(self.X, self.y)

        # Entrenar nuevamente con una sola clase.
        modelo.fit(
            self.X,
            np.zeros(6, dtype=int)
        )

        self.assertEqual(
            len(modelo.historial_), 0
        )

        self.assertTrue(modelo.tree_.es_hoja)


    # ======================================================
    # PRUEBA 10: DATOS INVÁLIDOS
    # ======================================================

    def test_datos_invalidos(self):

        with self.assertRaises(ValueError):

            ArbolDecisionPropio().fit(
                [[np.nan], [2]],
                [0, 1]
            )


    # ======================================================
    # PRUEBA 11: ENTRENAMIENTO CON ENTROPÍA
    # ======================================================

    def test_entropia(self):

        modelo = ArbolDecisionPropio(
            criterion="entropy"
        ).fit(self.X, self.y)

        self.assertAlmostEqual(
            modelo.tree_.umbral,
            3.5
        )


    # ======================================================
    # PRUEBA 12: INTERFAZ ESTÁNDAR FIT
    # ======================================================

    def test_fit_retorna_self(self):

        modelo = ArbolDecisionPropio()

        resultado = modelo.fit(
            self.X,
            self.y
        )

        self.assertIs(resultado, modelo)


if __name__ == "__main__":
    unittest.main()
