
"""
Pruebas unitarias de predicciones y probabilidades.

CART Learning Lab - Grupo 1
"""

import unittest
import numpy as np

from src.modelo_propio import ArbolDecisionPropio


class TestPrediccion(unittest.TestCase):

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
    # 1. PREDICCIONES DEL EJEMPLO MANUAL
    # ======================================================

    def test_predicciones_manuales(self):

        modelo = ArbolDecisionPropio().fit(
            self.X, self.y
        )

        predicciones = modelo.predict(self.X)

        np.testing.assert_array_equal(
            predicciones,
            self.y
        )


    # ======================================================
    # 2. PROBABILIDADES DEL EJEMPLO MANUAL
    # ======================================================

    def test_probabilidades_manuales(self):

        modelo = ArbolDecisionPropio(
            max_depth=1
        ).fit(self.X, self.y)

        probabilidades = modelo.predict_proba([
            [2, 1],
            [5, 1]
        ])

        esperado = [
            [1.0, 0.0],
            [1 / 3, 2 / 3]
        ]

        np.testing.assert_allclose(
            probabilidades,
            esperado
        )


    # ======================================================
    # 3. ETIQUETAS TEXTUALES
    # ======================================================

    def test_etiquetas_textuales(self):

        modelo = ArbolDecisionPropio().fit(
            [[1], [2], [3], [4]],
            ["Bajo", "Bajo", "Alto", "Alto"]
        )

        predicciones = modelo.predict([
            [1.5],
            [3.5]
        ])

        np.testing.assert_array_equal(
            predicciones,
            ["Bajo", "Alto"]
        )


    # ======================================================
    # 4. ETIQUETAS NUMÉRICAS NO CONSECUTIVAS
    # ======================================================

    def test_etiquetas_no_consecutivas(self):

        modelo = ArbolDecisionPropio().fit(
            [[1], [2], [3], [4]],
            [10, 10, 50, 50]
        )

        predicciones = modelo.predict([
            [1],
            [4]
        ])

        np.testing.assert_array_equal(
            predicciones,
            [10, 50]
        )


    # ======================================================
    # 5. PROBABILIDADES MULTICLASE
    # ======================================================

    def test_probabilidades_multiclase(self):

        modelo = ArbolDecisionPropio().fit(
            [[1], [2], [3]],
            [0, 1, 2]
        )

        probabilidades = modelo.predict_proba([
            [1],
            [2],
            [3]
        ])

        self.assertEqual(
            probabilidades.shape,
            (3, 3)
        )

        np.testing.assert_allclose(
            probabilidades.sum(axis=1),
            np.ones(3)
        )

        self.assertTrue(
            np.all(probabilidades >= 0)
        )

        self.assertTrue(
            np.all(probabilidades <= 1)
        )


    # ======================================================
    # 6. EMPATE ENTRE CLASES
    # ======================================================

    def test_empate_mayoria(self):

        modelo = ArbolDecisionPropio(
            max_depth=0
        ).fit(
            [[1], [2], [3], [4]],
            [0, 1, 0, 1]
        )

        prediccion = modelo.predict([[5]])

        self.assertEqual(prediccion[0], 0)


    # ======================================================
    # 7. OBSERVACIÓN IGUAL AL UMBRAL
    # ======================================================

    def test_umbral_igual(self):

        modelo = ArbolDecisionPropio(
            max_depth=1
        ).fit(self.X, self.y)

        prediccion = modelo.predict([
            [3.5, 1]
        ])

        # La igualdad debe dirigirse a la izquierda.
        self.assertEqual(prediccion[0], 0)


    # ======================================================
    # 8. PREDICCIÓN SIN ENTRENAMIENTO
    # ======================================================

    def test_sin_entrenar(self):

        modelo = ArbolDecisionPropio()

        with self.assertRaises(RuntimeError):

            modelo.predict([[1, 2]])

        with self.assertRaises(RuntimeError):

            modelo.predict_proba([[1, 2]])


    # ======================================================
    # 9. DIMENSIONES INCORRECTAS
    # ======================================================

    def test_dimensiones_invalidas(self):

        modelo = ArbolDecisionPropio().fit(
            self.X, self.y
        )

        datos_invalidos = [
            [1, 2],
            [[1]],
            [[1, 2, 3]],
            np.empty((0, 2))
        ]

        for X_invalido in datos_invalidos:

            with self.subTest(X=X_invalido):

                with self.assertRaises(ValueError):

                    modelo.predict(X_invalido)


    # ======================================================
    # 10. VALORES NO FINITOS
    # ======================================================

    def test_valores_no_finitos(self):

        modelo = ArbolDecisionPropio().fit(
            self.X, self.y
        )

        for valor in [np.nan, np.inf, -np.inf]:

            with self.subTest(valor=valor):

                with self.assertRaises(ValueError):

                    modelo.predict([
                        [valor, 1]
                    ])


    # ======================================================
    # 11. PREDICCIÓN DESPUÉS DEL REENTRENAMIENTO
    # ======================================================

    def test_reentrenamiento(self):

        modelo = ArbolDecisionPropio().fit(
            self.X, self.y
        )

        modelo.fit(
            self.X,
            np.full(6, 5)
        )

        predicciones = modelo.predict(self.X)

        np.testing.assert_array_equal(
            predicciones,
            np.full(6, 5)
        )


    # ======================================================
    # 12. CONSISTENCIA ENTRE PREDICT Y PREDICT_PROBA
    # ======================================================

    def test_consistencia_predicciones(self):

        modelo = ArbolDecisionPropio(
            max_depth=1
        ).fit(self.X, self.y)

        probabilidades = modelo.predict_proba(
            self.X
        )

        clases_esperadas = modelo.classes_[
            np.argmax(probabilidades, axis=1)
        ]

        np.testing.assert_array_equal(
            modelo.predict(self.X),
            clases_esperadas
        )


if __name__ == "__main__":
    unittest.main()
