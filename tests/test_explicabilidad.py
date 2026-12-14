
"""
Pruebas de estadísticas, historial y explicabilidad.

CART Learning Lab - Grupo 1
"""

import unittest
import numpy as np

from src.modelo_propio import ArbolDecisionPropio


class TestExplicabilidad(unittest.TestCase):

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

        self.modelo = ArbolDecisionPropio().fit(
            self.X,
            self.y
        )


    # ======================================================
    # 1. ESTADÍSTICAS DEL ÁRBOL
    # ======================================================

    def test_estadisticas(self):

        self.assertEqual(
            self.modelo.n_nodes_, 7
        )

        self.assertEqual(
            self.modelo.n_leaves_, 4
        )

        self.assertEqual(
            self.modelo.n_internal_nodes_, 3
        )

        self.assertEqual(
            self.modelo.depth_, 3
        )


    # ======================================================
    # 2. CONSISTENCIA DEL ÁRBOL BINARIO
    # ======================================================

    def test_consistencia_estructura(self):

        I = self.modelo.n_internal_nodes_
        N = self.modelo.n_nodes_
        L = self.modelo.n_leaves_

        self.assertEqual(N, 2 * I + 1)
        self.assertEqual(L, I + 1)


    # ======================================================
    # 3. CONTEO DE PARÁMETROS
    # ======================================================

    def test_parametros(self):

        parametros = (
            self.modelo.contar_parametros()
        )

        self.assertEqual(
            parametros["total"], 10
        )


    # ======================================================
    # 4. IMPORTANCIA DE CARACTERÍSTICAS
    # ======================================================

    def test_importancia(self):

        np.testing.assert_allclose(

            self.modelo.feature_importances_,

            [1.0, 0.0]

        )


    # ======================================================
    # 5. HISTORIAL POR NIVELES
    # ======================================================

    def test_historial_niveles(self):

        cantidades = [

            len(nivel)

            for nivel in (
                self.modelo.historial_niveles_
            )

        ]

        self.assertEqual(
            cantidades, [1, 3, 5, 7]
        )


    # ======================================================
    # 6. REPRESENTACIÓN DE HOJAS TEMPORALES
    # ======================================================

    def test_hoja_temporal(self):

        raiz = self.modelo.nodos_por_nivel(0)[0]

        self.assertTrue(
            raiz["es_hoja"]
        )

        self.assertFalse(
            raiz["hoja_original"]
        )

        self.assertIsNone(
            raiz["umbral"]
        )


    # ======================================================
    # 7. PREDICCIONES EN EL NIVEL CERO
    # ======================================================

    def test_prediccion_nivel_cero(self):

        predicciones = self.modelo.predict_nivel(
            self.X,
            nivel=0
        )

        np.testing.assert_array_equal(
            predicciones,
            np.zeros(6)
        )


    # ======================================================
    # 8. PREDICCIÓN EN EL NIVEL FINAL
    # ======================================================

    def test_prediccion_nivel_final(self):

        predicciones = self.modelo.predict_nivel(
            self.X,
            self.modelo.depth_
        )

        np.testing.assert_array_equal(
            predicciones,
            self.modelo.predict(self.X)
        )


    # ======================================================
    # 9. EXPLICACIÓN DE UNA PREDICCIÓN
    # ======================================================

    def test_explicacion(self):

        explicacion = (
            self.modelo.explicar_prediccion(
                [5, 1]
            )
        )

        self.assertEqual(
            explicacion["clase"], 0
        )

        self.assertEqual(
            explicacion["hoja"], "RDDI"
        )

        self.assertEqual(
            len(explicacion["pasos"]), 3
        )

        ramas = [

            paso["rama"]

            for paso in explicacion["pasos"]

        ]

        self.assertEqual(

            ramas,

            [
                "derecha",
                "derecha",
                "izquierda"
            ]

        )


    # ======================================================
    # 10. EXPORTACIÓN DE REGLAS
    # ======================================================

    def test_exportar_reglas(self):

        reglas = self.modelo.exportar_reglas()

        self.assertEqual(
            len(reglas),
            self.modelo.n_leaves_
        )

        total_muestras = sum(

            regla["n_muestras"]

            for regla in reglas

        )

        self.assertEqual(
            total_muestras,
            len(self.y)
        )


    # ======================================================
    # 11. ÁRBOL SIN DIVISIONES
    # ======================================================

    def test_arbol_sin_divisiones(self):

        modelo = ArbolDecisionPropio(
            max_depth=0
        ).fit(self.X, self.y)

        self.assertEqual(modelo.n_nodes_, 1)
        self.assertEqual(modelo.n_leaves_, 1)
        self.assertEqual(modelo.depth_, 0)

        np.testing.assert_allclose(

            modelo.feature_importances_,

            [0.0, 0.0]

        )


    # ======================================================
    # 12. REENTRENAMIENTO
    # ======================================================

    def test_reentrenamiento(self):

        self.modelo.fit(

            self.X,

            np.zeros(6, dtype=int)

        )

        self.assertEqual(
            self.modelo.n_nodes_, 1
        )

        self.assertEqual(
            self.modelo.depth_, 0
        )

        self.assertEqual(

            len(self.modelo.historial_niveles_),

            1

        )


    # ======================================================
    # 13. NIVEL INVÁLIDO
    # ======================================================

    def test_nivel_invalido(self):

        with self.assertRaises(ValueError):

            self.modelo.predict_nivel(
                self.X, -1
            )

        with self.assertRaises(ValueError):

            self.modelo.predict_nivel(
                self.X, 100
            )


    # ======================================================
    # 14. PROBABILIDADES POR NIVELES
    # ======================================================

    def test_probabilidades_niveles(self):

        for nivel in range(
            self.modelo.depth_ + 1
        ):

            probabilidades = (
                self.modelo.predict_proba_nivel(
                    self.X,
                    nivel
                )
            )

            np.testing.assert_allclose(

                probabilidades.sum(axis=1),

                np.ones(len(self.X))

            )

        np.testing.assert_allclose(

            self.modelo.predict_proba_nivel(
                self.X,
                self.modelo.depth_
            ),

            self.modelo.predict_proba(self.X)

        )


if __name__ == "__main__":
    unittest.main()
