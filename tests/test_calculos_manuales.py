"""Contraste de cálculos manuales con las funciones del modelo CART."""
import unittest
from math import log2
from collections import Counter
import numpy as np
from src.modelo_propio import ArbolDecisionPropio


def impureza_manual(etiquetas, criterio):
    # Cálculo independiente mediante frecuencias y operaciones de Python.
    p = [n / len(etiquetas) for n in Counter(etiquetas).values()]
    if criterio == "gini":
        return 1 - sum(v*v for v in p)
    return -sum(v*log2(v) for v in p)


class TestCalculosManuales(unittest.TestCase):
    def test_nodo_puro(self):
        y = np.array([2, 2, 2])
        self.assertAlmostEqual(ArbolDecisionPropio._gini(y), 0)
        self.assertAlmostEqual(ArbolDecisionPropio._entropy(y), 0)

    def test_nodo_equilibrado(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(ArbolDecisionPropio._gini(y), 0.5)
        self.assertAlmostEqual(ArbolDecisionPropio._entropy(y), 1)

    def test_tres_clases_desbalanceadas(self):
        y = np.array([0, 0, 0, 1, 1, 2])
        self.assertAlmostEqual(ArbolDecisionPropio._gini(y), 11/18)
        self.assertAlmostEqual(ArbolDecisionPropio._entropy(y), impureza_manual(y, "entropy"))

    def test_cuatro_clases_equiprobables(self):
        y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        # Cada clase tiene probabilidad 1/4. Por tanto, Gini = 1 - 4(1/4)^2
        # y la entropía es -4(1/4) log2(1/4) = 2 bits.
        self.assertAlmostEqual(ArbolDecisionPropio._gini(y), 0.75)
        self.assertAlmostEqual(ArbolDecisionPropio._entropy(y), 2.0)

    def test_reduccion_ponderada(self):
        izq = np.array([0, 0, 0])
        der = np.array([0, 1, 1, 1, 2])
        padre = np.concatenate((izq, der))
        for criterio in ("gini", "entropy"):
            with self.subTest(criterio=criterio):
                esperado = impureza_manual(padre, criterio) - (
                    3*impureza_manual(izq, criterio) + 5*impureza_manual(der, criterio)
                ) / 8
                obtenido = ArbolDecisionPropio(criterion=criterio)._information_gain(padre, izq, der)
                self.assertAlmostEqual(obtenido, esperado, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
