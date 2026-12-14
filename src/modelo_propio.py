
"""
CART Learning Lab
Asignatura: Base de Conocimiento
Grupo 1 - Aprendizaje supervisado
Responsable: Andrea Gabriela Astudillo Dávalos

Implementación desde cero de un árbol de decisión
para clasificación mediante CART.
"""

# ==========================================================
# 1. IMPORTACIÓN DE LIBRERÍAS
# ==========================================================

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


# ==========================================================
# 2. ESTRUCTURA DE UN NODO
# ==========================================================

@dataclass
class Nodo:
    """
    Representa un nodo dentro del árbol de decisión.

    Cada nodo almacena información sobre las muestras,
    la impureza, la predicción y sus posibles hijos.
    """

    # Índice de la clase mayoritaria.
    prediccion: int

    # Probabilidades de pertenencia a cada clase.
    probabilidades: np.ndarray

    # Impureza del nodo.
    impureza: float

    # Número de observaciones que llegan al nodo.
    n_muestras: int

    # Nivel del nodo dentro del árbol.
    profundidad: int

    # Índice de la característica utilizada para dividir.
    variable: int | None = None

    # Valor que determina la división.
    umbral: float | None = None

    # Reducción de impureza obtenida.
    ganancia: float = 0.0

    # Referencias hacia los nodos hijos.
    izquierdo: Nodo | None = None
    derecho: Nodo | None = None

    @property
    def es_hoja(self):
        """
        Determina si el nodo es terminal.
        """

        return (
            self.izquierdo is None
            and self.derecho is None
        )


# ==========================================================
# 3. CLASE PRINCIPAL DEL MODELO
# ==========================================================

class ArbolDecisionPropio:
    """
    Árbol de decisión para clasificación.

    Implementación propia basada en divisiones binarias
    y reducción de impureza mediante Gini o entropía.
    """

    def __init__(
        self,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=None
    ):

        # Verificar que el criterio sea válido.
        if criterion not in ("gini", "entropy"):
            raise ValueError(
                "El criterio debe ser gini o entropy."
            )

        # Almacenar los hiperparámetros del modelo.
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state


    # ======================================================
    # 4. PROPORCIONES DE LAS CLASES
    # ======================================================

    @staticmethod
    def _proporciones(y):
        """
        Calcula las proporciones de las clases presentes.

        p_k = frecuencia de la clase k / total de muestras
        """

        y = np.asarray(y)

        # Validar que exista un vector no vacío.
        if y.ndim != 1 or y.size == 0:
            raise ValueError(
                "Se requiere un vector de etiquetas no vacio."
            )

        # Obtener las frecuencias de las clases.
        _, frecuencias = np.unique(
            y,
            return_counts=True
        )

        # Convertir las frecuencias en proporciones.
        return frecuencias / y.size


    # ======================================================
    # 5. IMPUREZA DE GINI
    # ======================================================

    @staticmethod
    def _gini(y):
        """
        Calcula la impureza de Gini.

        G = 1 - suma(p_k ** 2)

        Un valor de cero representa un nodo puro.
        """

        p = ArbolDecisionPropio._proporciones(y)

        return float(
            1.0 - np.sum(p ** 2)
        )


    # ======================================================
    # 6. ENTROPÍA
    # ======================================================

    @staticmethod
    def _entropy(y):
        """
        Calcula la entropía de Shannon.

        H = -suma(p_k * log2(p_k))

        Se consideran las clases presentes en el nodo,
        por lo que no se calcula el logaritmo de cero.
        """

        p = ArbolDecisionPropio._proporciones(y)

        return float(
            -np.sum(p * np.log2(p))
        )


    # ======================================================
    # 7. SELECCIÓN DEL CRITERIO DE IMPUREZA
    # ======================================================

    def _impurity(self, y):
        """
        Aplica el criterio configurado en el constructor.
        """

        if self.criterion == "gini":
            return self._gini(y)

        return self._entropy(y)


    # ======================================================
    # 8. REDUCCIÓN DE IMPUREZA
    # ======================================================

    def _information_gain(
        self,
        y,
        y_left,
        y_right
    ):
        """
        Calcula la reducción de impureza producida
        por una división binaria.

        Ganancia = Impureza padre
                   - Impureza ponderada de los hijos
        """

        # Número de muestras del padre y los hijos.
        n = len(y)
        n_left = len(y_left)
        n_right = len(y_right)

        # Una división válida no genera hijos vacíos
        # y debe conservar el total de observaciones.
        if (
            n_left == 0
            or n_right == 0
            or n_left + n_right != n
        ):
            raise ValueError(
                "La division debe tener dos hijos no vacios "
                "y conservar el total de muestras."
            )

        # Impureza del nodo padre.
        impureza_padre = self._impurity(y)

        # Impureza ponderada de los nodos hijos.
        impureza_hijos = (
            (n_left / n) * self._impurity(y_left)
            +
            (n_right / n) * self._impurity(y_right)
        )

        # Reducción de impureza.
        return impureza_padre - impureza_hijos

    # ======================================================
    # 9. GENERACIÓN DE DIVISIONES CANDIDATAS
    # ======================================================

    def _candidate_splits(self, X, y):
        """
        Evalúa las divisiones binarias posibles para
        cada característica del conjunto de datos.

        Retorna una lista de diccionarios con información
        sobre cada división válida.
        """

        # Convertir los datos a arreglos de NumPy.
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        # Validar las dimensiones de entrada.
        if (
            X.ndim != 2
            or y.ndim != 1
            or len(y) == 0
            or X.shape[0] != len(y)
            or X.shape[1] == 0
        ):
            raise ValueError(
                "Las dimensiones de X e y no son validas."
            )

        # Evitar características con valores NaN o infinitos.
        if not np.isfinite(X).all():
            raise ValueError(
                "Las caracteristicas deben contener "
                "valores numericos finitos."
            )

        candidatos = []

        # Recorrer todas las características.
        for variable in range(X.shape[1]):

            # Obtener los valores únicos y ordenados.
            valores = np.unique(X[:, variable])

            # Recorrer pares de valores consecutivos.
            for a, b in zip(valores[:-1], valores[1:]):

                # Calcular el punto medio.
                # Esta expresión evita desbordamientos
                # al sumar números muy grandes.
                umbral = float(a / 2.0 + b / 2.0)

                # Corrección ante casos extremos de
                # precisión de punto flotante.
                if not a <= umbral < b:
                    umbral = float(a)

                # Identificar las muestras del nodo izquierdo.
                mascara = X[:, variable] <= umbral

                # Separar las etiquetas de los nodos hijos.
                y_left = y[mascara]
                y_right = y[~mascara]

                # Verificar el mínimo de muestras por hoja.
                if (
                    len(y_left) < self.min_samples_leaf
                    or len(y_right) < self.min_samples_leaf
                ):
                    continue

                # Calcular la reducción de impureza.
                ganancia = self._information_gain(
                    y,
                    y_left,
                    y_right
                )

                # Registrar la información de la división.
                candidatos.append({
                    "variable": variable,
                    "umbral": umbral,
                    "n_izquierdo": len(y_left),
                    "n_derecho": len(y_right),
                    "impureza_izquierda": self._impurity(
                        y_left
                    ),
                    "impureza_derecha": self._impurity(
                        y_right
                    ),
                    "ganancia": ganancia
                })

        return candidatos


    # ======================================================
    # 10. BÚSQUEDA DE LA MEJOR DIVISIÓN
    # ======================================================

    def _best_split(self, X, y):
        """
        Selecciona la división válida que produce
        la mayor reducción de impureza.

        Si ninguna división mejora la impureza,
        retorna None.
        """

        # Obtener todas las divisiones válidas.
        candidatos = self._candidate_splits(X, y)

        mejor = None

        # Tolerancia para evitar problemas causados
        # por la precisión de punto flotante.
        tolerancia = 1e-12

        # Evaluar cada división candidata.
        for candidato in candidatos:

            # Descartar divisiones sin mejora positiva.
            if candidato["ganancia"] <= tolerancia:
                continue

            # Registrar el primer candidato válido
            # o reemplazarlo si encontramos uno mejor.
            if (
                mejor is None
                or candidato["ganancia"]
                > mejor["ganancia"] + tolerancia
            ):
                mejor = candidato

        return mejor
