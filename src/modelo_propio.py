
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

    # ======================================================
    # 11. VALIDACIÓN DE HIPERPARÁMETROS
    # ======================================================

    def _validate_hyperparameters(self):
        """
        Comprueba que los hiperparámetros tengan
        valores válidos antes de entrenar el modelo.
        """

        if self.criterion not in ("gini", "entropy"):
            raise ValueError(
                "El criterio debe ser gini o entropy."
            )

        parametros = [
            ("max_depth", self.max_depth, 0),
            ("min_samples_split", self.min_samples_split, 2),
            ("min_samples_leaf", self.min_samples_leaf, 1)
        ]

        for nombre, valor, minimo in parametros:

            # None significa profundidad sin límite.
            if nombre == "max_depth" and valor is None:
                continue

            if (
                isinstance(valor, (bool, np.bool_))
                or not isinstance(valor, (int, np.integer))
                or valor < minimo
            ):
                raise ValueError(
                    f"{nombre} debe ser un entero "
                    f"mayor o igual que {minimo}."
                )

        # Validar la semilla aleatoria.
        if self.random_state is not None:

            if (
                isinstance(
                    self.random_state, (bool, np.bool_)
                )
                or not isinstance(
                    self.random_state, (int, np.integer)
                )
                or self.random_state < 0
            ):
                raise ValueError(
                    "random_state debe ser un entero "
                    "no negativo o None."
                )


    # ======================================================
    # 12. CREACIÓN DE UN NODO
    # ======================================================

    def _create_leaf(self, y, profundidad):
        """
        Crea un nodo inicialmente terminal.

        Calcula la clase mayoritaria, las probabilidades,
        la impureza y el número de muestras.

        Posteriormente, este nodo puede convertirse
        en un nodo interno si existe una división válida.
        """

        # Contar las muestras de cada clase.
        frecuencias = np.bincount(
            y,
            minlength=len(self.classes_)
        )

        # Calcular las probabilidades de cada clase.
        probabilidades = frecuencias / len(y)

        # Identificar el índice de la clase mayoritaria.
        prediccion = int(np.argmax(frecuencias))

        # Crear y devolver el nodo.
        return Nodo(
            prediccion=prediccion,
            probabilidades=probabilidades,
            impureza=self._impurity(y),
            n_muestras=len(y),
            profundidad=profundidad
        )


    # ======================================================
    # 13. CONSTRUCCIÓN RECURSIVA DEL ÁRBOL
    # ======================================================

    def _grow_tree(
        self,
        X,
        y,
        profundidad=0,
        ruta="R"
    ):
        """
        Construye recursivamente el árbol de decisión.

        Cada llamada trabaja con un subconjunto de datos
        y decide si debe crear una hoja o dividir el nodo.

        R: raíz.
        I: rama izquierda.
        D: rama derecha.
        """

        # Crear el nodo con la información disponible.
        nodo = self._create_leaf(y, profundidad)

        # --------------------------------------------------
        # CRITERIO 1: NODO PURO
        # --------------------------------------------------

        if np.count_nonzero(nodo.probabilidades) == 1:
            return nodo

        # --------------------------------------------------
        # CRITERIO 2: PROFUNDIDAD MÁXIMA
        # --------------------------------------------------

        if (
            self.max_depth is not None
            and profundidad >= self.max_depth
        ):
            return nodo

        # --------------------------------------------------
        # CRITERIO 3: MÍNIMO DE MUESTRAS PARA DIVIDIR
        # --------------------------------------------------

        if len(y) < self.min_samples_split:
            return nodo

        # --------------------------------------------------
        # CRITERIO 4: MÍNIMO DE MUESTRAS POR HOJA
        # --------------------------------------------------

        if len(y) < 2 * self.min_samples_leaf:
            return nodo

        # --------------------------------------------------
        # BÚSQUEDA DE LA MEJOR DIVISIÓN
        # --------------------------------------------------

        mejor = self._best_split(X, y)

        # CRITERIO 5: NO EXISTE UNA DIVISIÓN VÁLIDA.
        if mejor is None:
            return nodo

        # --------------------------------------------------
        # CONVERTIR EL NODO EN UN NODO INTERNO
        # --------------------------------------------------

        nodo.variable = mejor["variable"]
        nodo.umbral = mejor["umbral"]
        nodo.ganancia = mejor["ganancia"]

        # Separar las observaciones.
        mascara = X[:, nodo.variable] <= nodo.umbral

        # --------------------------------------------------
        # REGISTRO INICIAL DEL ENTRENAMIENTO
        # --------------------------------------------------

        self.historial_.append({
            "ruta": ruta,
            "profundidad": profundidad,
            "n_muestras": len(y),
            **mejor
        })

        # --------------------------------------------------
        # CONSTRUCCIÓN DEL SUBÁRBOL IZQUIERDO
        # --------------------------------------------------

        nodo.izquierdo = self._grow_tree(
            X[mascara],
            y[mascara],
            profundidad + 1,
            ruta + "I"
        )

        # --------------------------------------------------
        # CONSTRUCCIÓN DEL SUBÁRBOL DERECHO
        # --------------------------------------------------

        nodo.derecho = self._grow_tree(
            X[~mascara],
            y[~mascara],
            profundidad + 1,
            ruta + "D"
        )

        # Devolver el nodo con sus respectivos hijos.
        return nodo


    # ======================================================
    # 14. ENTRENAMIENTO DEL MODELO
    # ======================================================

    def fit(self, X, y):
        """
        Entrena el árbol de decisión.

        Parámetros:
            X: matriz de características.
            y: vector de etiquetas.

        Retorna:
            La instancia del modelo entrenado.
        """

        # Validar los hiperparámetros.
        self._validate_hyperparameters()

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

        # Verificar que no existan NaN o infinitos.
        if not np.isfinite(X).all():
            raise ValueError(
                "X debe contener valores numericos finitos."
            )

        # Validar las etiquetas numéricas.
        if (
            y.dtype.kind in "biuf"
            and not np.isfinite(y).all()
        ):
            raise ValueError(
                "Las etiquetas deben ser finitas."
            )

        # Admitir etiquetas numéricas o textuales.
        if y.dtype.kind not in "biufUS":
            raise ValueError(
                "Las etiquetas deben ser numericas "
                "o cadenas de texto."
            )

        # Identificar las clases y codificar las etiquetas.
        self.classes_, y_codificado = np.unique(
            y,
            return_inverse=True
        )

        # Registrar el número de características.
        self.n_features_in_ = X.shape[1]

        # Reiniciar el historial en cada entrenamiento.
        self.historial_ = []

        # Construir el árbol comenzando por la raíz.
        self.tree_ = self._grow_tree(
            X,
            y_codificado,
            profundidad=0
        )

        # Calcular las estadísticas y el historial
        # por niveles del árbol entrenado.
        self._actualizar_estadisticas()

        return self

    # ======================================================
    # 15. VALIDACIÓN DE LOS DATOS DE PREDICCIÓN
    # ======================================================

    def _validate_X_predict(self, X):
        """
        Valida las observaciones que se desean clasificar.

        Comprueba que el modelo esté entrenado y que
        las características sean compatibles con las
        utilizadas durante el entrenamiento.
        """

        # Verificar que exista un árbol entrenado.
        if not hasattr(self, "tree_"):
            raise RuntimeError(
                "El modelo debe entrenarse mediante fit() "
                "antes de realizar predicciones."
            )

        # Convertir los datos en una matriz numérica.
        X = np.asarray(X, dtype=float)

        # Comprobar las dimensiones de entrada.
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError(
                "X debe ser una matriz bidimensional "
                "con al menos una observacion."
            )

        # Verificar el número de características.
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Se esperaban {self.n_features_in_} "
                f"caracteristicas, pero se recibieron "
                f"{X.shape[1]}."
            )

        # Rechazar valores faltantes o infinitos.
        if not np.isfinite(X).all():
            raise ValueError(
                "X debe contener valores numericos finitos."
            )

        return X

    # ======================================================
    # 16. RECORRIDO DEL ÁRBOL Y REGISTRO DE LA RUTA
    # ======================================================

    def _ruta_nodos(self, x, nivel=None):
        """
        Recorre los nodos visitados por una observación.

        Permite detener el recorrido en un nivel
        determinado para visualizar árboles parciales.
        """

        nodo = self.tree_
        ruta = "R"

        while True:

            # Entregar el nodo y su identificador.
            yield ruta, nodo

            # Detenerse en una hoja o en el nivel indicado.
            if nodo.es_hoja or (
                nivel is not None
                and nodo.profundidad >= nivel
            ):
                return

            if nodo.variable is None or nodo.umbral is None:
                raise RuntimeError(
                    "Nodo interno invalido."
                )

            # Evaluar la condición aprendida.
            if x[nodo.variable] <= nodo.umbral:

                siguiente = nodo.izquierdo
                ruta += "I"

            else:

                siguiente = nodo.derecho
                ruta += "D"

            if siguiente is None:
                raise RuntimeError(
                    "Estructura del arbol invalida."
                )

            nodo = siguiente


    def _traverse_tree(self, x, nivel=None):
        """
        Devuelve el último nodo alcanzado durante
        el recorrido de una observación.
        """

        for _, nodo in self._ruta_nodos(x, nivel):
            pass

        return nodo

    # ======================================================
    # 17. PREDICCIÓN DE CLASES
    # ======================================================

    def predict(self, X):
        """
        Predice la clase de cada observación.

        Parámetros:
            X: matriz de características.

        Retorna:
            Vector con las etiquetas originales
            de las clases predichas.
        """

        # Validar los datos.
        X = self._validate_X_predict(X)

        # Obtener el índice de la clase mayoritaria
        # en la hoja alcanzada por cada observación.
        indices = np.array([
            self._traverse_tree(x).prediccion
            for x in X
        ], dtype=int)

        # Recuperar las etiquetas originales.
        return self.classes_[indices]


    # ======================================================
    # 18. PREDICCIÓN DE PROBABILIDADES
    # ======================================================

    def predict_proba(self, X):
        """
        Calcula las probabilidades de pertenencia
        a cada clase para cada observación.

        Retorna:
            Matriz de dimensiones:

            número de observaciones x número de clases.

        Las columnas respetan el orden de self.classes_.
        """

        # Validar los datos.
        X = self._validate_X_predict(X)

        # Recuperar las probabilidades almacenadas
        # en las hojas alcanzadas.
        probabilidades = [
            self._traverse_tree(x).probabilidades
            for x in X
        ]

        # Construir la matriz de probabilidades.
        return np.vstack(probabilidades)

    # ======================================================
    # 19. RECORRIDO DE TODOS LOS NODOS
    # ======================================================

    def _recorrer_nodos(self):
        """
        Recorre todos los nodos del árbol utilizando
        una pila y entrega la ruta de cada nodo.
        """

        pila = [("R", self.tree_)]

        while pila:

            ruta, nodo = pila.pop()

            yield ruta, nodo

            if not nodo.es_hoja:

                # Incorporar primero el hijo derecho
                # para visitar antes el izquierdo.
                pila.append((
                    ruta + "D",
                    nodo.derecho
                ))

                pila.append((
                    ruta + "I",
                    nodo.izquierdo
                ))


    # ======================================================
    # 20. ESTADÍSTICAS DEL ÁRBOL
    # ======================================================

    def _actualizar_estadisticas(self):
        """
        Calcula los atributos estructurales,
        la importancia de características y el
        historial del árbol por niveles.
        """

        nodos = list(self._recorrer_nodos())

        # Número total de nodos.
        self.n_nodes_ = len(nodos)

        # Número de hojas.
        self.n_leaves_ = sum(
            nodo.es_hoja
            for _, nodo in nodos
        )

        # Profundidad real alcanzada.
        self.depth_ = max(
            nodo.profundidad
            for _, nodo in nodos
        )

        # Número de nodos internos.
        self.n_internal_nodes_ = (
            self.n_nodes_ - self.n_leaves_
        )

        # --------------------------------------------------
        # IMPORTANCIA DE CARACTERÍSTICAS
        # --------------------------------------------------

        importancia = np.zeros(
            self.n_features_in_
        )

        total_muestras = self.tree_.n_muestras

        for _, nodo in nodos:

            if not nodo.es_hoja:

                contribucion = (
                    nodo.n_muestras / total_muestras
                ) * nodo.ganancia

                importancia[nodo.variable] += (
                    contribucion
                )

        # Normalizar las importancias.
        total = importancia.sum()

        if total > 0:

            importancia = importancia / total

        self.feature_importances_ = importancia

        # --------------------------------------------------
        # HISTORIAL DEL CRECIMIENTO POR NIVELES
        # --------------------------------------------------

        self.historial_niveles_ = [
            self.nodos_por_nivel(nivel)
            for nivel in range(self.depth_ + 1)
        ]


    # ======================================================
    # 21. VALIDACIÓN DEL NIVEL DEL ÁRBOL
    # ======================================================

    def _validar_nivel(self, nivel):
        """
        Comprueba que el nivel solicitado exista
        dentro del árbol entrenado.
        """

        if not hasattr(self, "tree_"):

            raise RuntimeError(
                "Entrenar el modelo primero."
            )

        if (
            isinstance(nivel, (bool, np.bool_))
            or not isinstance(nivel, (int, np.integer))
            or not 0 <= nivel <= self.depth_
        ):

            raise ValueError(
                "Nivel fuera del rango del arbol."
            )


    # ======================================================
    # 22. REPRESENTACIÓN DEL ÁRBOL POR NIVELES
    # ======================================================

    def nodos_por_nivel(self, nivel):
        """
        Devuelve la estructura del árbol visible
        hasta una profundidad determinada.

        Los nodos que alcanzan el nivel indicado
        se representan como hojas temporales.
        """

        self._validar_nivel(nivel)

        registros = []

        for ruta, nodo in self._recorrer_nodos():

            # No incluir nodos de niveles posteriores.
            if nodo.profundidad > nivel:
                continue

            # Determinar si el nodo es terminal
            # en la representación seleccionada.
            terminal = (
                nodo.es_hoja
                or nodo.profundidad == nivel
            )

            registros.append({

                "ruta": ruta,

                "profundidad": nodo.profundidad,

                "n_muestras": nodo.n_muestras,

                "impureza": nodo.impureza,

                "prediccion": self.classes_[
                    nodo.prediccion
                ].item(),

                "probabilidades": (
                    nodo.probabilidades.tolist()
                ),

                "es_hoja": terminal,

                "hoja_original": nodo.es_hoja,

                "variable": (
                    None
                    if terminal
                    else nodo.variable
                ),

                "umbral": (
                    None
                    if terminal
                    else nodo.umbral
                ),

                "ganancia": (
                    0.0
                    if terminal
                    else nodo.ganancia
                )

            })

        return registros


    # ======================================================
    # 23. PROBABILIDADES EN UN NIVEL INTERMEDIO
    # ======================================================

    def predict_proba_nivel(self, X, nivel):
        """
        Calcula las probabilidades considerando
        únicamente los niveles seleccionados.
        """

        X = self._validate_X_predict(X)

        self._validar_nivel(nivel)

        return np.vstack([

            self._traverse_tree(
                x, nivel
            ).probabilidades

            for x in X

        ])


    # ======================================================
    # 24. PREDICCIONES EN UN NIVEL INTERMEDIO
    # ======================================================

    def predict_nivel(self, X, nivel):
        """
        Clasifica observaciones utilizando una
        representación parcial del árbol.
        """

        probabilidades = self.predict_proba_nivel(
            X,
            nivel
        )

        indices = np.argmax(
            probabilidades,
            axis=1
        )

        return self.classes_[indices]


    # ======================================================
    # 25. CONTEO DE PARÁMETROS APRENDIDOS
    # ======================================================

    def contar_parametros(self):
        """
        Contabiliza los elementos de decisión
        y grados de libertad de las probabilidades.

        Convención:
            P = 2I + L(K - 1)
        """

        if not hasattr(self, "tree_"):

            raise RuntimeError(
                "Entrenar el modelo primero."
            )

        I = self.n_internal_nodes_
        L = self.n_leaves_
        K = len(self.classes_)

        variables_y_umbrales = 2 * I

        grados_probabilidades = L * (K - 1)

        return {

            "nodos_internos": I,

            "hojas": L,

            "clases": K,

            "variables_y_umbrales": (
                variables_y_umbrales
            ),

            "grados_libertad_probabilidades": (
                grados_probabilidades
            ),

            "total": (
                variables_y_umbrales
                + grados_probabilidades
            )

        }


    # ======================================================
    # 26. EXPLICACIÓN DE UNA PREDICCIÓN
    # ======================================================

    def explicar_prediccion(self, x):
        """
        Explica el recorrido de una observación
        desde la raíz hasta la hoja alcanzada.

        Recibe una sola observación.
        """

        x = self._validate_X_predict([x])[0]

        pasos = []

        for ruta, nodo in self._ruta_nodos(x):

            # Cuando se alcanza una hoja,
            # devolver la explicación completa.
            if nodo.es_hoja:

                return {

                    "pasos": pasos,

                    "hoja": ruta,

                    "clase": self.classes_[
                        nodo.prediccion
                    ].item(),

                    "probabilidades": (
                        nodo.probabilidades.tolist()
                    )

                }

            valor = float(x[nodo.variable])

            rama = (

                "izquierda"

                if valor <= nodo.umbral

                else "derecha"

            )

            pasos.append({

                "ruta": ruta,

                "variable": nodo.variable,

                "valor": valor,

                "umbral": nodo.umbral,

                "rama": rama

            })


    # ======================================================
    # 27. EXPORTACIÓN DE REGLAS DE DECISIÓN
    # ======================================================

    def exportar_reglas(self):
        """
        Construye una regla de decisión para
        cada hoja del árbol entrenado.
        """

        if not hasattr(self, "tree_"):

            raise RuntimeError(
                "Entrenar el modelo primero."
            )

        condiciones = {"R": []}

        reglas = []

        for ruta, nodo in self._recorrer_nodos():

            if nodo.es_hoja:

                reglas.append({

                    "ruta": ruta,

                    "condiciones": condiciones[ruta],

                    "clase": self.classes_[
                        nodo.prediccion
                    ].item(),

                    "probabilidades": (
                        nodo.probabilidades.tolist()
                    ),

                    "n_muestras": nodo.n_muestras

                })

            else:

                variable = f"X{nodo.variable + 1}"

                umbral = repr(float(nodo.umbral))

                # Condición para la rama izquierda.
                condiciones[ruta + "I"] = (

                    condiciones[ruta]

                    + [f"{variable} <= {umbral}"]

                )

                # Condición para la rama derecha.
                condiciones[ruta + "D"] = (

                    condiciones[ruta]

                    + [f"{variable} > {umbral}"]

                )

        return reglas
