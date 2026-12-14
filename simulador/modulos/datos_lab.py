"""Preparación común para los seis módulos."""
import numpy as np
from datos.generar_datos import cargar_iris, generar_lunas, dividir_datos
from src.modelo_propio import ArbolDecisionPropio

X_MANUAL = np.array([[1,2],[2,1],[3,2],[4,2],[5,1],[6,1]])
Y_MANUAL = np.array([0,0,0,1,0,1])


def preparar(dataset, n, ruido, semilla, columnas=(2,3), ruido_etiquetas=0):
    if dataset == 'Iris':
        X,y,nombres,clases = cargar_iris()
        X = X[:, list(columnas)]
        nombres = [nombres[i] for i in columnas]
    else:
        X,y,nombres,clases = generar_lunas(n_samples=n, noise=ruido, random_state=semilla)
    Xtr,Xte,ytr,yte = dividir_datos(X,y,random_state=semilla)
    y_original = ytr.copy(); ytr = ytr.copy()
    rng = np.random.default_rng(semilla)
    indices = rng.permutation(len(ytr))[:round(len(ytr)*ruido_etiquetas/100)]
    if len(indices):
        ytr[indices] = (ytr[indices] + rng.integers(1,len(clases),len(indices))) % len(clases)
    return X,y,nombres,clases,Xtr,Xte,ytr,yte,y_original


def entrenar(X,y,criterio,profundidad,min_split,min_leaf):
    return ArbolDecisionPropio(criterion=criterio,max_depth=profundidad,
                              min_samples_split=min_split,min_samples_leaf=min_leaf).fit(X,y)
