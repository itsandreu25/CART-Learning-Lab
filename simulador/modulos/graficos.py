"""Visualizaciones del modelo propio; no entrena clasificadores externos."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

COLORES = ['#286EA8', '#D87938', '#27856C']


def dispersion(X, y, nombres, clases, columnas=(0, 1)):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    i, j = columnas
    for k in np.unique(y):
        ax.scatter(X[y == k, i], X[y == k, j], color=COLORES[int(k)],
                   label=clases[int(k)], s=30, alpha=.8, edgecolors='white', linewidths=.4)
    ax.set(xlabel=nombres[i], ylabel=nombres[j], title='Distribución de observaciones')
    ax.legend(); ax.grid(alpha=.15); fig.tight_layout()
    return fig


def frontera(modelo, X, y, nombres, clases, nivel, X_test=None, y_test=None, punto=None):
    """Modelo entrenado con exactamente dos variables; no usa proyecciones ocultas."""
    todos = X if X_test is None else np.vstack([X, X_test])
    minimo = todos.min(axis=0); maximo = todos.max(axis=0)
    margen = np.maximum((maximo-minimo)*.08, .1)
    minimo -= margen; maximo += margen
    if punto is not None:
        minimo = np.minimum(minimo, np.asarray(punto)-margen)
        maximo = np.maximum(maximo, np.asarray(punto)+margen)
    xx, yy = np.meshgrid(np.linspace(minimo[0], maximo[0], 140), np.linspace(minimo[1], maximo[1], 140))
    rejilla = np.c_[xx.ravel(), yy.ravel()]
    pred = modelo.predict_nivel(rejilla, nivel).reshape(xx.shape)
    # Clases numéricas consecutivas en los datasets de esta aplicación.
    cmap = ListedColormap(COLORES[:len(clases)])
    limites = np.arange(len(clases)+1)-.5
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.contourf(xx, yy, pred, levels=limites, cmap=cmap, alpha=.19)
    # Las divisiones exactas se dibujan dentro de la región de su nodo.
    registros = {n['ruta']:n for n in modelo.nodos_por_nivel(nivel)}
    def limites_nodo(ruta, lo, hi):
        n = registros[ruta]
        if n['es_hoja']:
            return
        j, t = n['variable'], n['umbral']
        if j == 0:
            ax.plot([t,t], [lo[1],hi[1]], color='#24384b', lw=1, ls='--')
        else:
            ax.plot([lo[0],hi[0]], [t,t], color='#24384b', lw=1, ls='--')
        hi_i = hi.copy(); hi_i[j] = t
        lo_d = lo.copy(); lo_d[j] = t
        limites_nodo(ruta+'I', lo.copy(), hi_i)
        limites_nodo(ruta+'D', lo_d, hi.copy())
    limites_nodo('R', minimo.copy(), maximo.copy())
    for k in range(len(clases)):
        ax.scatter(*X[y==k].T, s=20, color=COLORES[k], alpha=.65, label=clases[k])
        if X_test is not None:
            ax.scatter(*X_test[y_test==k].T, s=35, marker='x', color=COLORES[k], linewidths=1.2)
    if punto is not None:
        ax.scatter(*punto, marker='*', s=180, color='#152b40', edgecolor='white', label='Punto consultado', zorder=5)
    ax.set(xlim=(minimo[0],maximo[0]), ylim=(minimo[1],maximo[1]), xlabel=nombres[0], ylabel=nombres[1], title=f'Frontera de decisión · nivel {nivel}')
    if X_test is not None:
        h, l = ax.get_legend_handles_labels(); h += [Line2D([],[],marker='x',ls='',color='#334155')]; l += ['Muestra de prueba']; ax.legend(h,l,fontsize=8)
    else: ax.legend(fontsize=8)
    fig.tight_layout(); return fig


def arbol(modelo, nombres, clases, nivel, camino=()):
    """Ubica las hojas de izquierda a derecha y centra sus padres."""
    nodos = {n['ruta']:n for n in modelo.nodos_por_nivel(nivel)}
    posiciones = {}; contador = 0
    def ubicar(r):
        nonlocal contador
        n = nodos[r]
        if n['es_hoja']:
            x = contador; contador += 1
        else:
            x = (ubicar(r+'I')+ubicar(r+'D'))/2
        posiciones[r] = (x, -n['profundidad']); return x
    ubicar('R')
    fig, ax = plt.subplots(figsize=(max(7, min(32, contador*2.35)), max(3, 1.65*(nivel+1))))
    for r,n in nodos.items():
        if r != 'R':
            x,y = posiciones[r]; xp,yp = posiciones[r[:-1]]
            resaltado = r in camino and r[:-1] in camino
            ax.plot([xp,x],[yp,y],color='#27856C' if resaltado else '#8795a4',lw=2.6 if resaltado else 1, zorder=1)
            ax.text((x+xp)/2,(y+yp)/2,'Sí' if r[-1]=='I' else 'No',fontsize=8,ha='center',bbox=dict(fc='white',ec='none',pad=1))
    for r,n in nodos.items():
        x,y = posiciones[r]; k = int(n['prediccion'])
        titulo = (f"Clase: {clases[k]}" if n['es_hoja'] else f"X{n['variable']+1} ≤ {n['umbral']:.4g}")
        detalle = ' (temporal)' if n['es_hoja'] and not n['hoja_original'] else ''
        texto = f"{r}{detalle}\n{titulo}\nn={n['n_muestras']} | I={n['impureza']:.3f}"
        ax.text(x,y,texto,ha='center',va='center',fontsize=9,color='#142F46',zorder=3,
                bbox=dict(boxstyle='round,pad=.45',fc=COLORES[k]+'24' if n['es_hoja'] else '#edf2f7',ec='#27856C' if r in camino else COLORES[k],lw=2 if r in camino else 1))
    ax.set(xlim=(-.75,max(.75,contador-.25)),ylim=(-nivel-.65,.65)); ax.axis('off')
    fig.tight_layout(); return fig
