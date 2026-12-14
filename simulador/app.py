"""CART Learning Lab: interfaz didáctica para ArbolDecisionPropio."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
from src.modelo_propio import ArbolDecisionPropio
from simulador.modulos.datos_lab import preparar, entrenar, X_MANUAL, Y_MANUAL
from simulador.modulos.graficos import dispersion, frontera, arbol

st.set_page_config(page_title='CART Learning Lab', page_icon='🌳', layout='wide')
st.markdown('<style>'+ (RAIZ/'simulador/recursos/estilo.css').read_text(encoding='utf-8') +'</style>', unsafe_allow_html=True)
st.markdown('<div class="lab-header"><small>ESPOCH · BASE DE CONOCIMIENTO · GRUPO 1</small><h1>CART Learning Lab</h1><p>Laboratorio interactivo de árboles de decisión · Implementación propia</p></div>',unsafe_allow_html=True)

TABLAS = RAIZ/'resultados/tablas'
VERIFICACION = RAIZ/'resultados/verificacion'


def mostrar(fig):
    st.pyplot(fig)
    plt.close(fig)


def csv_local(ruta):
    if not ruta.is_file():
        st.warning(f'No se encontró {ruta.relative_to(RAIZ)}. Ejecuta la fase correspondiente.')
        return None
    return pd.read_csv(ruta)


def descargar(tabla, nombre, clave):
    st.download_button('Descargar CSV', tabla.to_csv(index=False).encode('utf-8-sig'), nombre, 'text/csv', key=clave)


def indicadores(modelo, Xtr,ytr,Xte,yte,nivel):
    pred = modelo.predict_nivel(Xte,nivel)
    tr = accuracy_score(ytr,modelo.predict_nivel(Xtr,nivel))
    te = accuracy_score(yte,pred)
    nodos = modelo.nodos_por_nivel(nivel)
    c = st.columns(5)
    c[0].metric('Accuracy entrenamiento',f'{tr:.1%}')
    c[1].metric('Accuracy prueba',f'{te:.1%}')
    c[2].metric('F1 macro prueba',f'{f1_score(yte,pred,average="macro",zero_division=0):.1%}')
    c[3].metric('Nodos visibles',len(nodos))
    c[4].metric('Hojas visibles',sum(n['es_hoja'] for n in nodos))


@st.cache_data(show_spinner=False)
def cargar_configuracion(dataset,n,ruido,semilla,columnas,ruido_etiquetas):
    return preparar(dataset,n,ruido,semilla,columnas,ruido_etiquetas)


@st.cache_resource(show_spinner=False)
def modelo_cache(X,y,criterio,profundidad,min_split,min_leaf):
    # Los modelos en caché se consultan, nunca se modifican después de fit.
    return entrenar(X,y,criterio,profundidad,min_split,min_leaf)


modulo = st.sidebar.radio('Módulos', ['01 · Exploración de datos','02 · Laboratorio matemático','03 · Entrenamiento interactivo','04 · Laboratorio experimental','05 · Predicción explicable','06 · Verificación del modelo'])
st.sidebar.caption('El clasificador, las probabilidades y las reglas proceden de src/modelo_propio.py.')

if modulo[:2] in ('01','03','04','05'):
    st.sidebar.subheader('Datos para demostraciones en vivo')
    dataset = st.sidebar.selectbox('Dataset', ['Make Moons','Iris'])
    semilla = st.sidebar.selectbox('Semilla', [42,123,202,340,999])
    if dataset == 'Make Moons':
        n = st.sidebar.slider('Observaciones',100,500,300,50)
        ruido = st.sidebar.slider('Ruido en características',0.,.50,.20,.05)
        columnas=(0,1)
    else:
        n,ruido=150,0.
        opciones=['Longitud del sépalo','Ancho del sépalo','Longitud del pétalo','Ancho del pétalo']
        i=st.sidebar.selectbox('Variable X1',range(4),index=2,format_func=lambda x:opciones[x])
        restantes=[j for j in range(4) if j!=i]
        j=st.sidebar.selectbox('Variable X2',restantes,index=restantes.index(3) if 3 in restantes else 0,format_func=lambda x:opciones[x])
        columnas=(i,j)
        st.sidebar.caption('Iris se entrena aquí con dos variables para dibujar su frontera exacta. Los experimentos guardados utilizaron las cuatro.')
    ruido_etiquetas=st.sidebar.slider('Etiquetas de entrenamiento alteradas (%)',0,20,0,5)
    X,y,nombres,clases,Xtr,Xte,ytr,yte,y_original=cargar_configuracion(dataset,n,ruido,semilla,columnas,ruido_etiquetas)

if modulo[:2] in ('03','05'):
    st.sidebar.subheader('Hiperparámetros CART')
    criterio=st.sidebar.radio('Criterio', ['gini','entropy'],format_func=lambda c:'Gini' if c=='gini' else 'Entropía')
    profundidad=st.sidebar.slider('Profundidad máxima',0,8,3)
    min_split=st.sidebar.slider('Mínimo para dividir',2,40,2)
    min_leaf=st.sidebar.slider('Mínimo por hoja',1,30,1)
    with st.spinner('Entrenando el modelo propio...'):
        modelo=modelo_cache(Xtr,ytr,criterio,profundidad,min_split,min_leaf)

if modulo.startswith('01'):
    st.header('01 · Exploración de datos')
    c=st.columns(4)
    for col,t,v in zip(c,['Observaciones','Características','Clases','Entrenamiento / prueba'],[len(y),X.shape[1],len(clases),f'{len(ytr)} / {len(yte)}']): col.metric(t,v)
    a,b=st.columns([3,2])
    with a: mostrar(dispersion(X,y,nombres,clases))
    with b:
        st.subheader('Distribución de clases')
        tabla=pd.DataFrame({'Clase':clases,'Total':[int(sum(y==k)) for k in range(len(clases))], 'Entrenamiento original':[int(sum(y_original==k)) for k in range(len(clases))], 'Entrenamiento utilizado':[int(sum(ytr==k)) for k in range(len(clases))], 'Prueba':[int(sum(yte==k)) for k in range(len(clases))]})
        st.dataframe(tabla,hide_index=True)
        st.write(f'Etiquetas alteradas: {int(sum(ytr!=y_original))}. Los datos de prueba conservan sus etiquetas originales.')
    st.subheader('Datos de entrada')
    tabla=pd.DataFrame(X,columns=nombres); tabla['clase']=y
    st.dataframe(tabla,hide_index=True); descargar(tabla,'datos_lab.csv','datos')

elif modulo.startswith('02'):
    st.header('02 · Laboratorio matemático')
    st.subheader('Calculadora de impureza')
    a,b,c=st.columns(3)
    n0=a.number_input('Muestras clase 0',min_value=0,max_value=100,value=4)
    n1=b.number_input('Muestras clase 1',min_value=0,max_value=100,value=2)
    n2=c.number_input('Muestras clase 2',min_value=0,max_value=100,value=0)
    etiquetas=np.repeat(np.arange(3),[n0,n1,n2])
    if len(etiquetas):
        p=np.array([n0,n1,n2])/len(etiquetas)
        st.latex(r'G=1-\sum_k p_k^2\qquad H=-\sum_k p_k\log_2p_k')
        a,b=st.columns(2); a.metric('Gini',f'{ArbolDecisionPropio._gini(etiquetas):.6f}'); b.metric('Entropía',f'{ArbolDecisionPropio._entropy(etiquetas):.6f}')
        st.bar_chart(pd.DataFrame({'Proporción':p},index=['Clase 0','Clase 1','Clase 2']))
    else: st.warning('Introduce al menos una observación.')
    st.divider(); st.subheader('Divisiones candidatas: ejemplo provisional')
    st.caption('Seis observaciones utilizadas en las pruebas de regresión. El ejemplo definitivo del integrante 3 se verificará aparte.')
    tabla=pd.DataFrame(X_MANUAL,columns=['X1','X2']); tabla['Clase']=Y_MANUAL; st.dataframe(tabla,hide_index=True)
    a,b=st.columns(2)
    criterio=a.radio('Criterio de división',['gini','entropy'])
    minimo=b.slider('Mínimo de muestras por hijo',1,4,1)
    m=ArbolDecisionPropio(criterion=criterio,min_samples_leaf=minimo)
    candidatos=m._candidate_splits(X_MANUAL,Y_MANUAL); mejor=m._best_split(X_MANUAL,Y_MANUAL)
    if candidatos:
        tabla=pd.DataFrame(candidatos); tabla['seleccionada']=[r==mejor for r in candidatos]; tabla['variable']=tabla['variable'].map(lambda x:f'X{x+1}')
        st.dataframe(tabla,hide_index=True); descargar(tabla,'divisiones.csv','divisiones')
        if mejor: st.success(f"Mejor división: X{mejor['variable']+1} ≤ {mejor['umbral']:.4g} · ganancia {mejor['ganancia']:.6f}")
        else: st.info('Ninguna división ofrece mejora positiva.')
        indice=st.selectbox('Inspeccionar división',range(len(candidatos)),format_func=lambda i:f"X{candidatos[i]['variable']+1} ≤ {candidatos[i]['umbral']}")
        r=candidatos[indice]; ip=m._impurity(Y_MANUAL)
        st.latex(r'\Delta I=I_P-\left(\frac{n_L}{n_P}I_L+\frac{n_R}{n_P}I_R\right)')
        st.write(f"{ip:.6f} − ({r['n_izquierdo']}/6 × {r['impureza_izquierda']:.6f} + {r['n_derecho']}/6 × {r['impureza_derecha']:.6f}) = {r['ganancia']:.6f}")
        mask=X_MANUAL[:,r['variable']]<=r['umbral']; a,b=st.columns(2); a.write('Etiquetas izquierda: '+str(Y_MANUAL[mask].tolist())); b.write('Etiquetas derecha: '+str(Y_MANUAL[~mask].tolist()))
    else: st.info('No hay divisiones válidas con ese tamaño mínimo.')

elif modulo.startswith('03'):
    st.header('03 · Entrenamiento interactivo')
    st.caption('El nivel 0 representa la raíz. Los niveles intermedios son truncamientos del árbol entrenado, sin reentrenar.')
    nivel=st.select_slider('Nivel visible',options=list(range(modelo.depth_+1)),value=modelo.depth_,key=f'nivel_{modelo.depth_}') if modelo.depth_ else 0
    if not modelo.depth_: st.info('El árbol contiene únicamente la raíz.')
    indicadores(modelo,Xtr,ytr,Xte,yte,nivel)
    st.caption('Accuracy de entrenamiento respecto de las etiquetas utilizadas, incluidas las alteraciones si las activaste.')
    a,b=st.columns([1,1])
    with a: mostrar(frontera(modelo,Xtr,ytr,nombres,clases,nivel,Xte,yte))
    with b:
        tabla=pd.DataFrame(modelo.nodos_por_nivel(nivel))
        st.write(f'X1: {nombres[0]} · X2: {nombres[1]}')
        st.dataframe(tabla[['ruta','profundidad','n_muestras','impureza','prediccion','es_hoja']],hide_index=True)
        ruta=st.selectbox('Inspeccionar nodo',tabla['ruta'].tolist()); fila=tabla.loc[tabla.ruta==ruta].iloc[0]
        st.write('Probabilidades:',dict(zip(clases,fila['probabilidades'])))
        if not fila['es_hoja']: st.write(f"División X{int(fila['variable'])+1} ≤ {fila['umbral']:.6g} · ganancia {fila['ganancia']:.6f}")
    st.subheader('Estructura del árbol')
    if sum(tabla.es_hoja)>24: st.warning('Árbol amplio: reduce el nivel para ver las etiquetas con mayor claridad.')
    mostrar(arbol(modelo,nombres,clases,nivel)); descargar(tabla,'nodos_por_nivel.csv','nodos')
    st.subheader('Importancia del árbol completo'); st.bar_chart(pd.DataFrame({'Importancia':modelo.feature_importances_},index=nombres))
    st.json(modelo.contar_parametros(),expanded=False)

elif modulo.startswith('04'):
    st.header('04 · Laboratorio experimental')
    tab1,tab2=st.tabs(['Resultados oficiales guardados','Comparar dos configuraciones en vivo'])
    with tab1:
        tabla=csv_local(TABLAS/'resultados_resumen.csv')
        if tabla is not None:
            nombres_exp=['Profundidad y sobreajuste','Gini frente a entropía','Ruido en etiquetas','Mínimo por hoja','Estabilidad']
            e=st.selectbox('Experimento',range(1,6),format_func=lambda x:f'{x}. {nombres_exp[x-1]}')
            sub=tabla[tabla.experimento==e]; ds=st.selectbox('Dataset del experimento',sub.dataset.unique().tolist()); sub=sub[sub.dataset==ds].sort_values('orden')
            opciones={'Accuracy prueba':'accuracy_test','Accuracy entrenamiento':'accuracy_train','F1 macro':'f1_macro','Nodos':'nodos','Hojas':'hojas','Tiempo de entrenamiento (ms)':'tiempo_entrenamiento_ms'}
            if e==5: opciones.update({'Desacuerdo':'desacuerdo_predicciones','Cambio de raíz':'cambio_raiz','Distancia de reglas':'distancia_reglas'})
            nombre=st.selectbox('Métrica',list(opciones)); k=opciones[nombre]; fac=1 if k in ('nodos','hojas','tiempo_entrenamiento_ms') else 100
            fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(len(sub)); ax.errorbar(x,sub[k+'_media']*fac,yerr=sub[k+'_de']*fac,marker='o',capsize=5,color='#286EA8'); ax.set_xticks(x,sub.valor.astype(str)); ax.set(ylabel=nombre+(' (%)' if fac==100 else ''),xlabel='Configuración'); ax.grid(alpha=.2); fig.tight_layout(); mostrar(fig)
            st.caption('Media ± desviación estándar muestral; no es intervalo de confianza. Resultados de cinco semillas por configuración, sin reentrenamiento.')
            st.dataframe(sub[['valor',k+'_media',k+'_de','repeticiones']],hide_index=True); descargar(sub,'resumen_experimento.csv','resumen')
    with tab2:
        st.caption('Demostración independiente de los experimentos oficiales: misma partición y etiquetas para A y B. Se cambia una variable.')
        variable=st.radio('Variable a modificar',['Profundidad','Criterio','Mínimo por hoja'],horizontal=True)
        a,b=st.columns(2)
        if variable=='Profundidad': ca=('gini',a.slider('Profundidad A',0,8,2),2,1); cb=('gini',b.slider('Profundidad B',0,8,5),2,1)
        elif variable=='Criterio': ca=('gini',5,2,1); cb=('entropy',5,2,1); a.write('A: Gini'); b.write('B: Entropía')
        else: ca=('gini',None,2,a.slider('Mínimo A',1,20,1)); cb=('gini',None,2,b.slider('Mínimo B',1,20,5))
        filas=[]
        for col,config,et in [(a,ca,'A'),(b,cb,'B')]:
            with col:
                m=modelo_cache(Xtr,ytr,*config); mostrar(frontera(m,Xtr,ytr,nombres,clases,m.depth_,Xte,yte)); filas.append({'Modelo':et,'Accuracy train':accuracy_score(ytr,m.predict(Xtr)),'Accuracy test':accuracy_score(yte,m.predict(Xte)),'Nodos':m.n_nodes_,'Hojas':m.n_leaves_,'Profundidad':m.depth_})
        st.dataframe(pd.DataFrame(filas),hide_index=True)

elif modulo.startswith('05'):
    st.header('05 · Predicción explicable')
    st.caption('Introduce una observación o utiliza la primera muestra de prueba como punto inicial.')
    a,b=st.columns(2)
    x=[a.number_input(nombres[0],value=float(Xte[0,0]),format='%.5f',key=f'p0_{dataset}_{columnas}_{semilla}'),b.number_input(nombres[1],value=float(Xte[0,1]),format='%.5f',key=f'p1_{dataset}_{columnas}_{semilla}')]
    exp=modelo.explicar_prediccion(x)
    st.metric('Clase predicha',clases[int(exp['clase'])]); st.write('Hoja alcanzada:',exp['hoja'])
    st.bar_chart(pd.DataFrame({'Probabilidad empírica':exp['probabilidades']},index=clases))
    st.caption('Probabilidades empíricas de la hoja; no garantizan un acierto.')
    pasos=pd.DataFrame(exp['pasos'])
    if not pasos.empty:
        pasos['caracteristica']=pasos['variable'].map(dict(enumerate(nombres))); st.dataframe(pasos[['ruta','caracteristica','valor','umbral','rama']],hide_index=True)
    else: st.write('La raíz es una hoja; no se evalúan condiciones.')
    camino=[p['ruta'] for p in exp['pasos']]+[exp['hoja']]
    mostrar(frontera(modelo,Xtr,ytr,nombres,clases,modelo.depth_,Xte,yte,punto=x)); mostrar(arbol(modelo,nombres,clases,modelo.depth_,camino))
    with st.expander('Reglas completas del árbol'):
        reglas=pd.DataFrame(modelo.exportar_reglas()); st.dataframe(reglas,hide_index=True); descargar(reglas,'reglas.csv','reglas')

else:
    st.header('06 · Verificación del modelo')
    ruta=VERIFICACION/'resumen_pruebas.json'
    if ruta.exists():
        r=json.loads(ruta.read_text(encoding='utf-8-sig')); c=st.columns(3)
        c[0].metric('Pruebas registradas',r['pruebas_ejecutadas']); c[1].metric('Fallos',r['fallos']); c[2].metric('Errores',r['errores']); st.caption('Reporte de la última ejecución registrada: '+str(r.get('fecha_utc','sin fecha'))+'. No se ejecutan pruebas al abrir esta página.')
    else: st.warning('Ejecuta python -m experimentos.verificar_modelo para generar el reporte.')
    st.subheader('Contraste matemático provisional'); tabla=csv_local(VERIFICACION/'verificacion_manual_provisional.csv')
    if tabla is not None: st.dataframe(tabla,hide_index=True)
    m=entrenar(X_MANUAL,Y_MANUAL,'gini',None,2,1); st.subheader('Conteo de parámetros en el ejemplo')
    st.latex(r'P=2I+L(K-1)'); st.json(m.contar_parametros()); st.caption('Convención del proyecto; no contabiliza la topología ni todos los atributos auxiliares.')
    mostrar(arbol(m,['X1','X2'],['Clase 0','Clase 1'],m.depth_))
    st.subheader('Tiempos registrados (ms)'); tabla=csv_local(VERIFICACION/'resumen_tiempos_verificacion.csv')
    if tabla is not None: st.dataframe(tabla,hide_index=True)
    st.code('python -m experimentos.verificar_modelo',language='bash')

st.divider(); st.caption('CART Learning Lab · Modelo propio · Python, NumPy, Matplotlib y Streamlit · Proyecto académico')
