"""Audita los resultados locales de las fases 6 y 7 y prepara entregables.
No entrena modelos, no cambia CSV originales y no utiliza Internet.
Ejecutar: python -m experimentos.organizar_resultados
"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
TABLAS = RAIZ / 'resultados/tablas'
GRAFICAS = RAIZ / 'resultados/graficas'
VER = RAIZ / 'resultados/verificacion'
SALIDA = RAIZ / 'resultados/entrega'
SEMILLAS = [42, 123, 202, 340, 999]
ESTUDIOS = {
    1: ('profundidad', ['1','2','3','4','5','8','10','15','Sin limite']),
    2: ('criterios', ['gini','entropy']),
    3: ('ruido_etiquetas', ['0','10','20']),
    4: ('min_samples_leaf', ['1','2','5','10','15','20']),
    5: ('estabilidad', ['0','1','5','10']),
}
METRICAS = ['accuracy_train','accuracy_test','precision_macro','recall_macro','f1_macro',
            'brecha_generalizacion','nodos','hojas','profundidad_real','parametros_convencion',
            'tiempo_entrenamiento_ms']
EXTRAS = {3:['accuracy_train_etiquetas_alteradas'], 5:['desacuerdo_predicciones','cambio_raiz','distancia_reglas','accuracy_train_perturbado']}
CLAVES = ['experimento','dataset','orden','valor']


def exigir(condicion, mensaje):
    """Detiene la entrega ante una inconsistencia, sin usar assert desactivable."""
    if not condicion:
        raise ValueError(mensaje)


def leer(ruta):
    return pd.read_csv(ruta, dtype={'valor':str, 'max_depth':str})


def iguales(a,b,mensaje):
    exigir(np.allclose(a,b,atol=1e-10,rtol=1e-9,equal_nan=False), mensaje)


def comparar_archivos(a,b,claves):
    """Comprueba que el archivo separado y el consolidado coincidan."""
    a=a.sort_values(claves).reset_index(drop=True)
    b=b.sort_values(claves).reset_index(drop=True)
    exigir(set(a.columns).issubset(b.columns), 'Columnas faltantes en consolidado')
    pd.testing.assert_frame_equal(a,b[a.columns],check_dtype=False,check_exact=False,rtol=1e-9,atol=1e-10)


def auditar():
    individuales = leer(TABLAS/'resultados_individuales.csv')
    resumen = leer(TABLAS/'resultados_resumen.csv')
    meta = json.loads((TABLAS/'configuracion_experimentos.json').read_text(encoding='utf-8'))
    pruebas = json.loads((VER/'resumen_pruebas.json').read_text(encoding='utf-8'))
    exigir(pruebas['pruebas_ejecutadas']>=64 and pruebas['exitoso'] and all(pruebas[k]==0 for k in ['fallos','errores','omitidas','fallos_esperados','exitos_inesperados']), 'La verificacion no acredita al menos 64 pruebas sin incidencias')
    manual = pd.read_csv(VER/'verificacion_manual_provisional.csv')
    exigir(len(manual)==16 and manual['coincide'].astype(str).str.lower().eq('true').all(), 'Ejemplo provisional: se esperaban 16 comparaciones correctas')
    exigir(meta['semillas']==SEMILLAS and meta['total_ejecuciones']==130 and meta['semilla_datos']==42 and meta['n_lunas']==300 and meta['ruido_caracteristicas']==.2 and meta['test_size']==.2, 'Configuracion experimental distinta de la prevista')
    exigir(len(individuales)==130 and len(resumen)==26, 'Se esperaban 130 filas individuales y 26 resumidas')
    exigir(not individuales.duplicated(CLAVES+['semilla']).any() and not resumen.duplicated(CLAVES).any(), 'Filas duplicadas')
    esperadas = set()
    for e,(nombre,valores) in ESTUDIOS.items():
        datasets = ['iris','make_moons'] if e==2 else ['make_moons']
        for d in datasets:
            for orden,valor in enumerate(valores):
                esperadas.add((e,d,orden,valor))
        i=individuales[individuales.experimento==e]
        r=resumen[resumen.experimento==e]
        comparar_archivos(leer(TABLAS/f'exp{e:02d}_{nombre}_individual.csv'),i,CLAVES+['semilla'])
        comparar_archivos(leer(TABLAS/f'exp{e:02d}_{nombre}_resumen.csv'),r,CLAVES)
    exigir(set(map(tuple,resumen[CLAVES].to_numpy()))==esperadas, 'Configuraciones resumidas incorrectas')
    exigir(set(map(tuple,individuales[CLAVES].to_numpy()))==esperadas, 'Configuraciones individuales incorrectas')
    for clave,g in individuales.groupby(CLAVES,sort=False):
        e,d,orden,valor=clave
        exigir(sorted(g.semilla.tolist())==sorted(SEMILLAS), f'Semillas incorrectas: {clave}')
        r=resumen.loc[(resumen[CLAVES]==list(clave)).all(axis=1)].iloc[0]
        exigir(r.repeticiones==5, f'Repeticiones incorrectas: {clave}')
        metricas=METRICAS+EXTRAS.get(e,[])
        for m in metricas:
            x=g[m].to_numpy(dtype=float)
            exigir(np.isfinite(x).all(), f'Metrica no finita: {clave} {m}')
            iguales([x.mean(),x.std(ddof=1)],[r[m+'_media'],r[m+'_de']],f'Media o DE incorrecta: {clave} {m}')
        for m in ['accuracy_train','accuracy_test','precision_macro','recall_macro','f1_macro']+EXTRAS.get(e,[]):
            exigir(g[m].between(0,1).all(),f'Metrica fuera de [0,1]: {m}')
        iguales(g.accuracy_train-g.accuracy_test,g.brecha_generalizacion,'Brecha inconsistente')
        ntr,nte=(120,30) if d=='iris' else (240,60)
        exigir((g.n_train==ntr).all() and (g.n_test==nte).all(), 'Tamanos de particion incorrectos')
        iguales(g.accuracy_test*nte,np.round(g.accuracy_test*nte),'Accuracy de prueba incompatible con el tamano')
        iguales(g.nodos,2*g.hojas-1,'Estructura binaria inconsistente')
        iguales(g.parametros_convencion,2*(g.nodos-g.hojas)+g.hojas*(2 if d=='iris' else 1),'Conteo de parametros inconsistente')
        exigir((g.tiempo_entrenamiento_ms>=0).all() and (g.profundidad_real>=0).all(), 'Tiempo o profundidad negativo')
        profundidad = valor if e==1 and valor!='Sin limite' else ('sin_limite' if e in (1,4) else '5')
        exigir(g.max_depth.eq(profundidad).all(),'max_depth distinto al protocolo')
        if profundidad!='sin_limite':
            exigir((g.profundidad_real<=int(profundidad)).all(),'Profundidad excedida')
        exigir(g.criterio.eq(valor if e==2 else 'gini').all(),'Criterio distinto al protocolo')
        exigir(g.min_samples_leaf.eq(int(valor) if e==4 else 1).all() and g.min_samples_split.eq(2).all(),'Minimos distintos al protocolo')
        exigir((g.hojas*g.min_samples_leaf<=ntr).all(),'Cantidad de hojas incompatible con el minimo de muestras')
        if e in (3,5):
            cantidad='etiquetas_alteradas' if e==3 else 'posiciones_sustituidas'
            exigir(g[cantidad].eq(round(ntr*int(valor)/100)).all(),'Cantidad de perturbaciones incorrecta')
            iguales(g.porcentaje_real,100*g[cantidad]/ntr,'Porcentaje real incorrecto')
        if e==5 and valor=='0':
            exigir((g[['desacuerdo_predicciones','cambio_raiz','distancia_reglas']]==0).all().all(),'La referencia sin perturbacion debe tener desacuerdo cero')
    # Verificar los 13 nombres exactos en ambos formatos.
    figuras=[]
    for e,(nombre,_) in ESTUDIOS.items():
        sufijos=['_iris','_make_moons'] if e==2 else ['']
        for suf in sufijos:
            for met in ['accuracy','complejidad']+(['desacuerdo'] if e==5 else []):
                for ext in ['pdf','png']:
                    p=GRAFICAS/f'exp{e:02d}_{nombre}{suf}_{met}.{ext}'
                    exigir(p.is_file() and p.stat().st_size>0,f'Figura ausente o vacia: {p.name}')
                    figuras.append(p)
    return resumen,pruebas,figuras


def informe(resumen,pruebas):
    """Tabla descriptiva, sin convertir diferencias observadas en conclusiones causales."""
    lineas=['# Resultados experimentales — CART Learning Lab','',
            f"Pruebas registradas: {pruebas['pruebas_ejecutadas']}; fallos: {pruebas['fallos']}; errores: {pruebas['errores']}.",
            'Auditoría de archivos: 130 ejecuciones, 26 configuraciones, 5 semillas por configuración.',
            'Los valores son media ± desviación estándar muestral. No son intervalos de confianza.',
            'Las comparaciones son descriptivas; no constituyen selección final de hiperparámetros ni una evaluación externa independiente.','']
    for e,(nombre,_) in ESTUDIOS.items():
        for d,g in resumen[resumen.experimento==e].groupby('dataset'):
            lineas += [f'## Experimento {e}: {nombre} — {d}', '', '| Configuración | Accuracy train (%) | Accuracy test (%) | F1 macro (%) | Nodos | Hojas |', '|---|---:|---:|---:|---:|---:|']
            for _,r in g.sort_values('orden').iterrows():
                def f(m,esc=1): return f"{r[m+'_media']*esc:.2f} ± {r[m+'_de']*esc:.2f}"
                lineas.append(f"| {r.valor} | {f('accuracy_train',100)} | {f('accuracy_test',100)} | {f('f1_macro',100)} | {f('nodos')} | {f('hojas')} |")
            lineas += ['']
            if e==5:
                lineas += ['| Sustitución (%) | Desacuerdo (%) | Cambio de raíz (%) | Distancia de reglas (%) |','|---|---:|---:|---:|']
                for _,r in g.sort_values('orden').iterrows():
                    lineas.append('| '+str(r.valor)+' | '+' | '.join(f"{100*r[m+'_media']:.2f} ± {100*r[m+'_de']:.2f}" for m in ['desacuerdo_predicciones','cambio_raiz','distancia_reglas'])+' |')
                lineas += ['']
    lineas += ['## Pendientes','- Interpretar tendencias con las tablas completas, no solo con el promedio máximo.', '- Contrastar el ejemplo manual definitivo del integrante 3.', '- La auditoría verifica consistencia de archivos, no vuelve a ejecutar pruebas ni certifica por sí sola la implementación.']
    return '\n'.join(lineas)+'\n'


def main():
    resumen,pruebas,figuras=auditar()
    SALIDA.mkdir(parents=True,exist_ok=True)
    reporte=SALIDA/'resumen_para_equipo.md'
    reporte.write_text(informe(resumen,pruebas),encoding='utf-8')
    # Mantener rutas relativas para que las figuras y tablas sean identificables.
    archivos=[reporte, RAIZ/'documentacion/protocolo_experimental.md', *sorted(TABLAS.glob('exp*.csv')),
              TABLAS/'resultados_individuales.csv',TABLAS/'resultados_resumen.csv',TABLAS/'configuracion_experimentos.json',*figuras]
    archivos += [VER/n for n in ['reporte_pruebas.txt','resumen_pruebas.json','verificacion_manual_provisional.csv','tiempos_verificacion.csv','resumen_tiempos_verificacion.csv']]
    exigir(all(p.is_file() for p in archivos),'Faltan evidencias para el paquete')
    destino=SALIDA/'Evidencias_CART_Grupo1.zip'
    with ZipFile(destino,'w',ZIP_DEFLATED) as z:
        for p in archivos:
            z.write(p,p.relative_to(RAIZ).as_posix())
    print('AUDITORIA CORRECTA: 130 registros, 26 configuraciones, 13 figuras PDF y 13 PNG.')
    print('Pruebas registradas:',pruebas['pruebas_ejecutadas'])
    print('Resumen:',reporte)
    print('Paquete para el equipo:',destino)


if __name__=='__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, AssertionError) as error:
        raise SystemExit(f'AUDITORIA NO SUPERADA: {error}') from error
