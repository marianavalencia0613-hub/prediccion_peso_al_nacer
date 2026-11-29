from pathlib import Path
import base64
import hashlib
import joblib
import pandas as pd
import streamlit as st
import catboost  # necesario para deserializar el clasificador

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Mi Bebé | Predicción neonatal', page_icon='🧸', layout='wide')

@st.cache_resource
def cargar(nombre, huella):
    return joblib.load(ROOT / nombre)

def cargar_actual(nombre):
    ruta = ROOT / nombre
    return cargar(nombre, hashlib.sha256(ruta.read_bytes()).hexdigest())

st.markdown('''<style>
.stApp {background:#FAF6EF; color:#634C3D;}
h1,h2,h3 {font-family:Georgia,serif!important;color:#82634F!important;}
[data-testid="stForm"] {background:#fffdf9;border:1px solid #EAD4BC;border-radius:24px;padding:24px;}
[data-testid="stForm"] label, [data-testid="stForm"] label p {color:#634C3D!important;}
[data-testid="stFormSubmitButton"] button {background:#A5C5D9;color:#243F50;border:0;border-radius:24px;font-weight:600;}
.hero {text-align:center;background:#E6F0F6;border-radius:28px;padding:12px;margin-bottom:24px;}
.hero img {width:650px;max-width:100%;}
.hero h1 {font-size:3rem;margin:0;}
.hero p {color:#634C3D;}
.resultado {background:#E6F0F6;border-radius:24px;padding:24px;text-align:center;color:#634C3D;margin:16px 0;}
[data-testid="stMetric"] {background:#E6F0F6;border:1px solid #A5C5D9;border-radius:20px;padding:16px;color:#634C3D;}
[data-testid="stMetric"] label, [data-testid="stMetric"] p {color:#634C3D!important;}
</style>''', unsafe_allow_html=True)
ruta = ROOT / 'osito.png'
img = base64.b64encode(ruta.read_bytes()).decode() if ruta.is_file() else ''
imagen = f'<img src="data:image/png;base64,{img}" alt="Osito sobre una nube">' if img else ''
st.markdown(f'<div class="hero">{imagen}<h1>Mi Bebé</h1><p>Predicción neonatal · Un pequeño comienzo</p></div>', unsafe_allow_html=True)

ETIQUETAS = {'edad_madre':'Edad de la madre (años)', 'edad_padre':'Edad del padre (años)', 'num_embarazos':'Número de embarazos', 'num_hijos_vivos':'Número de hijos vivos', 'num_consultas_prenatales':'Consultas prenatales', 'tiempo_gestacion':'Semanas de gestación', 'sexo':'Sexo del bebé', 'multiplicidad_embarazo':'Multiplicidad del embarazo', 'area_residencia':'Área de residencia', 'regimen_seguridad':'Régimen de seguridad social', 'estado_civil_madre':'Estado civil de la madre', 'nivel_educativo_padre':'Nivel educativo del padre', 'nivel_educativo_madre':'Nivel educativo de la madre'}
RANGOS = {'edad_madre':(10,60,28),'edad_padre':(10,100,30),'num_embarazos':(1,30,1),'num_hijos_vivos':(1,13,1),'num_consultas_prenatales':(0,25,8),'tiempo_gestacion':(21,42,39)}
# Las categorías se recuperan del encoder entrenado del clasificador.
try:
    clas = cargar_actual('modelo_bajo_peso_clasificacion.pkl')
    reg = cargar_actual('modelo_peso_gramos_gb.pkl')
    enc = clas['preparacion']['encoder_dummies']
    CATEGORIAS = {n: list(v) for n, v in zip(enc.feature_names_in_, enc.categories_)}
    columnas_reg = list(reg['columnas_modelo'])
    numericas_reg = list(reg['vars_num'])
    CATS_REG = {n: opciones for n, opciones in CATEGORIAS.items()
                if any(c.startswith(n + '_') for c in columnas_reg)}
    REFERENCIAS = {}
    columnas_esperadas = set(numericas_reg)
    for n, opciones in CATS_REG.items():
        dummies = {c for c in columnas_reg if c.startswith(n + '_')}
        esperadas = {f'{n}_{v}' for v in opciones}
        omitidas = esperadas - dummies
        if not dummies <= esperadas or len(omitidas) != 1:
            raise ValueError(f'Categorías incompatibles entre modelos: {n}')
        REFERENCIAS[n] = next(iter(omitidas))[len(n)+1:]
        columnas_esperadas.update(dummies)
    if columnas_esperadas != set(columnas_reg):
        raise ValueError('Las columnas de regresión no coinciden con las categorías limpias.')
except Exception as e:
    st.error(f'No se pudieron validar los modelos actualizados: {e}')
    st.stop()

def formulario(numericas, categorias, clave):
    datos = {}
    with st.form(clave):
        st.subheader('Datos numéricos')
        cols = st.columns(2)
        for i, n in enumerate(numericas):
            with cols[i%2]:
                datos[n] = st.number_input(ETIQUETAS[n], *RANGOS[n], key=f'{clave}_{n}')
        st.subheader('Características del embarazo y del hogar')
        cols = st.columns(2)
        for i,(n, opciones) in enumerate(categorias.items()):
            with cols[i%2]:
                opciones = list(opciones)
                defecto = opciones.index('simple') if n == 'multiplicidad_embarazo' and 'simple' in opciones else 0
                datos[n] = st.selectbox(ETIQUETAS[n], opciones, index=defecto, format_func=str.capitalize, key=f'{clave}_{n}')
        enviar = st.form_submit_button('✨ Realizar predicción', use_container_width=True)
    return datos, enviar

def preparar_regresion(p, datos):
    X = pd.DataFrame(0., index=[0], columns=p['columnas_modelo'])
    for n in p['vars_num']:
        X.loc[0,n] = datos[n]
    for n, ref in REFERENCIAS.items():
        dummy = f'{n}_{datos[n]}'
        if dummy in X.columns:
            X.loc[0,dummy] = 1.
        elif datos[n] != ref:
            raise ValueError(f'Categoría no reconocida: {n}')
    X[p['vars_num']] = p['scaler'].transform(X[p['vars_num']])
    return X

def preparar_clasificacion(p, datos):
    prep = p['preparacion']
    X = pd.DataFrame([datos], columns=prep['columnas'])
    nums = prep['numericas']
    X[nums] = prep['imputador'].transform(X[nums])
    # CatBoost usa categorías nativas y valores numéricos en escala original.
    # El encoder y MinMaxScaler guardados no se aplican a este estimador.
    for n in p['variables_categoricas']:
        X[n] = X[n].astype(str)
    return X[p['modelo'].feature_names_]

def metricas(items):
    cols = st.columns(2)
    for i,(n,v) in enumerate(items):
        with cols[i%2]:
            st.metric(n,v)

pagina = st.radio('Selecciona el modelo', ['Regresión · Peso en gramos','Clasificación · Bajo peso'], horizontal=True)
if pagina.startswith('Regresión'):
    st.header('¿Cuánto pesará el bebé?')
    st.caption('Gradient Boosting Regressor')
    p = reg
    cats = CATS_REG
    datos,enviar = formulario(p['vars_num'], cats, 'reg')
    if enviar:
        peso = float(p['modelo'].predict(preparar_regresion(p,datos))[0])
        st.markdown(f'<div class="resultado"><p>Peso estimado al nacer</p><h1>{peso:,.0f} g</h1><p>{peso/1000:.2f} kg</p></div>', unsafe_allow_html=True)
    st.subheader('Desempeño del modelo')
    metricas([('RMSE','355,10 g'),('MAE',f"{p['mae_referencia']:.2f} g"),('MAPE','9,54 %'),('Reducción RMSE vs. base','33,22 %')])
    st.caption('Errores promedio de evaluación; no constituyen un intervalo de predicción individual.')
else:
    st.header('Estimación de bajo peso al nacer')
    st.caption('CatBoost Classifier · Bajo peso: menos de 2.500 gramos')
    p = clas
    prep = p['preparacion']
    cats = {n: CATEGORIAS[n] for n in p['variables_categoricas']}
    datos,enviar = formulario(prep['numericas'],cats,'clas')
    if enviar:
        X = preparar_clasificacion(p,datos)
        prob = float(p['modelo'].predict_proba(X)[0,list(p['modelo'].classes_).index(1)])
        clase = 'Bajo peso' if prob >= p['umbral'] else 'No bajo peso'
        st.markdown(f'<div class="resultado"><p>Clasificación estimada</p><h1>{clase}</h1><p>Puntuación de bajo peso: {prob:.1%}</p></div>', unsafe_allow_html=True)
        st.progress(prob)
        st.caption(f'Umbral: {p["umbral"]:.0%}. La puntuación del modelo no necesariamente es una probabilidad clínica calibrada.')
    st.subheader('Desempeño del modelo')
    m = p['metricas_prueba']
    metricas([('Precisión',f"{m['Precision']:.1%}"),('Sensibilidad (Recall)',f"{m['Recall']:.1%}"),('F1-score',f"{m['F1']:.3f}"),('ROC-AUC',f"{m['ROC_AUC']:.3f}")])
    st.caption('La sensibilidad indica la proporción de casos reales de bajo peso detectados en la prueba.')
    with st.expander('Variables más importantes'):
        imp = pd.DataFrame({'Variable':[ETIQUETAS[n] for n in p['modelo'].feature_names_], 'Importancia':p['modelo'].get_feature_importance()}).sort_values('Importancia',ascending=False)
        st.bar_chart(imp,x='Variable',y='Importancia',horizontal=True,sort=False,color='#82B5B9')
        st.caption('La importancia predictiva no implica causalidad.')
st.divider()
st.caption('Prototipo académico. No sustituye una valoración médica ni está validado para decisiones clínicas. Las variables deben estar disponibles en el momento de la predicción.')
