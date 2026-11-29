from pathlib import Path
import base64
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Mi Bebé | Predicción neonatal', page_icon='🧸', layout='wide')

@st.cache_resource
def cargar_modelo():
    return joblib.load(ROOT / 'modelo_peso_gramos_gb.pkl')

paquete = cargar_modelo()
modelo = paquete['modelo']
scaler = paquete['scaler']
vars_num = paquete['vars_num']
columnas = paquete['columnas_modelo']
MAPE = 9.545
MAE = float(paquete['mae_referencia'])

def mostrar_metricas():
    a, b = st.columns(2)
    a.metric('Error porcentual absoluto medio (MAPE)', f'{MAPE:.3f} %')
    b.metric('Error absoluto medio (MAE)', f'{MAE:.2f} g')
    st.caption('Errores promedio de evaluación; no representan límites de una predicción individual.')

st.markdown('''<style>
.stApp {background: #FAF6EF; color: #634C3D;}
h1,h2,h3 {font-family: Georgia,serif !important; color:#82634F !important;}
[data-testid="stForm"] {background:#fffdf9; border:1px solid #EAD4BC; border-radius:24px; padding:24px;}
[data-testid="stFormSubmitButton"] button {background:#A5C5D9; color:#243F50; border:0; border-radius:24px; font-weight:600;}
.hero {text-align:center; background:#E6F0F6; border-radius:28px; padding:20px; margin-bottom:24px;}
.hero img {width:260px; max-width:100%;}
.hero h1 {font-size:3rem; margin:0;}
.hero p {color:#634C3D;}
.resultado {background:#E6F0F6; border-radius:24px; padding:24px; text-align:center; color:#634C3D;}
[data-testid="stMetric"] {background:#E6F0F6; border:1px solid #A5C5D9; border-radius:20px; padding:20px;}
</style>''', unsafe_allow_html=True)

osito = base64.b64encode((ROOT / 'assets' / 'osito.png').read_bytes()).decode()
st.markdown(f'''<div class="hero"><img src="data:image/png;base64,{osito}" alt="Osito sobre una nube"><h1>Mi Bebé</h1><p>Predicción del peso al nacer · Un pequeño comienzo</p></div>''', unsafe_allow_html=True)

# Las categorías de referencia se infieren de las columnas dummy guardadas.
# Verificar contra el notebook de entrenamiento antes de publicar.
categorias = {
    'sexo': ['FEMENINO', 'MASCULINO', 'INDETERMINADO'],
    'multiplicidad_embarazo': ['DOBLE', 'SIMPLE', 'TRIPLE'],
    'area_residencia': ['CABECERA MUNICIPAL', 'CENTRO POBLADO', 'RURAL DISPERSO'],
    'regimen_seguridad': ['CONTRIBUTIVO', 'ESPECIAL', 'EXCEPCION', 'NO ASEGURADO', 'SUBSIDIADO'],
    'estado_civil_madre': ['CASADA', 'SEPARADA/DIVORCIADA', 'SOLTERA', 'UNION LIBRE < 2 AÑOS', 'UNION LIBRE >= 2 AÑOS', 'VIUDA']
}

def preparar_datos(numericos, categoricos):
    X = pd.DataFrame(0.0, index=[0], columns=columnas)
    for variable, valor in numericos.items():
        X.loc[0, variable] = valor
    for variable, valor in categoricos.items():
        dummy = f'{variable}_{valor}'
        if dummy in columnas:
            X.loc[0, dummy] = 1.0
    X[vars_num] = scaler.transform(X[vars_num])
    return X

prediccion, informacion = st.tabs(['🍼 Predicción', '📊 Acerca del modelo'])
with prediccion:
    st.header('Conozcamos al bebé')
    with st.form('datos'):
        st.subheader('Datos de los padres')
        a,b = st.columns(2)
        with a:
            edad_madre = st.number_input('Edad de la madre', 10, 60, 28)
        with b:
            edad_padre = st.number_input('Edad del padre', 10, 100, 30)
        estado = st.selectbox('Estado civil de la madre', categorias['estado_civil_madre'])
        st.subheader('Datos del embarazo')
        a,b = st.columns(2)
        with a:
            embarazos = st.number_input('Número de embarazos', 1, 30, 1)
            hijos = st.number_input('Número de hijos vivos', 0, 30, 1)
            consultas = st.number_input('Consultas prenatales', 0, 50, 8)
        with b:
            gestacion = st.number_input('Semanas de gestación', 20, 45, 39)
            sexo = st.selectbox('Sexo del bebé', categorias['sexo'])
            multiplicidad = st.selectbox('Multiplicidad del embarazo', categorias['multiplicidad_embarazo'], index=1)
        st.subheader('Información sociodemográfica')
        a,b = st.columns(2)
        with a:
            area = st.selectbox('Área de residencia', categorias['area_residencia'])
        with b:
            regimen = st.selectbox('Régimen de seguridad social', categorias['regimen_seguridad'])
        enviar = st.form_submit_button('✨ Estimar peso al nacer', use_container_width=True)
    if enviar:
        numericos = {'edad_madre': edad_madre, 'edad_padre': edad_padre, 'num_embarazos': embarazos, 'num_hijos_vivos': hijos, 'num_consultas_prenatales': consultas, 'tiempo_gestacion': gestacion}
        categoricos = dict(zip(categorias, [sexo, multiplicidad, area, regimen, estado]))
        X = preparar_datos(numericos, categoricos)
        peso = float(modelo.predict(X)[0])
        st.markdown(f'<div class="resultado"><h3>Peso estimado al nacer</h3><h1>{peso:,.0f} g</h1><p>{peso/1000:.2f} kg</p></div>', unsafe_allow_html=True)
        st.subheader('Desempeño del modelo')
        mostrar_metricas()
        st.caption('Estimación estadística con fines académicos. No sustituye una valoración médica.')
with informacion:
    st.header('Nuestro modelo')
    st.write('Gradient Boosting Regressor · 21 variables de entrada codificadas.')
    mostrar_metricas()
    st.write('El MAE representa el error absoluto medio de referencia guardado en el archivo; no es un intervalo de predicción individual.')
    st.warning('Prototipo académico. Verificar categorías de referencia, rangos de entrada y versión de scikit-learn antes de publicar.')
