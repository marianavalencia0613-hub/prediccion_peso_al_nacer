from pathlib import Path
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent

def categorias_clasificacion(a):
    e = a["preparacion"]["encoder_dummies"]
    return {k: list(v) for k,v in zip(e.feature_names_in_, e.categories_)}

def predecir_regresion(a, datos):
    cols = a["columnas_modelo"]
    nums = a["vars_num"]
    fila = pd.DataFrame([datos])
    for k, opciones in a["categorias"].items():
        if datos[k] not in opciones:
            raise ValueError(f"Categoría inválida: {k}")
        fila[k] = pd.Categorical(fila[k], categories=[a["categorias_referencia"][k]] + [v for v in opciones if v != a["categorias_referencia"][k]])
    x = pd.get_dummies(fila[a["columnas_originales"]], columns=a["vars_cat"], drop_first=True, dtype=int)
    if set(x.columns) != set(cols):
        raise ValueError("Las columnas codificadas no coinciden con el entrenamiento.")
    x = x[cols].astype(float)
    x[nums] = a["scaler"].transform(x[nums])
    return float(a["modelo"].predict(x)[0])

def predecir_clasificacion(a, datos):
    p = a["preparacion"]
    for k, opciones in categorias_clasificacion(a).items():
        if datos[k] not in opciones:
            raise ValueError(f"Categoría inválida: {k}")
    x = pd.DataFrame([datos])[p["columnas"]]
    nums = p["numericas"]
    x[nums] = p["imputador"].transform(x[nums])
    for k in a["variables_categoricas"]:
        x[k] = x[k].astype(str)
    idx = list(a["modelo"].classes_).index(1)
    prob = float(a["modelo"].predict_proba(x)[0, idx])
    return prob, int(prob >= a["umbral"])

def main():
    import streamlit as st
    st.set_page_config(page_title="Mi Bebé | Predicción neonatal", page_icon="🧸", layout="wide")
    st.markdown("""<style>
    .stApp {background:#FAF6EF;color:#493C33}
    [data-testid="stHeader"] {background:#FAF6EF}
    .block-container {max-width:1050px;padding-top:2rem;padding-bottom:3rem}
    h1,h2,h3 {color:#35576B !important;letter-spacing:-.025em}
    [data-testid="stMetric"] {background:#fff;border:1px solid #EAD4BC;border-radius:18px;padding:16px}
    [data-testid="stForm"] {background:#fff;border:1px solid #EAD4BC;border-radius:22px;padding:24px}
    .stButton button,.stFormSubmitButton button {border-radius:24px}
    .hero {background:#DCEBF4;border-radius:26px;padding:32px;color:#35576B}
    .hero h1 {font-size:2.7rem;margin:0 0 12px}
    .result {background:#DCEBF4;border-radius:22px;padding:24px;margin:16px 0;color:#35576B}
    .result strong {font-size:2.5rem;display:block}
    </style>""", unsafe_allow_html=True)
    @st.cache_resource
    def cargar(nombre, mtime):
        return joblib.load(ROOT / nombre)
    try:
        rn = "modelo_peso_gramos_gb.pkl"
        cn = "modelo_bajo_peso_clasificacion.pkl"
        r = cargar(rn, (ROOT/rn).stat().st_mtime_ns)
        c = cargar(cn, (ROOT/cn).stat().st_mtime_ns)
    except Exception as exc:
        st.error("No se pudieron cargar los modelos. Revisa los archivos y las versiones de las dependencias.")
        with st.expander("Detalle técnico"):
            st.exception(exc)
        st.stop()
    st.title("🧸 Mi Bebé")
    st.caption("PREDICCIÓN NEONATAL  ·  PROYECTO ACADÉMICO")
    if "pagina" not in st.session_state:
        st.session_state.pagina = "Inicio"
    pagina = st.radio("Navegación", ["Inicio","Peso al nacer","Bajo peso"], horizontal=True, key="pagina", label_visibility="collapsed")
    st.divider()
    labels = {"edad_madre":"Edad de la madre (años)","edad_padre":"Edad del padre (años)","num_embarazos":"Número de embarazos","num_hijos_vivos":"Número de hijos vivos","num_consultas_prenatales":"Consultas prenatales","tiempo_gestacion":"Tiempo de gestación (semanas)","sexo":"Sexo del bebé","multiplicidad_embarazo":"Tipo de embarazo","area_residencia":"Área de residencia","regimen_seguridad":"Régimen de seguridad social","estado_civil_madre":"Estado civil de la madre","nivel_educativo_padre":"Nivel educativo del padre","nivel_educativo_madre":"Nivel educativo de la madre"}
    def etiqueta(v):
        return {"sin union actual":"Sin unión actual","union libre":"Unión libre","especial o excepcion":"Especial o excepción","doble":"Doble (gemelar)"}.get(v,str(v).capitalize())
    if pagina == "Inicio":
        a,b=st.columns([3,2],vertical_alignment="center")
        with a:
            st.markdown('<div class="hero"><h1>Cada pequeño comienzo cuenta.</h1><p>Explora una estimación del peso al nacer y la clasificación de bajo peso mediante modelos de aprendizaje automático.</p></div>',unsafe_allow_html=True)
        with b:
            if (ROOT/"osito.png").exists():
                st.image(str(ROOT/"osito.png"),use_container_width=True)
        a,b=st.columns(2)
        for col,t,desc in [(a,"Peso al nacer","Estima el peso en gramos con Gradient Boosting."),(b,"Bajo peso","Explora la clasificación de peso inferior a 2.500 gramos con CatBoost.")]:
            with col:
                with st.container(border=True):
                    st.subheader(t)
                    st.write(desc)
                    st.button("Explorar "+t.lower(),key="ir_"+t,on_click=lambda t=t: setattr(st.session_state,"pagina",t),use_container_width=True)
    else:
        reg = pagina == "Peso al nacer"
        st.header("¿Cuánto podría pesar el bebé?" if reg else "Clasificación de bajo peso al nacer")
        st.write("Completa los datos solicitados. Los valores iniciales numéricos son ejemplos; reemplázalos por los datos reales.")
        cats = r["categorias"] if reg else categorias_clasificacion(c)
        nums = r["vars_num"] if reg else c["preparacion"]["numericas"]
        datos={}
        with st.form("form_"+pagina):
            st.subheader("1. Datos del embarazo y antecedentes")
            cols=st.columns(2)
            for i,k in enumerate(nums):
                rg=r["rangos_numericos"][k]
                with cols[i%2]:
                    datos[k]=st.number_input(labels[k],min_value=int(rg["min"]),max_value=int(rg["max"]),value=int(rg["mediana"]),step=1,key=pagina+k)
            st.subheader("2. Características del bebé y del hogar")
            cols=st.columns(2)
            for i,(k,opciones) in enumerate(cats.items()):
                with cols[i%2]:
                    datos[k]=st.selectbox(labels[k],opciones,index=None,placeholder="Selecciona una opción",format_func=etiqueta,key=pagina+k)
            enviado=st.form_submit_button("Estimar peso" if reg else "Obtener clasificación",type="primary",use_container_width=True)
        if enviado:
            if any(v is None for v in datos.values()):
                st.warning("Selecciona todas las categorías antes de continuar.")
            else:
                try:
                    if reg:
                        valor=predecir_regresion(r,datos)
                        st.markdown(f'<div class="result">Peso estimado al nacer<strong>{valor:,.0f} g</strong>{valor/1000:.2f} kg</div>',unsafe_allow_html=True)
                        st.info(f"En la evaluación, el error absoluto promedio fue de {r['mae_referencia']:.0f} g. No representa un intervalo de predicción individual.")
                    else:
                        prob,clase=predecir_clasificacion(c,datos)
                        st.markdown(f'<div class="result">Clasificación del modelo<strong>{c["clases"][clase]}</strong>Puntuación para bajo peso: {prob:.1%}</div>',unsafe_allow_html=True)
                        st.progress(prob)
                        st.info("La puntuación no es una probabilidad clínica calibrada. Un resultado negativo no descarta bajo peso.")
                except Exception as exc:
                    st.error("No fue posible generar la predicción.")
                    with st.expander("Detalle técnico"):
                        st.exception(exc)
        with st.expander("¿Qué tan bien funciona el modelo?"):
            if reg:
                a,b,d=st.columns(3)
                m=r["metricas_prueba"]
                a.metric("Error absoluto medio (MAE)",f"{m['MAE (g)']:.0f} g")
                b.metric("RMSE",f"{m['RMSE (g)']:.0f} g")
                d.metric("MAPE",f"{m['MAPE (%)']:.2f} %")
                st.caption("El RMSE da mayor peso a los errores grandes. El MAPE expresa el error absoluto porcentual promedio.")
            else:
                a,b=st.columns(2)
                m=c["metricas_prueba"]
                a.metric("Sensibilidad (Recall)",f"{m['Recall']:.1%}")
                b.metric("ROC-AUC",f"{m['ROC_AUC']:.3f}")
                st.caption("La sensibilidad indica cuántos casos reales de bajo peso identifica el modelo. El AUC mide la capacidad de distinguir las clases.")
                st.caption("Los límites numéricos del formulario se toman de la base de regresión como referencia de interfaz.")
    st.divider()
    st.caption("Uso exclusivamente académico. No sustituye controles prenatales, diagnóstico ni valoración médica. No se solicitan nombres ni documentos.")

if __name__ == "__main__":
    main()
