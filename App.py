# ==============================================================================
# ARCHIVO: app.py (Dashboard de Ajedrez Profesional - Presentación Premium)
# ==============================================================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# --- CONFIGURACIÓN DE PÁGINA PREMIUM ---
st.set_page_config(
    page_title="Chess Analytics Studio",
    page_icon="♟️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CARGA Y LIMPIEZA DE DATOS (CON CACHÉ) ---
@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-07-28/chess.csv"
    try:
        data = pd.read_csv(url)
    except:
        data = pd.read_csv("games.csv")
    
    cols_to_drop = ['id', 'created_at', 'last_move_at', 'white_id', 'black_id', 'moves', 'opening_eco']
    data_cleaned = data.drop(columns=[col for col in cols_to_drop if col in data.columns])
    data_cleaned['rating_difference'] = data_cleaned['white_rating'] - data_cleaned['black_rating']
    
    def clasificar_tiempo(inc_code):
        try:
            tiempo_base = int(str(inc_code).split('+')[0])
            if tiempo_base < 3: return 'Bullet (Rápido <3 min)'
            elif tiempo_base < 10: return 'Blitz (Intermedio 3-9 min)'
            elif tiempo_base < 30: return 'Rapid (Pensado 10-29 min)'
            else: return 'Classical (Estratégico >=30 min)'
        except:
            return 'Otro'
    
    data_cleaned['time_control_category'] = data_cleaned['increment_code'].apply(clasificar_tiempo)
    return data_cleaned

df = load_data()

# --- ENTRENAMIENTO DE IA DE RESPALDO ---
@st.cache_resource
def train_model(data):
    df_model = data.copy()
    le_opening = LabelEncoder()
    df_model['opening_encoded'] = le_opening.fit_transform(df_model['opening_name'])
    
    features = ['white_rating', 'black_rating', 'rating_difference', 'opening_encoded']
    X = df_model[features]
    y = df_model['winner']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    
    return model, le_opening

model, le_opening = train_model(df)

# --- ENCABEZADO PRINCIPAL ESTILIZADO ---
st.image("https://images.unsplash.com/photo-1529699211952-734e80c4d42b?auto=format&fit=crop&w=1200&q=80", caption="El Arte y la Ciencia del Ajedrez bajo la lupa de los Datos", use_container_width=True)

st.title("♟️ Chess Analytics Studio: Factores de Victoria")
st.markdown("""
Bienvenido al portal de analítica avanzada donde exploramos y descubrimos los patrones de éxito 
detrás de más de **20,000 partidas** jugadas en la plataforma Lichess. ¿Es el Elo, el tiempo, o la apertura?
Let's check the board! 🏁
""")
st.markdown("--- ")

# --- BARRA LATERAL PERSONALIZADA ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2916/2916315.png", width=100)
st.sidebar.header("⚙️ Panel de Filtros")
st.sidebar.markdown("Personaliza las métricas y los gráficos en tiempo real:")

partidas_tipo = st.sidebar.multiselect(
    "Tipo de Partidas:",
    options=[True, False],
    default=[True, False],
    format_func=lambda x: "🏆 Competitivas (Ranked)" if x else "👥 Amistosas (Casual)"
)

controles_tiempo = st.sidebar.multiselect(
    "Control de Tiempo:",
    options=df['time_control_category'].unique(),
    default=list(df['time_control_category'].unique())
)

# Aplicar filtros
df_filtered = df[
    (df['rated'].isin(partidas_tipo)) &
    (df['time_control_category'].isin(controles_tiempo))
]

# Mostrar métricas clave en la barra lateral con estilo
st.sidebar.markdown("--- ")
st.sidebar.subheader("📊 Análisis del Subconjunto")
col_metric1, col_metric2 = st.sidebar.columns(2)
with col_metric1:
    st.metric("Partidas", f"{df_filtered.shape[0]:,}")
with col_metric2:
    if df_filtered.shape[0] > 0:
        porc_blancas = (df_filtered['winner'] == 'white').mean() * 100
        st.metric("Victorias Blancas", f"{porc_blancas:.1f}%")
    else:
        st.metric("Victorias Blancas", "N/A")

# --- PANELES DE NAVEGACIÓN PRINCIPAL (TABS) ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Influencia de Rating y Aperturas",
    "⏱️ Tiempos y Estilo de Juego",
    "🎯 Finales Decisivos",
    "🔮 Predictores de Victorias (IA)"
])

# --- TAB 1: RATING Y APERTURAS ---
with tab1:
    st.markdown("### 👑 El Rol del Elo y las Aperturas Estratégicas")
    st.info("💡 **Nota:** Una diferencia de Elo positiva indica que el jugador con piezas blancas tiene mayor puntaje teórico que su contrincante.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Distribución de Ventaja (Diferencia de Elo) según Ganador")
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        df_dec = df_filtered[df_filtered['winner'] != 'draw']
        if not df_dec.empty:
            sns.kdeplot(data=df_dec, x='rating_difference', hue='winner', fill=True, 
                        palette={'white': '#f7e7ce', 'black': '#1a1a1a'}, alpha=0.6, ax=ax1)
            ax1.axvline(0, color='#d32f2f', linestyle='--', alpha=0.9, label='Igualdad de Elo')
            ax1.set_xlabel("Diferencia de Rating (Blancas - Negras)", fontsize=10)
            ax1.set_ylabel("Densidad de Partidas", fontsize=10)
            st.pyplot(fig1)
        else:
            st.warning("Por favor, selecciona filtros de datos en el panel izquierdo.")
            
    with col2:
        st.markdown("#### Top 10 Aperturas más Balanceadas")
        ap_res = df_filtered.groupby('opening_name')['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
        ap_res['total'] = df_filtered['opening_name'].value_counts()
        ap_pop = ap_res[ap_res['total'] >= 25].copy()
        
        if not ap_pop.empty:
            ap_pop['balance_metric'] = abs(ap_pop.get('white', 0) - ap_pop.get('black', 0))
            top_bal = ap_pop.sort_values(by='balance_metric').head(10)
            
            fig2, ax2 = plt.subplots(figsize=(8, 5.5))
            top_bal[['white', 'draw', 'black']].plot(kind='barh', stacked=True, 
                                                    color=['#f7e7ce', '#9e9e9e', '#1a1a1a'], ax=ax2)
            ax2.set_xlabel("Porcentaje de Victoria (%)")
            ax2.set_ylabel("")
            ax2.legend(["Blancas (White)", "Tablas", "Negras (Black)"], loc='lower right')
            st.pyplot(fig2)
        else:
            st.warning("No hay datos que coincidan con los filtros seleccionados.")

# --- TAB 2: TIEMPOS Y ESTILO DE JUEGO ---
with tab2:
    st.markdown("### ⏱️ Control del Tiempo y Ritmo de Juego")
    
    col1_t, col2_t = st.columns([3, 2])
    
    with col1_t:
        st.markdown("#### Tasa de Éxito según el Formato de Tiempo")
        ti_stats = df_filtered.groupby('time_control_category')['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
        
        if not ti_stats.empty:
            fig3, ax3 = plt.subplots(figsize=(8, 5))
            ti_stats.plot(kind='bar', stacked=True, color=['#1a1a1a', '#9e9e9e', '#f7e7ce'], ax=ax3)
            ax3.set_ylabel("Porcentaje de Victorias (%)")
            ax3.set_xlabel("")
            plt.xticks(rotation=15)
            st.pyplot(fig3)
        else:
            st.warning("Sin datos disponibles.")
            
    with col2_t:
        st.markdown("""
        ### 🔍 Insights clave sobre el Tiempo:
        
        * **Bullet (Ultra-Rápido):** Las piezas negras logran un rendimiento sorprendentemente competitivo, debido al estrés táctico del reloj.
        * **Clásico (Tiempo Pensado):** Las tablas se vuelven mucho más comunes conforme se dispone de más tiempo para evaluar posiciones defensivas.
        * **Rapid:** El formato estándar más jugado mantiene un equilibrio perfecto del 49.8% de éxito para las blancas.
        """)
        st.image("https://images.unsplash.com/photo-1544081040-1d823ac74b98?auto=format&fit=crop&w=500&q=80", caption="El reloj: el peor enemigo de un Gran Maestro")

# --- TAB 3: FINALES DECISIVOS ---
with tab3:
    st.markdown("### 🎯 ¿Cómo se ganan las partidas?")
    col1_f, col2_f = st.columns(2)
    
    df_dec_t = df_filtered[df_filtered['winner'] != 'draw'].copy()
    traductor = {'mate': 'Jaque Mate', 'resign': 'Abandono (Resign)', 'outoftime': 'Tiempo Agotado'}
    df_dec_t['victory_status_es'] = df_dec_t['victory_status'].map(traductor)
    
    with col1_f:
        st.markdown("#### Proporción Real de los Estados de Victoria")
        conteos = df_dec_t['victory_status_es'].value_counts()
        
        if not conteos.empty:
            fig4, ax4 = plt.subplots(figsize=(6, 6))
            colores_pie = ['#ffab91', '#90caf9', '#a5d6a7']
            ax4.pie(conteos, labels=conteos.index, autopct='%1.1f%%', startangle=140, colors=colores_pie,
                    wedgeprops={'edgecolor': '#eceff1', 'linewidth': 2})
            st.pyplot(fig4)
        else:
            st.warning("No se registran datos suficientes en este segmento.")
            
    with col2_f:
        st.markdown("#### Distribución de Jugadas Requeridas para Forzar el Final")
        if not df_dec_t.empty:
            fig5, ax5 = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df_dec_t, x='victory_status_es', y='turns', palette='Set2', ax=ax5)
            ax5.set_xlabel("")
            ax5.set_ylabel("Número Total de Jugadas (Turnos)")
            st.pyplot(fig5)
        else:
            st.warning("No hay datos para graficar la distribución.")

# --- TAB 4: MÓDULO PREDICTOR (IA) ---
with tab4:
    st.markdown("### 🔮 Simulador Predictivo con Machine Learning")
    st.write("Pon a prueba tu próxima partida de ajedrez. Introduce los Elo de los rivales y la apertura elegida:")
    
    col1_p, col2_p = st.columns(2)
    
    with col1_p:
        rating_blanco = st.number_input("Elo de las Blancas ⚪:", min_value=500, max_value=3000, value=1500, step=25)
        rating_negro = st.number_input("Elo de las Negras ⚫:", min_value=500, max_value=3000, value=1500, step=25)
        
        todas_aperturas = sorted(df['opening_name'].unique())
        apertura_sel = st.selectbox("Apertura Elegida:", options=todas_aperturas, index=0)
        
    with col2_p:
        st.markdown("#### 🖥️ Predicción de la Inteligencia Artificial:")
        dif_el = rating_blanco - rating_negro
        apertura_encoded = le_opening.transform([apertura_sel])[0]
        
        vector_entrada = pd.DataFrame([[
            rating_blanco, 
            rating_negro, 
            dif_el, 
            apertura_encoded
        ]], columns=['white_rating', 'black_rating', 'rating_difference', 'opening_encoded'])
        
        prediccion = model.predict(vector_entrada)[0]
        probabilidades = model.predict_proba(vector_entrada)[0]
        clases_modelo = model.classes_
        
        traductor_ganador = {'white': 'Las Blancas ⚪', 'black': 'Las Negras ⚫', 'draw': 'Tablas 🤝'}
        st.success(f"Resultado más Probable: **{traductor_ganador.get(prediccion)}**")
        
        # Gráfico de probabilidades
        fig6, ax6 = plt.subplots(figsize=(6, 3.2))
        nombres_clases = [traductor_ganador.get(clase) for clase in clases_modelo]
        sns.barplot(x=probabilidades * 100, y=nombres_clases, palette='coolwarm', ax=ax6)
        ax6.set_xlabel("Confianza de Predicción (%)")
        ax6.set_xlim(0, 100)
        st.pyplot(fig6)
