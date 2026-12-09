
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Configuración de la página del Dashboard
st.set_page_config(
    page_title="Dashboard de Análisis de Ajedrez",
    page_icon="♟️",
    layout="wide"
)

# Título principal de la aplicación
st.title("♟️ Análisis de Factores de Victoria en Ajedrez")
st.markdown("""
Este dashboard interactivo analiza un dataset con más de 20,000 partidas de Lichess 
para responder a la pregunta fundamental: **¿Qué factores están más relacionados con la victoria en una partida de ajedrez?**
""")

# 1. CARGA Y LIMPIEZA DE DATOS (Con caché para optimizar velocidad)
@st.cache_data
def load_data():
    # Enlace directo al dataset crudo para evitar problemas de ruta local en la nube
    url = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-07-28/chess.csv"
    try:
        data = pd.read_csv(url)
    except:
        # Carga local alternativa si falla la conexión
        data = pd.read_csv("games.csv")
    
    # Limpieza básica inicial
    cols_to_drop = ['id', 'created_at', 'last_move_at', 'white_id', 'black_id', 'moves', 'opening_eco']
    data_cleaned = data.drop(columns=[col for col in cols_to_drop if col in data.columns])
    
    # Ingeniería de características
    data_cleaned['rating_difference'] = data_cleaned['white_rating'] - data_cleaned['black_rating']
    
    # Clasificar el control de tiempo
    def clasificar_tiempo(inc_code):
        try:
            tiempo_base = int(str(inc_code).split('+')[0])
            if tiempo_base < 3: return 'Bullet (<3 min)'
            elif tiempo_base < 10: return 'Blitz (3-9 min)'
            elif tiempo_base < 30: return 'Rapid (10-29 min)'
            else: return 'Classical (>=30 min)'
        except:
            return 'Otro'
    
    data_cleaned['time_control_category'] = data_cleaned['increment_code'].apply(clasificar_tiempo)
    return data_cleaned

df = load_data()

# 2. ENTRANAMIENTO DEL MODELO DE INTELIGENCIA ARTIFICIAL (Con caché)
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

# ==============================================================================
# BARRA LATERAL (SIDEBAR) - Filtros Interactivos
# ==============================================================================
st.sidebar.header("Filtros de Datos")

# Filtro por tipo de partida (Ranked / Casual)
partidas_tipo = st.sidebar.multiselect(
    "Tipo de Partidas:",
    options=[True, False],
    default=[True, False],
    format_func=lambda x: "Ranked (Competitivo)" if x else "Casual (Amistoso)"
)

# Filtro por control de tiempo
controles_tiempo = st.sidebar.multiselect(
    "Control de Tiempo:",
    options=df['time_control_category'].unique(),
    default=list(df['time_control_category'].unique())
)

# Aplicar filtros al DataFrame de trabajo
df_filtered = df[
    (df['rated'].isin(partidas_tipo)) &
    (df['time_control_category'].isin(controles_tiempo))
]

# Mostrar métricas resumidas basadas en los filtros seleccionados
st.sidebar.markdown("--- ")
st.sidebar.subheader("Métricas del subconjunto:")
st.sidebar.metric("Partidas Filtradas", f"{df_filtered.shape[0]:,}")
if df_filtered.shape[0] > 0:
    porc_blancas = (df_filtered['winner'] == 'white').mean() * 100
    st.sidebar.metric("Victorias Blancas", f"{porc_blancas:.1f}%")

# ==============================================================================
# PANELES DE ANÁLISIS (TABS)
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Influencia de Rating y Aperturas", 
    "⏱️ Tiempos y Estilo de Juego", 
    "🎯 Finales Decisivos", 
    "🔮 Predicciones de Victorias (IA)"
])

# --- TAB 1: RATING Y APERTURAS ---
with tab1:
    st.header("Relación entre el Elo, las Aperturas y la Victoria")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Diferencia de Rating (Elo) según Ganador")
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        df_dec = df_filtered[df_filtered['winner'] != 'draw']
        if not df_dec.empty:
            sns.kdeplot(data=df_dec, x='rating_difference', hue='winner', fill=True, 
                        palette={'white': '#ece0d1', 'black': '#3c2f2f'}, alpha=0.6, ax=ax1)
            ax1.axvline(0, color='red', linestyle='--', alpha=0.7)
            ax1.set_xlabel("Diferencia de Rating (Blancas - Negras)")
            ax1.set_ylabel("Densidad")
            st.pyplot(fig1)
        else:
            st.warning("No hay datos suficientes con los filtros seleccionados.")
            
    with col2:
        st.subheader("Top 10 Aperturas más Equilibradas")
        # Calcular equilibrio
        ap_res = df_filtered.groupby('opening_name')['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
        ap_res['total'] = df_filtered['opening_name'].value_counts()
        
        # Filtrar aperturas comunes para evitar anomalías de pocos datos
        ap_pop = ap_res[ap_res['total'] >= 25].copy()
        
        if not ap_pop.empty:
            ap_pop['balance_metric'] = abs(ap_pop.get('white', 0) - ap_pop.get('black', 0))
            top_bal = ap_pop.sort_values(by='balance_metric').head(10)
            
            fig2, ax2 = plt.subplots(figsize=(8, 5.5))
            top_bal[['white', 'draw', 'black']].plot(kind='barh', stacked=True, 
                                                    color=['#ece0d1', '#967bb6', '#3c2f2f'], ax=ax2)
            ax2.set_xlabel("Porcentaje (%)")
            ax2.set_ylabel("Apertura")
            ax2.legend(["Blancas", "Tablas", "Negras"], loc='lower right')
            st.pyplot(fig2)
        else:
            st.warning("No hay suficientes registros para calcular aperturas populares.")

# --- TAB 2: TIEMPOS Y RITMO ---
with tab2:
    st.header("Análisis del Ritmo y Control del Tiempo")
    
    col1_t, col2_t = st.columns(2)
    
    with col1_t:
        st.subheader("Tasa de Victoria por Categoría de Tiempo")
        ti_stats = df_filtered.groupby('time_control_category')['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
        
        if not ti_stats.empty:
            fig3, ax3 = plt.subplots(figsize=(8, 5))
            ti_stats.plot(kind='bar', stacked=True, color=['#3c2f2f', '#967bb6', '#ece0d1'], ax=ax3)
            ax3.set_ylabel("Porcentaje (%)")
            ax3.set_xlabel("Categoría")
            plt.xticks(rotation=45)
            st.pyplot(fig3)
        else:
            st.warning("Datos no disponibles.")
            
    with col2_t:
        st.markdown("""
        ### Descubrimientos de ritmo y tiempo:
        * Las partidas de ritmo rápido (**Rapid** y **Blitz**) constituyen la mayor parte del volumen del juego en línea.
        * Las partidas **Bullet** (ultra-rápidas, menos de 3 minutos) muestran una variabilidad drásticamente alta, lo que a menudo beneficia ligeramente al jugador con piezas oscuras debido a la presión extrema de tiempo.
        * El porcentaje de empates (**tablas**) incrementa visiblemente en formatos con controles de tiempo más prolongados (**Classical**).
        """)

# --- TAB 3: FINALES DECISIVOS ---
with tab3:
    st.header("¿Cómo se definen y terminan las partidas?")
    col1_f, col2_f = st.columns(2)
    
    # Preparar datos traducidos
    df_dec_t = df_filtered[df_filtered['winner'] != 'draw'].copy()
    traductor = {'mate': 'Jaque Mate', 'resign': 'Abandono', 'outoftime': 'Tiempo Agotado'}
    df_dec_t['victory_status_es'] = df_dec_t['victory_status'].map(traductor)
    
    with col1_f:
        st.subheader("Proporciones de Victorias Decisivas")
        conteos = df_dec_t['victory_status_es'].value_counts()
        
        if not conteos.empty:
            fig4, ax4 = plt.subplots(figsize=(6, 6))
            colores = ['#ff9999','#66b3ff','#99ff99']
            ax4.pie(conteos, labels=conteos.index, autopct='%1.1f%%', startangle=140, colors=colores,
                    wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
            st.pyplot(fig4)
        else:
            st.warning("No hay victorias registradas para este conjunto filtrado.")
            
    with col2_f:
        st.subheader("Distribución de Jugadas (Movimientos)")
        if not df_dec_t.empty:
            fig5, ax5 = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df_dec_t, x='victory_status_es', y='turns', palette='Set2', ax=ax5)
            ax5.set_xlabel("Estado de Finalización")
            ax5.set_ylabel("Número de Jugadas (Turnos)")
            st.pyplot(fig5)
        else:
            st.warning("Sin datos para graficar.")

# --- TAB 4: MÓDULO PREDICTOR (IA) ---
with tab4:
    st.header("Simulador y Predictor de Ganador")
    st.markdown("Ingresa los ratings de los competidores y selecciona una apertura para calcular la probabilidad de victoria.")
    
    col1_p, col2_p = st.columns(2)
    
    with col1_p:
        rating_blanco = st.number_input("Rating del Jugador Blanco (Elo):", min_value=500, max_value=3000, value=1500, step=10)
        rating_negro = st.number_input("Rating del Jugador Negro (Elo):", min_value=500, max_value=3000, value=1500, step=10)
        
        # Seleccionar apertura para predicción
        todas_aperturas = sorted(df['opening_name'].unique())
        apertura_sel = st.selectbox("Selecciona una Apertura:", options=todas_aperturas, index=0)
        
    with col2_p:
        st.subheader("Resultado del Modelo Predictor")
        
        # Formatear la entrada para el clasificador de Bosque Aleatorio
        dif_el = rating_blanco - rating_negro
        apertura_encoded = le_opening.transform([apertura_sel])[0]
        
        vector_entrada = pd.DataFrame([[
            rating_blanco, 
            rating_negro, 
            dif_el, 
            apertura_encoded
        ]], columns=['white_rating', 'black_rating', 'rating_difference', 'opening_encoded'])
        
        # Predecir
        prediccion = model.predict(vector_entrada)[0]
        probabilidades = model.predict_proba(vector_entrada)[0]
        clases_modelo = model.classes_  # usualmente ['black', 'draw', 'white']
        
        # Mostrar resultados formateados
        traductor_ganador = {'white': 'Las Blancas ⚪', 'black': 'Las Negras ⚫', 'draw': 'Tablas 🤝'}
        st.markdown(f"El modelo predice que ganarán: **{traductor_ganador.get(prediccion)}**")
        
        # Graficar gráfico de barras de probabilidades estimadas
        fig6, ax6 = plt.subplots(figsize=(6, 3))
        nombres_clases = [traductor_ganador.get(clase) for clase in clases_modelo]
        sns.barplot(x=probabilidades * 100, y=nombres_clases, palette='viridis', ax=ax6)
        ax6.set_xlabel("Probabilidad de Éxito (%)")
        ax6.set_xlim(0, 100)
        st.pyplot(fig6)
