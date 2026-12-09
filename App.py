
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# --- CONFIGURACIÓN DE PÁGINA PREMIUM (UI/UX) ---
st.set_page_config(
    page_title="Chess Intelligence Hub",
    page_icon="♟️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- INYECCIÓN DE ESTILO CSS PERSONALIZADO (Acento Verde Esmeralda y Modo Oscuro) ---
st.markdown("""
    <style>
        /* Cambios globales de fondo y fuentes */
        .main {
            background-color: #0e1117;
            color: #ffffff;
        }
        
        /* Estilo general para contenedores de métricas */
        div[data-testid="stMetric"] {
            background-color: #1b1e26;
            border: 1px solid #2e3440;
            border-radius: 12px;
            padding: 15px 20px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.3);
            transition: transform 0.2s;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            border-color: #00e676;
        }
        
        /* Personalización de los textos de métricas */
        div[data-testid="stMetric"] label {
            color: #b0bec5 !important;
            font-weight: 600 !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #00e676 !important;
            font-family: 'Courier New', monospace;
        }

        /* Estilización de tarjetas para simulaciones u opciones */
        .css-1r6g72t, .stTabs {
            background-color: #0e1117;
        }
        
        /* Personalización de inputs y selectores */
        div[data-baseweb="select"] {
            border-radius: 8px;
        }
        
        /* Decoraciones sutiles */
        h1, h2, h3 {
            font-family: 'Helvetica Neue', Arial, sans-serif;
            letter-spacing: -0.5px;
        }
        
        .tech-tag {
            background-color: #1b1e26;
            padding: 4px 10px;
            border-radius: 6px;
            border-left: 3px solid #00e676;
            color: #eceff1;
            font-size: 14px;
        }
    </style>
""", unsafe_allow_html=True)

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
            if tiempo_base < 3: return 'Bullet (<3 min)'
            elif tiempo_base < 10: return 'Blitz (3-9 min)'
            elif tiempo_base < 30: return 'Rapid (10-29 min)'
            else: return 'Classical (>=30 min)'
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
st.image("https://images.unsplash.com/photo-1529699211952-734e80c4d42b?auto=format&fit=crop&w=1200&q=80", caption="Visualización de Inteligencia del Tablero - Enfoque Analítico", use_container_width=True)

st.title("♟️ Chess Intelligence Hub")
st.markdown("""
<div style='margin-bottom: 25px;'>
    <p style='color: #b0bec5; font-size: 1.15rem; line-height: 1.6;'>
        Plataforma analítica avanzada optimizada para descubrir patrones críticos de victoria sobre un dataset de 
        <strong>20,058 partidas</strong> de Lichess. Diseñado para ajedrecistas y científicos de datos.
    </p>
</div>
""", unsafe_allow_html=True)
st.markdown("--- ")

# --- BARRA LATERAL PERSONALIZADA (DARK SIDEBAR) ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2916/2916315.png", width=80)
st.sidebar.markdown("<h2 style='color: #ffffff; padding-top: 10px;'>⚙️ Configuración</h2>", unsafe_allow_html=True)
st.sidebar.markdown("Filtra los parámetros de análisis de forma global:")

partidas_tipo = st.sidebar.multiselect(
    "Tipo de Partidas:",
    options=[True, False],
    default=[True, False],
    format_func=lambda x: "🏆 Ranked (Competitivo)" if x else "👥 Casual (Amistoso)"
)

controles_tiempo = st.sidebar.multiselect(
    "Formatos de Tiempo:",
    options=df['time_control_category'].unique(),
    default=list(df['time_control_category'].unique())
)

# Filtro Dinámico
df_filtered = df[
    (df['rated'].isin(partidas_tipo)) &
    (df['time_control_category'].isin(controles_tiempo))
]

# Estadísticas del dataset filtrado en la barra lateral con estética UI/UX
st.sidebar.markdown("--- ")
st.sidebar.subheader("📊 Subset Activo")
col_met1, col_met2 = st.sidebar.columns(2)
with col_met1:
    st.metric("Partidas", f"{df_filtered.shape[0]:,}")
with col_met2:
    if df_filtered.shape[0] > 0:
        porc_blancas = (df_filtered['winner'] == 'white').mean() * 100
        st.metric("Wins Blancas", f"{porc_blancas:.1f}%")
    else:
        st.metric("Wins Blancas", "N/A")

# --- PANELES DE NAVEGACIÓN EN TABS (TECH ESQUEMA) ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Elo & Aperturas",
    "⏱️ Control de Tiempos",
    "🎯 Modos de Victoria",
    "🔮 Predicciones de IA"
])

# Configurar parámetros visuales de Matplotlib y Seaborn globales para que combinen con la interfaz oscura
plt.rcParams.update({
    'figure.facecolor': '#0e1117',
    'axes.facecolor': '#1b1e26',
    'text.color': '#ffffff',
    'axes.labelcolor': '#b0bec5',
    'xtick.color': '#b0bec5',
    'ytick.color': '#b0bec5',
    'grid.color': '#2e3440',
    'axes.edgecolor': '#2e3440'
})

# --- TAB 1: ELO & APERTURAS ---
with tab1:
    st.markdown("<div class='tech-tag'>Análisis de la ventaja teórica y el balance táctico de las aperturas</div>", unsafe_allow_html=True)
    st.write("")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Distribución de Ventaja (Elo) de acuerdo al Ganador")
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        df_dec = df_filtered[df_filtered['winner'] != 'draw']
        if not df_dec.empty:
            sns.kdeplot(data=df_dec, x='rating_difference', hue='winner', fill=True, 
                        palette={'white': '#ece0d1', 'black': '#00e676'}, alpha=0.5, ax=ax1)
            ax1.axvline(0, color='#e53935', linestyle='--', alpha=0.8, label='Igualdad')
            ax1.set_xlabel("Diferencia de Rating (Blancas - Negras)", fontsize=9)
            ax1.set_ylabel("Densidad de Frecuencia", fontsize=9)
            ax1.legend(['Blancas ganan', 'Negras ganan', 'Igualdad'])
            ax1.grid(True, linestyle=':', alpha=0.5)
            st.pyplot(fig1)
        else:
            st.warning("Sin datos para graficar. Ajusta los filtros de la barra lateral.")
            
    with col2:
        st.markdown("#### Rendimiento de las 10 Aperturas más Balanceadas")
        ap_res = df_filtered.groupby('opening_name')['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
        ap_res['total'] = df_filtered['opening_name'].value_counts()
        ap_pop = ap_res[ap_res['total'] >= 25].copy()
        
        if not ap_pop.empty:
            ap_pop['balance_metric'] = abs(ap_pop.get('white', 0) - ap_pop.get('black', 0))
            top_bal = ap_pop.sort_values(by='balance_metric').head(10)
            
            fig2, ax2 = plt.subplots(figsize=(8, 5.5))
            top_bal[['white', 'draw', 'black']].plot(kind='barh', stacked=True, 
                                                    color=['#ece0d1', '#546e7a', '#00e676'], ax=ax2)
            ax2.set_xlabel("Porcentaje de Distribución (%)", fontsize=9)
            ax2.set_ylabel("")
            ax2.legend(["Blancas (White)", "Tablas (Draw)", "Negras (Black)"], loc='lower right', facecolor='#1b1e26')
            ax2.grid(True, axis='x', linestyle=':', alpha=0.5)
            st.pyplot(fig2)
        else:
            st.warning("No se encontraron aperturas con volumen de partidas suficiente en este rango.")

# --- TAB 2: TIEMPOS Y RITMO ---
with tab2:
    st.markdown("<div class='tech-tag'>Impacto del tiempo disponible sobre el margen de victoria</div>", unsafe_allow_html=True)
    st.write("")
    
    col1_t, col2_t = st.columns([3, 2])
    
    with col1_t:
        st.markdown("#### Tasa de Éxito por Control de Tiempo")
        ti_stats = df_filtered.groupby('time_control_category')['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
        
        if not ti_stats.empty:
            fig3, ax3 = plt.subplots(figsize=(8, 5))
            ti_stats.plot(kind='bar', stacked=True, color=['#00e676', '#546e7a', '#ece0d1'], ax=ax3)
            ax3.set_ylabel("Porcentaje (%)", fontsize=9)
            ax3.set_xlabel("Categoría de Tiempo", fontsize=9)
            ax3.legend(["Negras (Black)", "Tablas (Draw)", "Blancas (White)"], facecolor='#1b1e26')
            plt.xticks(rotation=0)
            ax3.grid(True, axis='y', linestyle=':', alpha=0.5)
            st.pyplot(fig3)
        else:
            st.warning("Por favor selecciona categorías de tiempo válidas.")
            
    with col2_t:
        st.markdown("#### 💡 Comportamiento del Reloj")
        st.markdown("""
        <div style='background-color: #1b1e26; padding: 20px; border-radius: 10px; border: 1px solid #2e3440;'>
            <ul style='color: #eceff1; margin-bottom: 0;'>
                <li style='margin-bottom: 12px;'><strong>Ritmos Bullet & Blitz:</strong> La velocidad del juego beneficia el desequilibrio rápido. El error humano provocado por la falta de tiempo compensa las diferencias técnicas de Elo.</li>
                <li style='margin-bottom: 12px;'><strong>Formatos Rápidos:</strong> Con una precisión moderada, las blancas conservan una ventaja estadística constante del 49.8%.</li>
                <li><strong>Formato Clásico:</strong> La tasa de empates o tablas se duplica debido a la profundidad de los análisis tácticos en partidas lentas.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        st.image("https://images.unsplash.com/photo-1544081040-1d823ac74b98?auto=format&fit=crop&w=500&q=80", caption="Análisis de velocidad")

# --- TAB 3: FINALES DECISIVOS ---
with tab3:
    st.markdown("<div class='tech-tag'>Estudio cuantitativo sobre las condiciones reales de finalización de partidas</div>", unsafe_allow_html=True)
    st.write("")
    
    col1_f, col2_f = st.columns(2)
    
    df_dec_t = df_filtered[df_filtered['winner'] != 'draw'].copy()
    traductor = {'mate': 'Jaque Mate ⚔️', 'resign': 'Abandono (Resign) 🏳️', 'outoftime': 'Tiempo Agotado ⏱️'}
    df_dec_t['victory_status_es'] = df_dec_t['victory_status'].map(traductor)
    
    with col1_f:
        st.markdown("#### Porcentaje de Estados de Victoria Decisivos")
        conteos = df_dec_t['victory_status_es'].value_counts()
        
        if not conteos.empty:
            fig4, ax4 = plt.subplots(figsize=(6, 6))
            # Tonos esmeralda, negro tecnológico y gris de fondo
            colores_pie = ['#00e676', '#1b1e26', '#b0bec5']
            ax4.pie(conteos, labels=conteos.index, autopct='%1.1f%%', startangle=140, colors=colores_pie,
                    textprops={'color': '#ffffff', 'fontweight': 'bold'},
                    wedgeprops={'edgecolor': '#0e1117', 'linewidth': 3})
            st.pyplot(fig4)
        else:
            st.warning("Información insuficiente para la muestra seleccionada.")
            
    with col2_f:
        st.markdown("#### Duración de Partidas (Jugadas) por Estado de Final")
        if not df_dec_t.empty:
            fig5, ax5 = plt.subplots(figsize=(8, 5.2))
            sns.boxplot(data=df_dec_t, x='victory_status_es', y='turns', palette=['#00e676', '#546e7a', '#ece0d1'], ax=ax5)
            ax5.set_xlabel("")
            ax5.set_ylabel("Número Total de Movimientos (Turns)", fontsize=9)
            ax5.grid(True, axis='y', linestyle=':', alpha=0.5)
            st.pyplot(fig5)
        else:
            st.warning("Sin datos para renderizar la distribución.")

# --- TAB 4: IA PREDICTORA ---
with tab4:
    st.markdown("<div class='tech-tag'>Simulador táctico basado en clasificador de Bosques Aleatorios</div>", unsafe_allow_html=True)
    st.write("")
    
    col1_p, col2_p = st.columns(2)
    
    with col1_p:
        st.markdown("##### Parámetros del Encuentro")
        rating_blanco = st.number_input("Elo Blancas ⚪:", min_value=500, max_value=3000, value=1500, step=25)
        rating_negro = st.number_input("Elo Negras ⚫:", min_value=500, max_value=3000, value=1500, step=25)
        
        todas_aperturas = sorted(df['opening_name'].unique())
        apertura_sel = st.selectbox("Apertura a Evaluar:", options=todas_aperturas, index=0)
        
    with col2_p:
        st.markdown("##### Probabilidad de Éxito de la Partida")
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
        
        st.markdown(f"""
        <div style='background-color: #1b1e26; padding: 15px; border-left: 5px solid #00e676; border-radius: 8px; margin-bottom: 20px;'>
            <p style='margin: 0; font-size: 15px; color: #b0bec5;'>Predicción del Sistema:</p>
            <h3 style='margin: 5px 0 0 0; color: #00e676;'>{traductor_ganador.get(prediccion)}</h3>
        </div>
        """, unsafe_allow_html=True)
        
        # Gráfico de probabilidades
        fig6, ax6 = plt.subplots(figsize=(6, 3.2))
        nombres_clases = [traductor_ganador.get(clase) for clase in clases_modelo]
        sns.barplot(x=probabilidades * 100, y=nombres_clases, palette=['#00e676', '#546e7a', '#ece0d1'], ax=ax6)
        ax6.set_xlabel("Confianza del Algoritmo (%)", fontsize=9)
        ax6.set_xlim(0, 100)
        ax6.grid(True, axis='x', linestyle=':', alpha=0.5)
        st.pyplot(fig6)
