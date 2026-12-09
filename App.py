
app_github_code = """
# ==============================================================================
# ARCHIVO: app.py (Dashboard de Ajedrez Profesional - Presentación Premium)
# ==============================================================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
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

# Estilo CSS personalizado para adaptar la paleta oscura y verde esmeralda
st.markdown("""
    <style>
        .main { background-color: #0e1117; color: #ffffff; }
        .stTabs [data-baseweb="tab-list"] { background-color: #1b1e26; border-radius: 8px; padding: 5px; }
        .stTabs [data-baseweb="tab"] { color: #b0bec5; font-weight: bold; padding: 10px 20px; }
        .stTabs [aria-selected="true"] { color: #00e676 !important; border-bottom-color: #00e676 !important; }
        .metric-card { background-color: #1b1e26; padding: 20px; border-radius: 10px; border: 1px solid #2e3440; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
        .tech-tag { background-color: #2e3440; color: #00e676; padding: 6px 12px; border-radius: 4px; font-size: 13px; font-family: monospace; display: inline-block; margin-bottom: 10px; }
    </style>
""", unsafe_allow_html=True)

# --- CARGA Y LIMPIEZA DE DATOS (CON CACHÉ) ---
@st.cache_data
def load_data():
    file_path = 'games.csv'
    try:
        data = pd.read_csv(file_path)
    except:
        url = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-07-28/chess.csv"
        data = pd.read_csv(url)

    cols_to_drop = ['id', 'created_at', 'last_move_at', 'white_id', 'black_id', 'moves', 'opening_eco']
    data_cleaned = data.drop(columns=[col for col in cols_to_drop if col in data.columns])
    data_cleaned['rating_difference'] = data_cleaned['white_rating'] - data_cleaned['black_rating']
    data_cleaned['abs_rating_difference'] = data_cleaned['rating_difference'].abs()
    data_cleaned['is_white_higher_rated'] = data_cleaned['white_rating'] > data_cleaned['black_rating']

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

# --- ENTRENAMIENTO DE IA (CON CACHÉ) ---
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
st.title("♟️ Chess Analytics Studio: El Arte de Ganar")
st.markdown("""
Bienvenido al portal de analítica avanzada donde exploramos y descubrimos los patrones de éxito 
detrás de más de **20,000 partidas** jugadas en la plataforma Lichess.
""")
st.markdown("--- ")

# --- BARRA LATERAL PERSONALIZADA ---
st.sidebar.header("⚙️ Panel de Control y Filtros")
st.sidebar.markdown("Filtra los datos para ajustar dinámicamente las métricas de los gráficos:")

partidas_tipo = st.sidebar.multiselect(
    "Tipo de Partida:",
    options=[True, False],
    default=[True, False],
    format_func=lambda x: "🏆 Competitivas (Ranked)" if x else "👥 Casuales"
)

controles_tiempo = st.sidebar.multiselect(
    "Ritmo de Juego:",
    options=list(df['time_control_category'].unique()),
    default=list(df['time_control_category'].unique())
)

# Filtrado de Datos
df_filtered = df[
    (df['rated'].isin(partidas_tipo)) &
    (df['time_control_category'].isin(controles_tiempo))
]

# Métricas KPI en barra lateral con contenedor estilizado
st.sidebar.markdown("--- ")
st.sidebar.subheader("📈 Métricas del Filtro")
col_m1, col_m2 = st.sidebar.columns(2)
with col_m1:
    st.metric("Partidas", f"{df_filtered.shape[0]:,}")
with col_m2:
    if not df_filtered.empty:
        win_w = (df_filtered['winner'] == 'white').mean() * 100
        st.metric("Victorias Blancas", f"{win_w:.1f}%")
    else:
        st.metric("Victorias Blancas", "N/A")

# --- PANELES DE NAVEGACIÓN PRINCIPAL (TABS) ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Los 5 Factores Clave",
    "👑 Aperturas Equilibradas",
    "⏱️ Reloj y Tiempo",
    "🎯 Finales Decisivos",
    "🔮 Predicciones con IA"
])

# Configuración de estilos para matplotlib consistente con Streamlit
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

# --- TAB 1: LOS 5 FACTORES CLAVE ---
with tab1:
    st.markdown("### 🔬 Los 5 Factores de Victoria Analizados")
    
    # Factor 1: Rating
    st.markdown("#### 1. La Ventaja del Rating (Elo)")
    bins = [0, 50, 100, 200, 400, 1000]
    labels = ['0-50 (Igualados)', '51-100', '101-200', '201-400', '400+ (Mucha Ventaja)']
    df_filtered['elo_diff_range'] = pd.cut(df_filtered['abs_rating_difference'], bins=bins, labels=labels)
    df_decisive_elo = df_filtered[df_filtered['winner'] != 'draw'].copy()
    df_decisive_elo['higher_rated_won'] = (
        ((df_decisive_elo['winner'] == 'white') & df_decisive_elo['is_white_higher_rated']) |
        ((df_decisive_elo['winner'] == 'black') & ~df_decisive_elo['is_white_higher_rated'])
    )
    rating_impact = df_decisive_elo.groupby('elo_diff_range', observed=False)['higher_rated_won'].mean() * 100
    
    fig1, ax1 = plt.subplots(figsize=(10, 3))
    sns.barplot(x=rating_impact.index, y=rating_impact.values, ax=ax1, palette='Greens_d', hue=rating_impact.index, legend=False)
    ax1.set_ylabel('% Victorias del Favorito')
    ax1.set_ylim(40, 100)
    for i, val in enumerate(rating_impact.values):
        ax1.text(i, val + 1, f'{val:.1f}%', ha='center', color='white', weight='bold')
    st.pyplot(fig1)
    
    col1_f, col2_f = st.columns(2)
    with col1_f:
        st.markdown("#### 2. Ventaja Histórica de Salida (Blancas)")
        win_counts = df_filtered['winner'].value_counts(normalize=True) * 100
        fig2, ax2 = plt.subplots(figsize=(6, 6))
        ax2.pie([win_counts.get('white', 0), win_counts.get('black', 0), win_counts.get('draw', 0)], 
                labels=['Blancas', 'Negras', 'Tablas'], autopct='%1.1f%%', colors=['#ece0d1', '#00e676', '#546e7a'],
                textprops={'color': '#ffffff', 'weight': 'bold'},
                wedgeprops={'edgecolor': '#0e1117', 'linewidth': 2})
        st.pyplot(fig2)
        
    with col2_f:
        st.markdown("#### 3. Profundidad de Teoría de Aperturas")
        fig3, ax3 = plt.subplots(figsize=(8, 6))
        sns.boxplot(data=df_filtered, x='winner', y='opening_ply', ax=ax3, palette={'white': '#ece0d1', 'black': '#00e676', 'draw': '#546e7a'}, hue='winner', legend=False)
        ax3.set_ylabel('Profundidad de Apertura')
        st.pyplot(fig3)

# --- TAB 2: APERTURAS EQUILIBRADAS ---
with tab2:
    st.markdown("### 👑 Las 10 Aperturas Más Equilibradas")
    ap_res = df_filtered.groupby('opening_name')['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
    ap_res['total_partidas'] = df_filtered['opening_name'].value_counts()
    ap_pop = ap_res[ap_res['total_partidas'] >= 25].copy()
    
    if not ap_pop.empty:
        ap_pop['balance_metric'] = abs(ap_pop['white'] - ap_pop['black'])
        top_10_bal = ap_pop.sort_values(by='balance_metric').head(10)
        
        fig4, ax4 = plt.subplots(figsize=(10, 6))
        top_10_bal[['white', 'draw', 'black']].plot(kind='barh', stacked=True, color=['#ece0d1', '#546e7a', '#00e676'], ax=ax4)
        ax4.set_xlabel('Distribución de Resultados (%)')
        ax4.set_ylabel('')
        st.pyplot(fig4)
    else:
        st.warning("No hay suficientes datos para el filtro seleccionado.")

# --- TAB 3: RELOJ Y TIEMPO ---
with tab3:
    st.markdown("### ⏱️ Influencia del Tiempo de Juego")
    ti_stats = df_filtered.groupby('time_control_category')['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
    
    if not ti_stats.empty:
        fig5, ax5 = plt.subplots(figsize=(10, 5))
        ti_stats.plot(kind='bar', stacked=True, color=['#00e676', '#546e7a', '#ece0d1'], ax=ax5)
        ax5.set_ylabel('Porcentaje de Victorias (%)')
        st.pyplot(fig5)
    else:
        st.warning("Sin datos para mostrar.")

# --- TAB 4: FINALES DECISIVOS ---
with tab4:
    st.markdown("### 🎯 Análisis de Finales de Partida")
    df_dec = df_filtered[df_filtered['winner'] != 'draw'].copy()
    traductor = {'mate': 'Jaque Mate', 'resign': 'Abandono', 'outoftime': 'Tiempo Agotado'}
    df_dec['victory_status_es'] = df_dec['victory_status'].map(traductor)
    
    conteos = df_dec['victory_status_es'].value_counts()
    if not conteos.empty:
        fig6, ax6 = plt.subplots(figsize=(8, 5))
        sns.barplot(x=conteos.index, y=conteos.values, ax=ax6, palette='Greens_d', hue=conteos.index, legend=False)
        ax6.set_ylabel('Cantidad de Partidas')
        st.pyplot(fig6)
    else:
        st.warning("No hay suficientes datos decisivos.")

# --- TAB 5: IA PREDICTORA ---
with tab5:
    st.markdown("### 🔮 Simulador Táctico con Machine Learning")
    col1, col2 = st.columns(2)
    
    with col1:
        rating_blanco = st.number_input("Elo Blancas ⚪:", min_value=500, max_value=3000, value=1500, step=25)
        rating_negro = st.number_input("Elo Negras ⚫:", min_value=500, max_value=3000, value=1500, step=25)
        todas_aperturas = sorted(df['opening_name'].unique())
        apertura_sel = st.selectbox("Selecciona Apertura:", options=todas_aperturas)
        
    with col2:
        dif_el = rating_blanco - rating_negro
        apertura_encoded = le_opening.transform([apertura_sel])[0]
        
        vector = pd.DataFrame([[rating_blanco, rating_negro, dif_el, apertura_encoded]],
                             columns=['white_rating', 'black_rating', 'rating_difference', 'opening_encoded'])
        
        prediccion = model.predict(vector)[0]
        probabilidades = model.predict_proba(vector)[0]
        clases = model.classes_
        
        traductor_ganador = {'white': 'Las Blancas ⚪', 'black': 'Las Negras ⚫', 'draw': 'Tablas 🤝'}
        st.success(f"Resultado más Probable: {traductor_ganador.get(prediccion)}")
        
        fig7, ax7 = plt.subplots(figsize=(6, 3))
        nombres_clases = [traductor_ganador.get(clase) for clase in clases]
        sns.barplot(x=probabilidades * 100, y=nombres_clases, palette=['#00e676', '#546e7a', '#ece0d1'], ax=ax7)
        ax7.set_xlabel('Confianza (%)')
        st.pyplot(fig7)
"""

with open("app.py", "w", encoding="utf-8") as f:
    f.write(app_github_code)

print("¡El código de producción de tu dashboard ha sido guardado exitosamente en 'app.py'!")
"""
