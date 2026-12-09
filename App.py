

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

# Estilo CSS de Diseñador UI/UX profesional
st.markdown("""
    <style>
        .main { background-color: #0e1117; color: #ffffff; }
        .stTabs [data-baseweb="tab-list"] { background-color: #1b1e26; border-radius: 10px; padding: 6px; }
        .stTabs [data-baseweb="tab"] { color: #b0bec5; font-weight: bold; padding: 12px 24px; border-radius: 6px; }
        .stTabs [aria-selected="true"] { color: #00e676 !important; border-bottom-color: #00e676 !important; }
        .metric-card { background-color: #1b1e26; padding: 20px; border-radius: 12px; border: 1px solid #2e3440; box-shadow: 0 4px 10px rgba(0,0,0,0.3); }
        .tech-tag { background-color: #1b1e26; color: #00e676; padding: 8px 16px; border-radius: 8px; border-left: 4px solid #00e676; font-size: 14px; margin-bottom: 15px; font-weight: 500; }
        .sidebar .sidebar-content { background-color: #0e1117; }
    </style>
""", unsafe_allow_html=True)

# --- CARGA Y LIMPIEZA DE DATOS (CON CACHÉ) ---
@st.cache_data
def load_data():
    paths_to_try = [
        '/content/drive/MyDrive/Colab Notebooks/games.csv',
        'games.csv'
    ]
    data = None
    for path in paths_to_try:
        try:
            data = pd.read_csv(path)
            break
        except:
            continue
            
    if data is None:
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

# --- ENCABEZADO PRINCIPAL ESTILIZADO CON IMAGEN ---
st.image("https://images.unsplash.com/photo-1529699211952-734e80c4d42b?auto=format&fit=crop&w=1200&q=80", use_container_width=True)

st.title("♟️ Chess Analytics Studio: El Arte de Ganar")
st.markdown("""
Bienvenido al portal de analítica avanzada donde exploramos y descubrimos los patrones de éxito
detrás de más de **20,000 partidas** jugadas en la plataforma Lichess. ¿Es el Elo, la apertura o el tiempo lo que define la victoria?
""")
st.markdown("--- ")

# --- BARRA LATERAL PERSONALIZADA ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2916/2916315.png", width=90)
st.sidebar.header("⚙️ Filtros Avanzados")
st.sidebar.markdown("Refina el conjunto de datos dinámicamente:")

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

# Métricas de la barra lateral
st.sidebar.markdown("--- ")
st.sidebar.subheader("📈 Resumen Dinámico")
col_m1, col_m2 = st.sidebar.columns(2)
with col_m1:
    st.metric(
