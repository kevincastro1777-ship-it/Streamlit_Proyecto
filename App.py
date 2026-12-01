%%writefile app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Configuración de página de Streamlit
st.set_page_config(
    page_title="Chess Analytics Dashboard",
    page_icon="♟️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Aplicación de Estilo Oscuro mediante CSS personalizado
st.markdown('''
    <style>
        .stApp {
            background-color: #0E1117;
            color: #FFFFFF;
        }
        [data-testid="stSidebar"] {
            background-color: #1A1D24;
        }
        .kpi-card {
            background-color: #1F232A;
            border-radius: 10px;
            padding: 15px;
            text-align: center;
            border-left: 5px solid #4CAF50;
            box-shadow: 2px 2px 10px rgba(0,0,0,0.5);
        }
        .kpi-title {
            font-size: 14px;
            color: #A0AAB5;
            margin-bottom: 5px;
        }
        .kpi-value {
            font-size: 24px;
            font-weight: bold;
            color: #FFFFFF;
        }
    </style>
''', unsafe_allow_html=True)

# Función para cargar y procesar datos de forma optimizada
@st.cache_data
def load_data():
    paths = [
        'games.csv',
        'data/games.csv',
        'games.csv'
    ]
    df = None
    for path in paths:
        try:
            df = pd.read_csv(path)
            break
        except Exception:
            continue

    if df is None:
        st.error("No se pudo encontrar el archivo 'games.csv'. Por favor, asegúrate de colocarlo en la carpeta 'data/' o en la raíz.")
        st.stop()

    df = df.drop_duplicates(subset=['id'])
    df = df.dropna(subset=['winner', 'white_rating', 'black_rating', 'turns', 'victory_status'])

    df['avg_elo'] = (df['white_rating'] + df['black_rating']) / 2
    df['elo_difference'] = df['white_rating'] - df['black_rating']
    df['abs_elo_difference'] = df['elo_difference'].abs()

    def is_upset(row):
        if row['winner'] == 'white' and row['white_rating'] < row['black_rating']:
            return True
        elif row['winner'] == 'black' and row['black_rating'] < row['white_rating']:
            return True
        return False

    df['is_upset'] = df.apply(is_upset, axis=1)
    return df

try:
    df = load_data()
except Exception as e:
    st.error(f"Error cargando los datos: {e}")
    st.stop()

# --- MENÚ LATERAL DE FILTROS ---
st.sidebar.image("https://images.unsplash.com/photo-1529699211952-734e80c4d42b?auto=format&fit=crop&w=200&q=80", width=200)
st.sidebar.title("Filtros de Búsqueda")

rated_options = df['rated'].unique()
selected_rated = st.sidebar.multiselect(
    "Tipo de Partida:",
    options=rated_options,
    default=list(rated_options),
    format_func=lambda x: "Clasificada (Rated)" if x else "Amistosa (Unrated)"
)

winner_options = df['winner'].unique()
selected_winner = st.sidebar.multiselect(
    "Ganador:",
    options=winner_options,
    default=list(winner_options),
    format_func=lambda x: x.capitalize()
)

victory_options = df['victory_status'].unique()
selected_victory = st.sidebar.multiselect(
    "Forma de Finalización:",
    options=victory_options,
    default=list(victory_options),
    format_func=lambda x: x.capitalize()
)

min_elo = int(df['avg_elo'].min())
max_elo = int(df['avg_elo'].max())
selected_elo_range = st.sidebar.slider(
    "Rango de ELO Promedio:",
    min_value=min_elo,
    max_value=max_elo,
    value=(min_elo, max_elo)
)

top_openings = df['opening_name'].value_counts().head(50).index.tolist()
selected_openings = st.sidebar.multiselect(
    "Aperturas (Top 50 más comunes):",
    options=top_openings,
    default=[]
)

df_filtered = df[
    (df['rated'].isin(selected_rated)) &
    (df['winner'].isin(selected_winner)) &
    (df['victory_status'].isin(selected_victory)) &
    (df['avg_elo'] >= selected_elo_range[0]) &
    (df['avg_elo'] <= selected_elo_range[1])
]

if selected_openings:
    df_filtered = df_filtered[df_filtered['opening_name'].isin(selected_openings)]

# --- CONTENIDO PRINCIPAL ---
st.title("♟️ Chess Analytics Dashboard")
st.markdown("Análisis avanzado y visualizaciones de partidas de ajedrez basadas en Lichess.")

if df_filtered.empty:
    st.warning("⚠️ No hay datos que coincidan con los filtros seleccionados.")
    st.stop()

# KPIs
col1, col2, col3, col4, col5, col6 = st.columns(6)
total_partidas = len(df_filtered)
win_white = (df_filtered['winner'] == 'white').sum() / total_partidas * 100 if total_partidas > 0 else 0
win_black = (df_filtered['winner'] == 'black').sum() / total_partidas * 100 if total_partidas > 0 else 0
draws = (df_filtered['winner'] == 'draw').sum() / total_partidas * 100 if total_partidas > 0 else 0
promedio_elo = df_filtered['avg_elo'].mean()
promedio_turnos = df_filtered['turns'].mean()

with col1:
    st.markdown(f'<div class="kpi-card"><div class="kpi-title">Total Partidas</div><div class="kpi-value">{total_partidas:,}</div></div>', unsafe_allow_html=True)
with col2:
    st.markdown(f'<div class="kpi-card"><div class="kpi-title">Victorias Blancas</div><div class="kpi-value">{win_white:.1f}%</div></div>', unsafe_allow_html=True)
with col3:
    st.markdown(f'<div class="kpi-card"><div class="kpi-title">Victorias Negras</div><div class="kpi-value">{win_black:.1f}%</div></div>', unsafe_allow_html=True)
with col4:
    st.markdown(f'<div class="kpi-card"><div class="kpi-title">Empates</div><div class="kpi-value">{draws:.1f}%</div></div>', unsafe_allow_html=True)
with col5:
    st.markdown(f'<div class="kpi-card"><div class="kpi-title">ELO Promedio</div><div class="kpi-value">{int(promedio_elo)}</div></div>', unsafe_allow_html=True)
with col6:
    st.markdown(f'<div class="kpi-card"><div class="kpi-title">Promedio Turnos</div><div class="kpi-value">{promedio_turnos:.1f}</div></div>', unsafe_allow_html=True)

st.markdown("---")

# Sección 1
g_col1, g_col2 = st.columns(2)
with g_col1:
    winner_counts = df_filtered['winner'].value_counts().reset_index()
    winner_counts.columns = ['winner', 'count']
    fig1 = px.pie(
        winner_counts,
        values='count',
        names='winner',
        hole=0.4,
        title="1. Distribución de Ganadores",
        color='winner',
        color_discrete_map={'white': '#FFFFFF', 'black': '#4CAF50', 'draw': '#808080'}
    )
    fig1.update_layout(template="plotly_dark")
    st.plotly_chart(fig1, use_container_width=True)

with g_col2:
    victory_counts = df_filtered['victory_status'].value_counts().reset_index()
    victory_counts.columns = ['victory_status', 'count']
    fig2 = px.bar(
        victory_counts,
        x='victory_status',
        y='count',
        title="2. Formas de Finalización",
        labels={'victory_status': 'Estado de Victoria', 'count': 'Total'},
        color_discrete_sequence=['#4CAF50']
    )
    fig2.update_layout(template="plotly_dark")
    st.plotly_chart(fig2, use_container_width=True)

# Sección 2
g_col3, g_col4 = st.columns(2)
with g_col3:
    fig3 = px.scatter(
        df_filtered.sample(min(len(df_filtered), 1500)),
        x='white_rating',
        y='black_rating',
        color='winner',
        title="3. Comparación de ELO (Blancas vs Negras)",
        labels={'white_rating': 'ELO Blancas', 'black_rating': 'ELO Negras'},
        color_discrete_map={'white': '#FFFFFF', 'black': '#4CAF50', 'draw': '#808080'},
        opacity=0.6
    )
    fig3.update_layout(template="plotly_dark")
    st.plotly_chart(fig3, use_container_width=True)

with g_col4:
    fig4 = go.Figure()
    fig4.add_trace(go.Histogram(x=df_filtered['white_rating'], name='Blancas', marker_color='#FFFFFF', opacity=0.75))
    fig4.add_trace(go.Histogram(x=df_filtered['black_rating'], name='Negras', marker_color='#4CAF50', opacity=0.75))
    fig4.update_layout(
        title_text='4. Distribución de puntuaciones ELO',
        xaxis_title_text='Puntuación ELO',
        yaxis_title_text='Frecuencia',
        barmode='overlay',
        template="plotly_dark"
    )
    st.plotly_chart(fig4, use_container_width=True)

# Sección 3
g_col5, g_col6 = st.columns(2)
with g_col5:
    top_10_openings = df_filtered['opening_name'].value_counts().head(10).reset_index()
    top_10_openings.columns = ['opening_name', 'count']
    fig5 = px.bar(
        top_10_openings,
        y='opening_name',
        x='count',
        orientation='h',
        title="5. Top 10 Aperturas Más Utilizadas",
        labels={'opening_name': 'Apertura', 'count': 'Frecuencia'},
        color_discrete_sequence=['#4CAF50']
    )
    fig5.update_layout(template="plotly_dark", yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig5, use_container_width=True)

with g_col6:
    top_5_ops = df_filtered['opening_name'].value_counts().head(5).index
    df_top_ops = df_filtered[df_filtered['opening_name'].isin(top_5_ops)]
    opening_wins = df_top_ops.groupby(['opening_name', 'winner']).size().unstack(fill_value=0)
    opening_wins_pct = opening_wins.div(opening_wins.sum(axis=1), axis=0) * 100
    opening_wins_pct = opening_wins_pct.reset_index()

    fig6 = px.bar(
        opening_wins_pct,
        x='opening_name',
        y=list(opening_wins_pct.columns[1:]),
        title="6. Resultado (%) de las 5 Aperturas Más Comunes",
        labels={'value': 'Porcentaje (%)', 'opening_name': 'Apertura'},
        color_discrete_map={'white': '#FFFFFF', 'black': '#4CAF50', 'draw': '#808080'}
    )
    fig6.update_layout(template="plotly_dark", barmode='stack')
    st.plotly_chart(fig6, use_container_width=True)

# Sección 4
g_col7, g_col8 = st.columns(2)
with g_col7:
    fig7 = px.box(
        df_filtered,
        x='winner',
        y='turns',
        color='winner',
        title="7. Distribución de Turnos por Resultado",
        labels={'winner': 'Ganador', 'turns': 'Turnos'},
        color_discrete_map={'white': '#FFFFFF', 'black': '#4CAF50', 'draw': '#808080'}
    )
    fig7.update_layout(template="plotly_dark")
    st.plotly_chart(fig7, use_container_width=True)

with g_col8:
    rated_counts = df_filtered['rated'].value_counts().reset_index()
    rated_counts.columns = ['rated', 'count']
    rated_counts['rated'] = rated_counts['rated'].map({True: 'Clasificada', False: 'Amistosa'})
    fig8 = px.bar(
        rated_counts,
        x='rated',
        y='count',
        title="8. Comparación: Clasificadas vs Amistosas",
        labels={'rated': 'Tipo', 'count': 'Total'},
        color='rated',
        color_discrete_map={'Clasificada': '#4CAF50', 'Amistosa': '#808080'}
    )
    fig8.update_layout(template="plotly_dark")
    st.plotly_chart(fig8, use_container_width=True)

# Sección 5
g_col9, g_col10 = st.columns(2)
with g_col9:
    fig9 = px.histogram(
        df_filtered,
        x='elo_difference',
        color='winner',
        title="9. Distribución de Resultados según Diferencia de ELO",
        labels={'elo_difference': 'Diferencia ELO (Blancas - Negras)'},
        color_discrete_map={'white': '#FFFFFF', 'black': '#4CAF50', 'draw': '#808080'},
        barmode='overlay'
    )
    fig9.update_layout(template="plotly_dark")
    st.plotly_chart(fig9, use_container_width=True)

with g_col10:
    upset_counts = df_filtered['is_upset'].value_counts().reset_index()
    upset_counts.columns = ['is_upset', 'count']
    upset_counts['is_upset'] = upset_counts['is_upset'].map({True: 'Victoria Inesperada', False: 'Lógico / Empate'})
    fig10 = px.pie(
        upset_counts,
        values='count',
        names='is_upset',
        hole=0.4,
        title="10. Análisis de Victorias Inesperadas (Upsets)",
        color='is_upset',
        color_discrete_map={'Victoria Inesperada': '#4CAF50', 'Lógico / Empate': '#1F232A'}
    )
    fig10.update_layout(template="plotly_dark")
    st.plotly_chart(fig10, use_container_width=True)
