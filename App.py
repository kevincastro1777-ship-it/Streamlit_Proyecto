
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
st.markdown("\"\"
   <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }

    .stTabs [data-baseweb="tab-list"] {
        background-color: #1b1e26;
        border-radius: 10px;
        padding: 6px;
    }

    .stTabs [data-baseweb="tab"] {
        color: #b0bec5;
        font-weight: bold;
        padding: 12px 24px;
        border-radius: 6px;
    }

    .stTabs [aria-selected="true"] {
        color: #00e676 !important;
        border-bottom-color: #00e676 !important;
    }

    .metric-card {
        background-color: #1b1e26;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #2e3440;
        box-shadow: 0 4px 10px rgba(0,0,0,0.3);
    }

    .tech-tag {
        background-color: #1b1e26;
        color: #00e676;
        padding: 8px 16px;
        border-radius: 8px;
        border-left: 4px solid #00e676;
        font-size: 14px;
        margin-bottom: 15px;
        font-weight: 500;
    }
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
st.markdown("\"\"
Bienvenido al portal de analítica avanzada donde exploramos y descubrimos los patrones de éxito 
detrás de más de **20,000 partidas** jugadas en la plataforma Lichess. ¿Es el Elo, la apertura o el tiempo lo que define la victoria?
\"\"")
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
    st.metric("Partidas", f"{df_filtered.shape[0]:,}")
with col_m2:
    if not df_filtered.empty:
        win_w = (df_filtered['winner'] == 'white').mean() * 100
        st.metric("Winrate Blancas", f"{win_w:.1f}%")
    else:
        st.metric("Winrate Blancas", "N/A")

# --- PANELES DE NAVEGACIÓN PRINCIPAL (TABS) ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Los 5 Factores Clave",
    "👑 Aperturas de Éxito",
    "⏱️ Reloj y Tiempo",
    "🎯 Finales Decisivos",
    "🔮 Predicciones con IA"
])

# Estilo global de gráficos integrados con tema oscuro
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
    st.markdown("### 🔬 5 Factores Críticos de Victoria Analizados")
    st.markdown("<div class='tech-tag'>Análisis estadístico global del tablero y de los competidores</div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 1. Impacto del Elo (Rating Favorito)")
        bins = [0, 50, 100, 200, 400, 1000]
        labels = ['0-50 (Igualados)', '51-100', '101-200', '201-400', '400+ (Mucha Ventaja)']
        df_filtered['elo_diff_range'] = pd.cut(df_filtered['abs_rating_difference'], bins=bins, labels=labels)
        df_decisive_elo = df_filtered[df_filtered['winner'] != 'draw'].copy()
        df_decisive_elo['higher_rated_won'] = (
            ((df_decisive_elo['winner'] == 'white') & df_decisive_elo['is_white_higher_rated']) |
            ((df_decisive_elo['winner'] == 'black') & ~df_decisive_elo['is_white_higher_rated'])
        )
        rating_impact = df_decisive_elo.groupby('elo_diff_range', observed=False)['higher_rated_won'].mean() * 100
        
        fig1, ax1 = plt.subplots(figsize=(8, 4.5))
        sns.barplot(x=rating_impact.index, y=rating_impact.values, ax=ax1, palette='Greens_d', hue=rating_impact.index, legend=False)
        ax1.set_ylabel('% Victorias del Favorito')
        ax1.set_ylim(40, 100)
        for i, val in enumerate(rating_impact.values):
            ax1.text(i, val + 1, f'{val:.1f}%', ha='center', color='white', weight='bold', fontsize=9)
        st.pyplot(fig1)
        
        st.markdown("\"\"
        **Análisis del Elo:** Este gráfico de barras confirma que la superioridad en el rating es el factor dominante en el ajedrez decisivo. Con una diferencia menor a 50 puntos, la probabilidad está casi equilibrada en el ~51.6%. Sin embargo, si la diferencia de nivel supera los 400 puntos, la probabilidad de victoria del oponente fuerte se dispara exponencialmente al **86.2%**, demostrando el gran peso matemático del Elo.
        \"\"")
        
    with col2:
        st.markdown("#### 2. Ventaja de Salida (Piezas Blancas)")
        win_counts = df_filtered['winner'].value_counts(normalize=True) * 100
        fig2, ax2 = plt.subplots(figsize=(6, 4.5))
        ax2.pie([win_counts.get('white', 0), win_counts.get('black', 0), win_counts.get('draw', 0)], 
                labels=['Blancas', 'Negras', 'Tablas'], autopct='%1.1f%%', colors=['#ece0d1', '#00e676', '#546e7a'],
                textprops={'color': '#ffffff', 'weight': 'bold'},
                wedgeprops={'edgecolor': '#0e1117', 'linewidth': 2})
        st.pyplot(fig2)
        
        st.markdown("\"\"
        **Análisis de la Ventaja de Salida:** Las estadísticas confirman la ventaja del primer movimiento de las blancas con un **49.9%** de victorias frente al **45.4%** de las piezas negras. La iniciativa inicial limita la capacidad de error del jugador defensor, mientras que el porcentaje de empates se sitúa en un bajo pero crucial 4.7% en partidas de aficionados.
        \"\"")

    st.markdown("--- ")
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("#### 3. Profundidad de Teoría de Aperturas")
        fig3, ax3 = plt.subplots(figsize=(8, 4.5))
        sns.boxplot(data=df_filtered, x='winner', y='opening_ply', ax=ax3, palette={'white': '#ece0d1', 'black': '#00e676', 'draw': '#546e7a'}, hue='winner', legend=False)
        ax3.set_ylabel('Profundidad (Opening Ply)')
        ax3.set_xlabel('Ganador')
        st.pyplot(fig3)
        
        st.markdown("\"\"
        **Análisis de Profundidad Teórica:** El diagrama de caja y bigotes resalta que las partidas que finalizan en tablas exhiben una mediana de profundidad de teoría de apertura ('Opening Ply') notablemente superior en comparación con los triunfos rápidos. Seguir esquemas precalculados de apertura minimiza las fallas estructurales del juego y suele culminar en tablas.
        \"\"")
        
    with col4:
        st.markdown("#### 4 y 5. Presión Competitiva e Influencia de Turnos")
        st.markdown("\"\"
        <div style='background-color: #1b1e26; padding: 25px; border-radius: 12px; border: 1px solid #2e3440;'>
            <p style='color: #00e676; font-size: 18px; margin-top:0; font-weight:bold;'>💡 Conclusiones y Explicaciones de los Factores Clave</p>
            <ul style='color: #eceff1; margin-bottom: 0;'>
                <li style='margin-bottom: 10px;'><strong>Factor 4 (Presión Competitiva):</strong> En las partidas clasificatorias oficiales (Ranked), los jugadores adoptan posturas mucho más conservadoras y defensivas, lo cual reduce el número de errores catastróficos tempranos y aumenta la proporción de tablas. En contraposición, en las partidas casuales o amistosas, se asumen riesgos tácticos innecesarios, lo que acelera finales rápidos por jaque mate o abandono temprano.</li>
                <li><strong>Factor 5 (Control de Turnos):</strong> El número de turnos necesarios para consolidar una victoria está estrechamente ligado al ritmo de juego. Los formatos clásicos y pensados conducen a luchas posicionales extensas, mientras que los ritmos ultrarrápidos (Bullet/Blitz) fuerzan la finalización súbita de partidas debido a la presión asfixiante del reloj o colapsos por falta de tiempo.</li>
            </ul>
        </div>
        \"\"", unsafe_allow_html=True)

# --- TAB 2: APERTURAS ---
with tab2:
    st.markdown("### 👑 Las 10 Aperturas Más Balanceadas y de Alto Rendimiento")
    st.markdown("<div class='tech-tag'>Filtrado de aperturas populares jugadas en la muestra de datos</div>", unsafe_allow_html=True)
    
    ap_res = df_filtered.groupby('opening_name')['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
    ap_res['total_partidas'] = df_filtered['opening_name'].value_counts()
    ap_pop = ap_res[ap_res['total_partidas'] >= 25].copy()
    
    if not ap_pop.empty:
        ap_pop['balance_metric'] = abs(ap_pop['white'] - ap_pop['black'])
        top_10_bal = ap_pop.sort_values(by='balance_metric').head(10)
        
        col_g, col_t = st.columns([3, 2])
        
        with col_g:
            st.markdown("#### Distribución de Resultados (% de Victoria)")
            fig4, ax4 = plt.subplots(figsize=(9, 5))
            top_10_bal[['white', 'draw', 'black']].plot(kind='barh', stacked=True, color=['#ece0d1', '#546e7a', '#00e676'], ax=ax4)
            ax4.set_xlabel('Distribución de Resultados (%)')
            ax4.set_ylabel('')
            ax4.legend(['Blancas', 'Tablas', 'Negras'], facecolor='#1b1e26', edgecolor='#2e3440')
            st.pyplot(fig4)
            
            st.markdown("\"\"
            **Análisis del Balance de Aperturas:** Este gráfico detalla las líneas donde la brecha estadística de rendimiento entre ambos bandos es casi nula. Son líneas de juego óptimas para jugadores posicionales que buscan evitar grandes ventajas tempranas de espacio para el blanco y buscan batallas balanceadas.
            \"\"")
            
        with col_t:
            st.markdown("#### 📋 Datos de las Aperturas Más Balanceadas")
            st.dataframe(
                top_10_bal[['total_partidas', 'white', 'black', 'draw']].rename(columns={
                    'total_partidas': 'Partidas',
                    'white': '% Blancas',
                    'black': '% Negras',
                    'draw': '% Tablas'
                }).style.format('{:.1f}%', subset=['% Blancas', '% Negras', '% Tablas'])
            )
            
            st.markdown("\"\"
            **Soporte Métrico:** Los valores numéricos respaldan cómo estas variantes se aproximan al balance ideal del 50-50, lo que reduce drásticamente el sesgo favorable que por defecto poseen las piezas blancas.
            \"\"")
    else:
        st.warning("No hay suficientes datos para el filtro seleccionado.")

# --- TAB 3: RELOJ Y TIEMPO ---
with tab3:
    st.markdown("### ⏱️ Influencia del Tiempo en el Resultado")
    st.markdown("<div class='tech-tag'>Análisis cuantitativo de los ritmos de juego y comportamiento de victoria</div>", unsafe_allow_html=True)
    
    ti_stats = df_filtered.groupby('time_control_category')['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
    
    col_t1, col_t2 = st.columns([3, 2])
    
    with col_t1:
        if not ti_stats.empty:
            fig5, ax5 = plt.subplots(figsize=(8, 4.5))
            ti_stats.plot(kind='bar', stacked=True, color=['#00e676', '#546e7a', '#ece0d1'], ax=ax5)
            ax5.set_ylabel('Porcentaje de Victorias (%)')
            ax5.set_xlabel('')
            plt.xticks(rotation=0)
            st.pyplot(fig5)
            
            st.markdown("\"\"
            **Análisis de Ritmos:** Como puede apreciarse, en partidas ultrarrápidas (**Bullet**), el winrate de las negras se incrementa notablemente hasta un **52.6%**. El factor de velocidad extremo induce al error estratégico instantáneo, restando valor a la preparación teórica de las blancas y priorizando reflejos y control táctico.
            \"\"")
        else:
            st.warning("Sin datos para mostrar.")
            
    with col_t2:
        st.markdown("#### ⏱️ Comportamiento del Reloj")
        st.markdown("\"\"
        <div style='background-color: #1b1e26; padding: 20px; border-radius: 12px; border: 1px solid #2e3440;'>
            <ul style='color: #eceff1; margin-bottom: 0; padding-left: 1.2rem;'>
                <li style='margin-bottom: 12px;'><strong>Ritmos Rápidos (Bullet / Blitz):</strong> Benefician las victorias de las Negras por presión de tiempo y errores tácticos rápidos.</li>
                <li style='margin-bottom: 12px;'><strong>Formatos Clásicos (Lentos):</strong> Se duplica la probabilidad de tablas debido a la profundidad de cálculo estratégico permitido.</li>
            </ul>
        </div>
        \"\"", unsafe_allow_html=True)
        st.write("")
        st.image("https://images.unsplash.com/photo-1544081040-1d823ac74b98?auto=format&fit=crop&w=500&q=80")

# --- TAB 4: FINALES DECISIVOS ---
with tab4:
    st.markdown("### 🎯 ¿Cómo Terminaron las Victorias?")
    st.markdown("<div class='tech-tag'>Distribución de finales decisivos (Jaque Mate, Abandonos y Tiempo)</div>", unsafe_allow_html=True)
    
    df_dec = df_filtered[df_filtered['winner'] != 'draw'].copy()
    traductor = {'mate': 'Jaque Mate', 'resign': 'Abandono', 'outoftime': 'Tiempo Agotado'}
    df_dec['victory_status_es'] = df_dec['victory_status'].map(traductor)
    conteos = df_dec['victory_status_es'].value_counts()
    
    col_f1, col_f2 = st.columns(2)
    
    with col_f1:
        if not conteos.empty:
            fig6, ax6 = plt.subplots(figsize=(7, 4.5))
            sns.barplot(x=conteos.index, y=conteos.values, ax=ax6, palette='Greens_d', hue=conteos.index, legend=False)
            ax6.set_ylabel('Número de Partidas')
            st.pyplot(fig6)
            
            st.markdown("\"\"
            **Análisis de Métodos de Cierre:** El gráfico destaca que el **Abandono (Resign)** representa la forma más común en que concluyen las partidas, muy por encima de los mates directos en el tablero. Los jugadores optan por inclinar su rey una vez que la ventaja posicional o material de su adversario es incuestionable y teóricamente insalvable.
            \"\"")
        else:
            st.warning("Sin datos decisivos disponibles.")
            
    with col_f2:
        if not df_dec.empty:
            st.markdown("#### 📊 Distribución de Turnos por Fin de Partida")
            fig7, ax7 = plt.subplots(figsize=(7, 4.2))
            sns.boxplot(data=df_dec, x='victory_status_es', y='turns', palette=['#00e676', '#546e7a', '#ece0d1'], ax=ax7)
            ax7.set_ylabel('Movimientos (Turns)')
            ax7.set_xlabel('')
            st.pyplot(fig7)
            
            st.markdown("\"\"
            **Distribución por Movimientos:** Los mates se registran habitualmente en partidas significativamente más cortas debido a desatenciones tácticas fulminantes, mientras que los abandonos se extienden a lo largo de un mayor volumen de jugadas tras arduas luchas posicionales.
            \"\"")

# --- TAB 5: IA PREDICTORA ---
with tab5:
    st.markdown("### 🔮 Simulador Táctico Predictivo con IA")
    st.markdown("<div class='tech-tag'>Algoritmo de Bosques Aleatorios entrenado con +20,000 partidas en tiempo real</div>", unsafe_allow_html=True)
    
    col1_p, col2_p = st.columns(2)
    
    with col1_p:
        st.markdown("##### Configuración del Encuentro")
        rating_blanco = st.number_input("Elo Blancas ⚪:", min_value=500, max_value=3000, value=1500, step=25)
        rating_negro = st.number_input("Elo Negras ⚫:", min_value=500, max_value=3000, value=1500, step=25)
        todas_aperturas = sorted(df['opening_name'].unique())
        apertura_sel = st.selectbox("Apertura del Tablero:", options=todas_aperturas)
        
    with col2_p:
        dif_el = rating_blanco - rating_negro
        apertura_encoded = le_opening.transform([apertura_sel])[0]
        
        vector = pd.DataFrame([[rating_blanco, rating_negro, dif_el, apertura_encoded]],
                             columns=['white_rating', 'black_rating', 'rating_difference', 'opening_encoded'])
        
        prediccion = model.predict(vector)[0]
        probabilidades = model.predict_proba(vector)[0]
        clases = model.classes_
        
        traductor_ganador = {'white': 'Las Blancas ⚪', 'black': 'Las Negras ⚫', 'draw': 'Tablas 🤝'}
        
        st.markdown(f\"\"
        <div style='background-color: #1b1e26; padding: 20px; border-left: 5px solid #00e676; border-radius: 8px; margin-bottom: 20px;'>
            <p style='margin: 0; font-size: 14px; color: #b0bec5;'>Resultado más Probable:</p>
            <h3 style='margin: 5px 0 0 0; color: #00e676;'>{traductor_ganador.get(prediccion)}</h3>
        </div>
        \"\"", unsafe_allow_html=True)
        
        fig8, ax8 = plt.subplots(figsize=(6, 3))
        nombres_clases = [traductor_ganador.get(clase) for clase in clases]
        sns.barplot(x=probabilidades * 100, y=nombres_clases, palette=['#00e676', '#546e7a', '#ece0d1'], ax=ax8)
        ax8.set_xlabel('Confianza de la IA (%)')
        ax8.set_xlim(0, 100)
        st.pyplot(fig8)
        
        st.markdown("\"\"
        **Análisis de Probabilidad Multivariada:** El clasificador supervisado pondera de forma concurrente el desbalance de Elo y el sesgo táctico que introduce la variante de apertura seleccionada, sirviendo como una valiosa simulación teórica antes de saltar a la arena.
        \"\"")
"""

with open("app.py", "w", encoding="utf-8") as f:
    f.write(app_complete_code)

print("¡Archivo 'app.py' guardado por completo con todas sus secciones de forma exitosa!")
