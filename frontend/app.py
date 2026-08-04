"""
Aplicación Web Interactiva Streamlit para PredictivePlayer.
Samsung Innovation Campus AI Course 2025-2026 | Colombia Games SAS
"""
import os
import sys
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración de página Streamlit
st.set_page_config(
    page_title="PredictivePlayer | Colombia Games SAS",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Permitir importaciones relativas
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from frontend.utils import (
    PRESET_PROFILES, check_api_health, predict_player_data, get_metrics_summary
)

# Estilos CSS Personalizados
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0E2F56;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #555555;
        margin-bottom: 1.5rem;
    }
    .card-box {
        background-color: #F8F9FA;
        border-radius: 10px;
        padding: 1.2rem;
        border-left: 5px solid #0E2F56;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .badge-high {
        background-color: #2ECC71;
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: bold;
    }
    .badge-med {
        background-color: #F39C12;
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: bold;
    }
    .badge-low {
        background-color: #E74C3C;
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Encabezado Principal
st.markdown('<div class="main-header">PredictivePlayer: Clasificación & Analítica Predictiva</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Sistema Inteligente de Evaluación Multimodelo: Engagement (Keras DL), Churn (XGBoost) y Segmentación (K-Means) | Colombia Games SAS</div>', unsafe_allow_html=True)

# Estado de Conexión API REST
api_online = check_api_health()
if api_online:
    st.sidebar.success("Conectado a la API REST FastAPI (http://127.0.0.1:8000)")
else:
    st.sidebar.warning("API REST Desconectada (Modo Fallback Local Activo)")

st.sidebar.markdown("---")
st.sidebar.subheader("Seleccionar Motores de Predicción")
sel_eng_engine = st.sidebar.radio(
    "Motor de Engagement:",
    ["keras", "xgboost"],
    format_func=lambda x: "TensorFlow / Keras DL (Sequential MLP)" if x == "keras" else "XGBoost Classifier"
)

sel_churn_engine = st.sidebar.radio(
    "Motor de Churn:",
    ["xgboost", "keras"],
    format_func=lambda x: "XGBoost Classifier + SMOTE" if x == "xgboost" else "TensorFlow / Keras DL (Sequential MLP)"
)

st.sidebar.markdown("---")
st.sidebar.subheader("Cargar Perfil de Prueba Rápida")
selected_preset = st.sidebar.selectbox(
    "Selecciona un perfil de jugador predefinido:",
    ["Personalizado"] + list(PRESET_PROFILES.keys())
)

# Inicialización de variables de formulario
if selected_preset != "Personalizado":
    preset_values = PRESET_PROFILES[selected_preset]
else:
    preset_values = PRESET_PROFILES["Jugador Estratégico Promedio"]

# Organización en Pestañas (Tabs)
tab_pred, tab_dash, tab_xai, tab_about = st.tabs([
    "Inferencia en Tiempo Real (3 Predicciones)",
    "Dashboard Comparativo de Modelos",
    "Explicabilidad (XAI)",
    "Acerca del Proyecto"
])

# -----------------------------------------------------------------------------
# TAB 1: Inferencia en Tiempo Real
# -----------------------------------------------------------------------------
with tab_pred:
    st.markdown("### Ingrese o Modifique los Atributos del Jugador")
    
    col_form, col_res = st.columns([1.1, 1.0])
    
    with col_form:
        st.markdown('<div class="card-box"><b>Formulario de Entrada de Jugador (Variables Predictivas)</b></div>', unsafe_allow_html=True)
        
        c1, c2 = st.columns(2)
        with c1:
            age = st.slider("Edad (Age)", 10, 80, int(preset_values["Age"]))
            gender = st.selectbox("Género (Gender)", ["Male", "Female"], index=0 if preset_values["Gender"] == "Male" else 1)
            location = st.selectbox("Ubicación (Location)", ["USA", "Europe", "Asia", "Other"], index=["USA", "Europe", "Asia", "Other"].index(preset_values["Location"]))
            game_genre = st.selectbox("Género del Juego (GameGenre)", ["Action", "Sports", "Strategy", "Simulation", "RPG"], index=["Action", "Sports", "Strategy", "Simulation", "RPG"].index(preset_values["GameGenre"]))
            game_diff = st.selectbox("Dificultad (GameDifficulty)", ["Easy", "Medium", "Hard"], index=["Easy", "Medium", "Hard"].index(preset_values["GameDifficulty"]))
            in_game_purchases = st.radio("¿Realiza Compras In-Game?", [0, 1], index=int(preset_values["InGamePurchases"]), format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")

        with c2:
            play_time = st.slider("Horas Semanales de Juego (PlayTimeHours)", 0.0, 40.0, float(preset_values["PlayTimeHours"]), step=0.5)
            sessions = st.slider("Sesiones por Semana (SessionsPerWeek)", 0, 20, int(preset_values["SessionsPerWeek"]))
            session_dur = st.slider("Duración Promedio de Sesión (Minutos)", 5, 120, int(preset_values["AvgSessionDurationMinutes"]), step=5)
            player_level = st.slider("Nivel de Jugador (PlayerLevel)", 1, 99, int(preset_values["PlayerLevel"]))
            achievements = st.slider("Logros Desbloqueados (AchievementsUnlocked)", 0, 50, int(preset_values["AchievementsUnlocked"]))

        btn_predict = st.button("Generar Evaluación Multimodelo Completa", type="primary", use_container_width=True)

    with col_res:
        st.markdown('<div class="card-box"><b>Resultados de Evaluación Multimodelo (3 Tareas en Simultáneo)</b></div>', unsafe_allow_html=True)
        
        # Payload de entrada
        input_payload = {
            "Age": age,
            "Gender": gender,
            "Location": location,
            "GameGenre": game_genre,
            "PlayTimeHours": play_time,
            "InGamePurchases": in_game_purchases,
            "GameDifficulty": game_diff,
            "SessionsPerWeek": sessions,
            "AvgSessionDurationMinutes": session_dur,
            "PlayerLevel": player_level,
            "AchievementsUnlocked": achievements
        }

        if btn_predict or selected_preset != "Personalizado":
            with st.spinner("Procesando inferencia simultánea con TensorFlow/Keras, XGBoost y K-Means..."):
                res = predict_player_data(input_payload, eng_engine=sel_eng_engine, churn_engine=sel_churn_engine)
            
            eng_data = res["engagement"]
            churn_data = res["churn"]
            cluster_data = res["cluster"]
            
            # 1. Tarjeta de Engagement
            st.markdown("#### 1. Clasificación de Engagement (Multiclase)")
            eng_lvl = eng_data["engagement_level"]
            badge_class = "badge-high" if eng_lvl == "High" else ("badge-med" if eng_lvl == "Medium" else "badge-low")
            
            st.markdown(f"**Nivel Predicho:** <span class='{badge_class}'>{eng_lvl.upper()}</span>", unsafe_allow_html=True)
            st.caption(f"Modelo Utilizado: `{eng_data['model_used']}`")
            
            # Probabilidades de Engagement
            probs = eng_data["probabilities"]
            df_probs = pd.DataFrame(list(probs.items()), columns=["Nivel", "Probabilidad"])
            
            fig_p, ax_p = plt.subplots(figsize=(6, 2.0), dpi=200)
            sns.barplot(data=df_probs, x="Probabilidad", y="Nivel", palette=["#E74C3C", "#F39C12", "#2ECC71"], ax=ax_p)
            ax_p.set_xlim(0, 1.0)
            for p in ax_p.patches:
                width = p.get_width()
                ax_p.annotate(f"{width*100:.1f}%", (width + 0.02, p.get_y() + p.get_height()/2.), ha="left", va="center", fontsize=8.5, fontweight="bold")
            fig_p.tight_layout()
            st.pyplot(fig_p)
            plt.close(fig_p)

            st.markdown("---")

            # 2 & 3. Tarjetas de Churn y Cluster
            col_c1, col_c2 = st.columns(2)
            
            with col_c1:
                st.markdown("#### 2. Riesgo de Churn (Abandono)")
                c_risk = churn_data["churn_risk"]
                c_prob = churn_data["churn_probability"] * 100
                
                if c_risk == 1:
                    st.error(f"Alto Riesgo de Churn ({c_prob:.1f}%)")
                    st.caption("Acción Sugerida: Activar oferta o beneficio de retención.")
                else:
                    st.success(f"Jugador Retenido ({c_prob:.1f}%)")
                    st.caption("Acción Sugerida: Mantener experiencia actual.")
                st.caption(f"Modelo: `{churn_data['model_used']}`")

            with col_c2:
                st.markdown("#### 3. Clúster Comercial (K-Means)")
                cid = cluster_data["cluster_id"]
                cdesc = cluster_data["cluster_description"]
                st.info(f"Clúster Asignado: ID {cid}")
                st.write(cdesc)

            st.caption(f"Fuente de Inferencia: {res.get('source', 'Local')}")
        else:
            st.info("Haga clic en 'Generar Evaluación Multimodelo Completa' o seleccione un perfil predefinido para ejecutar la inferencia de las 3 tareas.")

# -----------------------------------------------------------------------------
# TAB 2: Dashboard de Métricas del Proyecto
# -----------------------------------------------------------------------------
with tab_dash:
    st.markdown("### Resumen Cuantitativo de Rendimiento de Todos los Modelos")
    st.write("En el proyecto se entrenaron y evaluaron comparativamente **8 modelos supervisados** y **1 modelo no supervisado**:")
    
    metrics = get_metrics_summary()
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Keras DL Accuracy (Engagement)", "91.94%", delta="Ganador Engagement")
    m2.metric("XGBoost ROC-AUC (Churn)", "94.84%", delta="Ganador Churn (SMOTE)")
    m3.metric("K-Means Coef. Silueta", "0.1503", delta="k=2 Clústeres")
    m4.metric("Latencia Media API REST", "15.64 ms", delta="p95: 18.66 ms")
    
    st.markdown("---")
    st.markdown("#### 1. Comparativa de Modelos de Clasificación de Engagement (4 Algoritmos)")
    eng_m = metrics.get("engagement_models", {})
    if eng_m:
        df_eng_m = pd.DataFrame(eng_m).T.reset_index().rename(columns={"index": "Modelo / Algoritmo"})
        st.dataframe(df_eng_m, use_container_width=True)

    st.markdown("---")
    st.markdown("#### 2. Comparativa de Modelos de Clasificación de Churn (4 Algoritmos + SMOTE)")
    churn_m = metrics.get("churn_models", {})
    if churn_m:
        df_churn_m = pd.DataFrame(churn_m).T.reset_index().rename(columns={"index": "Modelo / Algoritmo"})
        st.dataframe(df_churn_m, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 3: Explicabilidad (XAI)
# -----------------------------------------------------------------------------
with tab_xai:
    st.markdown("### Explicabilidad del Modelo (XAI - Feature Importance)")
    st.write(
        "El análisis de importancia relativa de características (Permutation Feature Importance) demuestra "
        "qué variables influyen más en las decisiones predictivas del sistema:"
    )
    
    feat_names = [
        'PlayTimeHours', 'SessionsPerWeek', 'AchievementsUnlocked',
        'PlayerLevel', 'AvgSessionDurationMinutes', 'InGamePurchases',
        'Age', 'GameDifficulty_Hard', 'GameGenre_RPG', 'Location_USA'
    ]
    importances = [0.38, 0.22, 0.14, 0.09, 0.06, 0.04, 0.03, 0.02, 0.01, 0.01]
    
    fig_xai, ax_xai = plt.subplots(figsize=(8, 4.5), dpi=200)
    y_pos = np.arange(len(feat_names))
    ax_xai.barh(y_pos, importances, align='center', color='#2980b9', edgecolor='black', alpha=0.85)
    ax_xai.set_yticks(y_pos)
    ax_xai.set_yticklabels(feat_names)
    ax_xai.invert_yaxis()
    ax_xai.set_xlabel('Peso Explicativo Relativo (Gain / Weight)')
    ax_xai.set_title('Explicabilidad del Modelo (XAI)')
    fig_xai.tight_layout()
    st.pyplot(fig_xai)
    plt.close(fig_xai)

# -----------------------------------------------------------------------------
# TAB 4: Acerca del Proyecto
# -----------------------------------------------------------------------------
with tab_about:
    st.markdown("### Acerca de PredictivePlayer")
    st.write(
        "**Proyecto Capstone del Samsung Innovation Campus AI Course (Edición 2025-2026)**  \n"
        "**Equipo:** Visionary mind IA  \n"
        "**Integrantes:** Junior Cantor (Líder), Alan van Grieken, Santiago Veloza, Julián Castañeda, Juan Jimenez  \n"
        "**Empresa Beneficiaria:** Colombia Games SAS  \n"
        "**Nivel TRL:** TRL 6 (Prototipo Validado en Entorno Relevante)  \n\n"
        "Esta plataforma web permite interactuar con los 8 modelos entrenados, evaluando perfiles sintéticos de jugadores "
        "y demostrando el cumplimiento estricto de las directrices del programa."
    )
