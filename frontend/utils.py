"""
Módulo de Utilidades y Conectividad para la Aplicación Web Streamlit de PredictivePlayer.
Proporciona perfiles de prueba predefinidos, comunicación HTTP con FastAPI y fallback local con modelos .keras/.joblib.
"""
import os
import sys
import json
import joblib
import requests
import pandas as pd
import numpy as np

# Suprimir logs informativos de TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization

API_URL = os.getenv("PREDICTIVEPLAYER_API_URL", "http://127.0.0.1:8000")
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.pipeline import ENGAGEMENT_REV_MAP

def build_keras_engagement_model(input_dim: int = 21, num_classes: int = 3):
    """Construye la arquitectura Keras Sequential MLP para Engagement."""
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    return model

def build_keras_churn_model(input_dim: int = 21):
    """Construye la arquitectura Keras Sequential MLP para Churn."""
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    return model

# Perfiles de jugadores predefinidos para pruebas rápidas
PRESET_PROFILES = {
    "Jugador Casual": {
        "Age": 22,
        "Gender": "Female",
        "Location": "USA",
        "GameGenre": "Simulation",
        "PlayTimeHours": 3.5,
        "InGamePurchases": 0,
        "GameDifficulty": "Easy",
        "SessionsPerWeek": 2,
        "AvgSessionDurationMinutes": 25,
        "PlayerLevel": 8,
        "AchievementsUnlocked": 5
    },
    "Jugador Hardcore / VIP (Alto Engagement)": {
        "Age": 27,
        "Gender": "Male",
        "Location": "Europe",
        "GameGenre": "Action",
        "PlayTimeHours": 28.0,
        "InGamePurchases": 1,
        "GameDifficulty": "Hard",
        "SessionsPerWeek": 14,
        "AvgSessionDurationMinutes": 90,
        "PlayerLevel": 68,
        "AchievementsUnlocked": 38
    },
    "Jugador en Alto Riesgo de Churn": {
        "Age": 35,
        "Gender": "Male",
        "Location": "Other",
        "GameGenre": "Sports",
        "PlayTimeHours": 1.2,
        "InGamePurchases": 0,
        "GameDifficulty": "Medium",
        "SessionsPerWeek": 1,
        "AvgSessionDurationMinutes": 15,
        "PlayerLevel": 12,
        "AchievementsUnlocked": 3
    },
    "Jugador Estratégico Promedio": {
        "Age": 29,
        "Gender": "Female",
        "Location": "Asia",
        "GameGenre": "Strategy",
        "PlayTimeHours": 12.0,
        "InGamePurchases": 1,
        "GameDifficulty": "Medium",
        "SessionsPerWeek": 6,
        "AvgSessionDurationMinutes": 45,
        "PlayerLevel": 35,
        "AchievementsUnlocked": 20
    }
}

_local_models_cache = {}

def load_local_models():
    """Carga los modelos locales como fallback si la API HTTP no está disponible."""
    if not _local_models_cache:
        try:
            _local_models_cache["preprocessor"] = joblib.load(os.path.join(MODELS_DIR, "preprocessor.joblib"))
            _local_models_cache["engagement_xgb"] = joblib.load(os.path.join(MODELS_DIR, "engagement_model.joblib"))
            _local_models_cache["churn_xgb"] = joblib.load(os.path.join(MODELS_DIR, "churn_model.joblib"))
            _local_models_cache["kmeans"] = joblib.load(os.path.join(MODELS_DIR, "kmeans_model.joblib"))
            
            keras_eng_weights = os.path.join(MODELS_DIR, "keras_engagement_weights.weights.h5")
            if os.path.exists(keras_eng_weights):
                k_eng = build_keras_engagement_model(input_dim=21, num_classes=3)
                k_eng.load_weights(keras_eng_weights)
                _local_models_cache["engagement_keras"] = k_eng

            keras_churn_weights = os.path.join(MODELS_DIR, "keras_churn_weights.weights.h5")
            if os.path.exists(keras_churn_weights):
                k_churn = build_keras_churn_model(input_dim=21)
                k_churn.load_weights(keras_churn_weights)
                _local_models_cache["churn_keras"] = k_churn
        except Exception as e:
            print(f"Error cargando fallback local: {e}")
    return _local_models_cache

def check_api_health() -> bool:
    """Verifica si el backend FastAPI está activo y respondiendo."""
    try:
        res = requests.get(f"{API_URL}/", timeout=1.5)
        return res.status_code == 200
    except Exception:
        return False

def predict_player_data(player_dict: dict, eng_engine: str = "keras", churn_engine: str = "xgboost") -> dict:
    """
    Envía los datos del jugador a la API REST FastAPI o ejecuta fallback local.
    """
    if check_api_health():
        try:
            res_eng = requests.post(f"{API_URL}/predict/engagement?engine={eng_engine}", json=player_dict, timeout=3.0)
            res_churn = requests.post(f"{API_URL}/predict/churn?engine={churn_engine}", json=player_dict, timeout=3.0)
            res_cluster = requests.post(f"{API_URL}/predict/cluster", json=player_dict, timeout=3.0)
            
            if res_eng.status_code == 200 and res_churn.status_code == 200 and res_cluster.status_code == 200:
                return {
                    "engagement": res_eng.json(),
                    "churn": res_churn.json(),
                    "cluster": res_cluster.json(),
                    "source": "API REST FastAPI (http://127.0.0.1:8000)"
                }
        except Exception as e:
            print(f"Error llamando API REST: {e}")

    # Fallback local
    models = load_local_models()
    if not models or "preprocessor" not in models:
        raise RuntimeError("No fue posible conectar con la API REST ni cargar los modelos locales.")

    preprocessor = models["preprocessor"]
    df = pd.DataFrame([player_dict])
    X_proc = preprocessor.transform(df)

    # 1. Engagement (Keras DL vs XGBoost)
    if eng_engine == "keras" and "engagement_keras" in models:
        k_probs = models["engagement_keras"](X_proc, training=False).numpy()[0]
        eng_idx = int(np.argmax(k_probs))
        eng_probs = {ENGAGEMENT_REV_MAP[i]: float(p) for i, p in enumerate(k_probs)}
        eng_model_used = "Keras Deep Neural Network (Sequential MLP)"
    else:
        eng_model = models["engagement_xgb"]
        eng_idx = int(eng_model.predict(X_proc)[0])
        raw_p = eng_model.predict_proba(X_proc)[0]
        eng_probs = {ENGAGEMENT_REV_MAP[i]: float(p) for i, p in enumerate(raw_p)}
        eng_model_used = "XGBoost Classifier"

    eng_label = ENGAGEMENT_REV_MAP.get(eng_idx, "Unknown")

    # 2. Churn (XGBoost vs Keras DL)
    if churn_engine == "keras" and "churn_keras" in models:
        c_prob = float(models["churn_keras"](X_proc, training=False).numpy().ravel()[0])
        c_pred = 1 if c_prob >= 0.5 else 0
        churn_model_used = "Keras Deep Neural Network (Sequential MLP)"
    else:
        churn_model = models["churn_xgb"]
        c_pred = int(churn_model.predict(X_proc)[0])
        c_prob = float(churn_model.predict_proba(X_proc)[0][1])
        churn_model_used = "XGBoost Classifier + SMOTE"

    # 3. Cluster K-Means
    km_model = models["kmeans"]
    cluster_id = int(km_model.predict(X_proc)[0])
    cluster_desc = (
        "Perfil Monetizable / Comprador: Jugador activo que realiza microtransacciones dentro del juego."
        if cluster_id == 0 else
        "Perfil Free-to-Play (F2P): Jugador en modalidad gratuita sin compras in-game registradas."
    )

    return {
        "engagement": {
            "engagement_level": eng_label,
            "probabilities": eng_probs,
            "model_used": eng_model_used
        },
        "churn": {
            "churn_risk": c_pred,
            "churn_probability": c_prob,
            "risk_level": "Alto" if c_pred == 1 else "Bajo",
            "model_used": churn_model_used
        },
        "cluster": {
            "cluster_id": cluster_id,
            "cluster_description": cluster_desc
        },
        "source": "Motor Local Fallback (Direct Inference)"
    }

def get_metrics_summary() -> dict:
    """Carga el resumen de métricas del archivo metrics_summary.json en reports/ o models/."""
    possible_paths = [
        os.path.join(REPORTS_DIR, "metrics_summary.json"),
        os.path.join(MODELS_DIR, "metrics_summary.json")
    ]
    for p in possible_paths:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    return {}
