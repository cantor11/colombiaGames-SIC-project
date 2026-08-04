"""
Servicio Web API REST FastAPI para PredictivePlayer.
Expone endpoints POST para inferencias en tiempo real de Engagement, Churn y Clustering
soportando motores de Deep Learning (TensorFlow / Keras) y Machine Learning Ensamble (XGBoost).
"""
import os
import sys
import joblib
import pandas as pd
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from fastapi import FastAPI, HTTPException, status, Query
from contextlib import asynccontextmanager

# Permitir importaciones relativas
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.api.schemas import (
    PlayerInput, EngagementPredictionResponse, ChurnPredictionResponse,
    ClusterPredictionResponse, FullPredictionResponse
)
from src.pipeline import ENGAGEMENT_REV_MAP

models_cache = {}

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

def get_models_dir():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))

def load_all_models():
    models_dir = get_models_dir()
    models_cache["preprocessor"] = joblib.load(os.path.join(models_dir, "preprocessor.joblib"))
    models_cache["engagement_xgb"] = joblib.load(os.path.join(models_dir, "engagement_model.joblib"))
    models_cache["churn_xgb"] = joblib.load(os.path.join(models_dir, "churn_model.joblib"))
    models_cache["kmeans"] = joblib.load(os.path.join(models_dir, "kmeans_model.joblib"))

    # Cargar Red Neuronal Keras para Engagement (pesos o archivo completo)
    keras_eng_weights = os.path.join(models_dir, "keras_engagement_weights.weights.h5")
    keras_eng_path = os.path.join(models_dir, "keras_engagement_model.keras")
    try:
        k_eng = build_keras_engagement_model(input_dim=21, num_classes=3)
        if os.path.exists(keras_eng_weights):
            k_eng.load_weights(keras_eng_weights)
            models_cache["engagement_keras"] = k_eng
            print("Modelo Keras (pesos) de Engagement cargado exitosamente.")
        elif os.path.exists(keras_eng_path):
            models_cache["engagement_keras"] = tf.keras.models.load_model(keras_eng_path, compile=False)
            print("Modelo Keras (.keras) de Engagement cargado exitosamente.")
    except Exception as e:
        print(f"Aviso: Modelo Keras de Engagement usando fallback a XGBoost por: {e}")

    # Cargar Red Neuronal Keras para Churn (pesos o archivo completo)
    keras_churn_weights = os.path.join(models_dir, "keras_churn_weights.weights.h5")
    keras_churn_path = os.path.join(models_dir, "keras_churn_model.keras")
    try:
        k_churn = build_keras_churn_model(input_dim=21)
        if os.path.exists(keras_churn_weights):
            k_churn.load_weights(keras_churn_weights)
            models_cache["churn_keras"] = k_churn
            print("Modelo Keras (pesos) de Churn cargado exitosamente.")
        elif os.path.exists(keras_churn_path):
            models_cache["churn_keras"] = tf.keras.models.load_model(keras_churn_path, compile=False)
            print("Modelo Keras (.keras) de Churn cargado exitosamente.")
    except Exception as e:
        print(f"Aviso: Modelo Keras de Churn usando fallback a XGBoost por: {e}")

def get_model(name: str):
    if name not in models_cache and "preprocessor" not in models_cache:
        load_all_models()
    return models_cache.get(name)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga los modelos entrenados al iniciar la aplicacion API."""
    try:
        load_all_models()
        print("Modelos cargados exitosamente en la memoria del servidor FastAPI.")
    except Exception as e:
        print(f"Error cargando modelos: {str(e)}")
        raise e
    yield
    models_cache.clear()

app = FastAPI(
    title="PredictivePlayer API - Colombia Games SAS",
    description="API REST de Microservicios para Inferencia en Tiempo Real de Engagement, Churn y Clustering de Jugadores con TensorFlow/Keras y XGBoost.",
    version="1.0.0",
    lifespan=lifespan
)

def transform_input(player: PlayerInput):
    """Transforma un objeto PlayerInput en una matriz preprocesada."""
    data_dict = player.model_dump()
    df = pd.DataFrame([data_dict])
    preprocessor = get_model("preprocessor")
    return preprocessor.transform(df)

@app.get("/", tags=["Health Check"])
def root():
    return {
        "status": "online",
        "service": "PredictivePlayer REST API",
        "company": "Colombia Games SAS",
        "frameworks": ["TensorFlow / Keras", "XGBoost", "FastAPI"],
        "version": "1.0.0"
    }

@app.post("/predict/engagement", response_model=EngagementPredictionResponse, tags=["Predictions"])
def predict_engagement(
    player: PlayerInput,
    engine: str = Query("keras", description="Motor de prediccion: 'keras' o 'xgboost'")
):
    """Predice el nivel de engagement (Low, Medium, High) usando Keras Deep Learning o XGBoost."""
    try:
        X_proc = transform_input(player)
        
        if engine == "keras" and "engagement_keras" in models_cache:
            model = models_cache["engagement_keras"]
            raw_probs = model(X_proc, training=False).numpy()[0]
            pred_idx = int(np.argmax(raw_probs))
            probs = raw_probs
            engine_name = "Keras Deep Neural Network (Sequential MLP)"
        else:
            model = get_model("engagement_xgb")
            pred_idx = int(model.predict(X_proc)[0])
            probs = model.predict_proba(X_proc)[0]
            engine_name = "XGBoost Classifier"

        engagement_label = ENGAGEMENT_REV_MAP.get(pred_idx, "Unknown")
        prob_dict = {
            ENGAGEMENT_REV_MAP[i]: float(prob) for i, prob in enumerate(probs)
        }

        return EngagementPredictionResponse(
            engagement_level=engagement_label,
            probabilities=prob_dict,
            model_used=engine_name
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error realizando prediccion de engagement: {str(e)}"
        )

@app.post("/predict/churn", response_model=ChurnPredictionResponse, tags=["Predictions"])
def predict_churn(
    player: PlayerInput,
    engine: str = Query("xgboost", description="Motor de prediccion: 'xgboost' o 'keras'")
):
    """Predice el riesgo de churn (abandono) y la probabilidad del usuario."""
    try:
        X_proc = transform_input(player)
        
        if engine == "keras" and "churn_keras" in models_cache:
            model = models_cache["churn_keras"]
            prob_churn = float(model(X_proc, training=False).numpy().ravel()[0])
            pred_churn = 1 if prob_churn >= 0.5 else 0
            engine_name = "Keras Deep Neural Network (Sequential MLP)"
        else:
            model = get_model("churn_xgb")
            pred_churn = int(model.predict(X_proc)[0])
            prob_churn = float(model.predict_proba(X_proc)[0][1])
            engine_name = "XGBoost Classifier + SMOTE"

        risk_str = "Alto" if pred_churn == 1 else "Bajo"

        return ChurnPredictionResponse(
            churn_risk=pred_churn,
            churn_probability=prob_churn,
            risk_level=risk_str,
            model_used=engine_name
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error realizando prediccion de churn: {str(e)}"
        )

@app.post("/predict/cluster", response_model=ClusterPredictionResponse, tags=["Predictions"])
def predict_cluster(player: PlayerInput):
    """Asigna al jugador un clúster comercial de comportamiento (K-Means)."""
    try:
        X_proc = transform_input(player)
        model = get_model("kmeans")
        cluster_id = int(model.predict(X_proc)[0])

        cluster_descriptions = {
            0: "Perfil Monetizable / Comprador: Jugador activo que realiza microtransacciones dentro del juego.",
            1: "Perfil Free-to-Play (F2P): Jugador en modalidad gratuita sin compras in-game registradas."
        }
        desc = cluster_descriptions.get(cluster_id, f"Clúster comercial ID {cluster_id}")

        return ClusterPredictionResponse(
            cluster_id=cluster_id,
            cluster_description=desc
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error asignando clúster comercial: {str(e)}"
        )

@app.post("/predict/all", response_model=FullPredictionResponse, tags=["Predictions"])
def predict_all(player: PlayerInput):
    """Genera una evaluacion integral combinando Engagement (Keras DL / XGB), Churn (XGBoost) y Cluster (K-Means)."""
    try:
        eng_resp = predict_engagement(player, engine="keras")
        churn_resp = predict_churn(player, engine="xgboost")
        cluster_resp = predict_cluster(player)

        return FullPredictionResponse(
            engagement=eng_resp,
            churn=churn_resp,
            cluster=cluster_resp
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error realizando evaluacion integral: {str(e)}"
        )
