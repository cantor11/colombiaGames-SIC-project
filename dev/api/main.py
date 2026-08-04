"""
Servicio Web API REST FastAPI para PredictivePlayer.
Expone endpoints POST para inferencias en tiempo real de Engagement, Churn y Clustering.
"""
import os
import sys
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, status
from contextlib import asynccontextmanager

# Permitir importaciones relativas
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from dev.api.schemas import (
    PlayerInput, EngagementPredictionResponse, ChurnPredictionResponse,
    ClusterPredictionResponse, FullPredictionResponse
)
from dev.src.pipeline import ENGAGEMENT_REV_MAP

models_cache = {}

def get_models_dir():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))

def load_all_models():
    models_dir = get_models_dir()
    models_cache["preprocessor"] = joblib.load(os.path.join(models_dir, "preprocessor.joblib"))
    models_cache["engagement"] = joblib.load(os.path.join(models_dir, "engagement_model.joblib"))
    models_cache["churn"] = joblib.load(os.path.join(models_dir, "churn_model.joblib"))
    models_cache["kmeans"] = joblib.load(os.path.join(models_dir, "kmeans_model.joblib"))

def get_model(name: str):
    if name not in models_cache:
        load_all_models()
    return models_cache[name]

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga los modelos entrenados al iniciar la aplicacion API."""
    try:
        load_all_models()
        print("Modelos cargados exitosamente en la memoria del servidor.")
    except Exception as e:
        print(f"Error cargando modelos: {str(e)}")
        raise e
    yield
    models_cache.clear()

app = FastAPI(
    title="PredictivePlayer API - Colombia Games SAS",
    description="API REST de Microservicios para Inferencia en Tiempo Real de Engagement, Churn y Clustering de Jugadores.",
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
        "version": "1.0.0"
    }

@app.post("/predict/engagement", response_model=EngagementPredictionResponse, tags=["Predictions"])
def predict_engagement(player: PlayerInput):
    """Predice el nivel de engagement (Low, Medium, High) y sus probabilidades."""
    try:
        X_proc = transform_input(player)
        model = get_model("engagement")
        pred_idx = int(model.predict(X_proc)[0])
        probs = model.predict_proba(X_proc)[0]

        engagement_label = ENGAGEMENT_REV_MAP.get(pred_idx, "Unknown")
        prob_dict = {
            ENGAGEMENT_REV_MAP[i]: float(prob) for i, prob in enumerate(probs)
        }

        return EngagementPredictionResponse(
            engagement_level=engagement_label,
            probabilities=prob_dict
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error realizando prediccion de engagement: {str(e)}"
        )

@app.post("/predict/churn", response_model=ChurnPredictionResponse, tags=["Predictions"])
def predict_churn(player: PlayerInput):
    """Predice el riesgo de churn (abandono) y la probabilidad del usuario."""
    try:
        X_proc = transform_input(player)
        model = get_model("churn")
        pred_churn = int(model.predict(X_proc)[0])
        prob_churn = float(model.predict_proba(X_proc)[0][1])

        risk_str = "Alto" if pred_churn == 1 else "Bajo"

        return ChurnPredictionResponse(
            churn_risk=pred_churn,
            churn_probability=prob_churn,
            risk_level=risk_str
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error realizando prediccion de churn: {str(e)}"
        )

@app.post("/predict/cluster", response_model=ClusterPredictionResponse, tags=["Predictions"])
def predict_cluster(player: PlayerInput):
    """Asigna al jugador a un clúster comercial psicográfico basado en su perfil de juego."""
    try:
        X_proc = transform_input(player)
        model = get_model("kmeans")
        cluster_id = int(model.predict(X_proc)[0])

        cluster_descriptions = {
            0: "Perfil Casual: Tiempo de juego moderado a bajo y menor consumo de compras integradas.",
            1: "Perfil Hardcore / Monograficos: Alto tiempo de juego, mayor nivel alcanzado y alta disposicion a compras.",
            2: "Perfil VIP / Alta Monetizacion: Jugadores altamente comprometidos con máximo valor comercial."
        }

        desc = cluster_descriptions.get(cluster_id, "Perfil de Jugador Estándar")

        return ClusterPredictionResponse(
            cluster_id=cluster_id,
            cluster_description=desc
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error en asignacion de cluster: {str(e)}"
        )

@app.post("/predict/all", response_model=FullPredictionResponse, tags=["Predictions"])
def predict_all(player: PlayerInput):
    """Retorna inferencia completa (Engagement, Churn y Cluster) en un solo payload."""
    eng_res = predict_engagement(player)
    churn_res = predict_churn(player)
    cluster_res = predict_cluster(player)

    return FullPredictionResponse(
        engagement=eng_res,
        churn=churn_res,
        cluster=cluster_res
    )
