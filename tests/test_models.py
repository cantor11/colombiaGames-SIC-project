"""
Pruebas Unitarias para la Verificación de Modelos Serializados y Métricas (models/).
"""
import pytest
import os
import sys
import json
import joblib
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.pipeline import load_data, prepare_features_and_targets

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

def test_models_exist():
    assert os.path.exists(os.path.join(MODELS_DIR, "preprocessor.joblib"))
    assert os.path.exists(os.path.join(MODELS_DIR, "engagement_model.joblib"))
    assert os.path.exists(os.path.join(MODELS_DIR, "churn_model.joblib"))
    assert os.path.exists(os.path.join(MODELS_DIR, "kmeans_model.joblib"))
    assert os.path.exists(os.path.join(MODELS_DIR, "metrics_summary.json")) or os.path.exists(os.path.join(REPORTS_DIR, "metrics_summary.json"))

def test_models_inference_consistency():
    df = load_data()
    X, _, _ = prepare_features_and_targets(df)
    
    preprocessor = joblib.load(os.path.join(MODELS_DIR, "preprocessor.joblib"))
    eng_model = joblib.load(os.path.join(MODELS_DIR, "engagement_model.joblib"))
    churn_model = joblib.load(os.path.join(MODELS_DIR, "churn_model.joblib"))
    kmeans_model = joblib.load(os.path.join(MODELS_DIR, "kmeans_model.joblib"))

    X_sample = preprocessor.transform(X.iloc[0:5])
    assert X_sample.shape == (5, 21)

    eng_preds = eng_model.predict(X_sample)
    assert len(eng_preds) == 5
    assert set(eng_preds).issubset({0, 1, 2})

    churn_preds = churn_model.predict(X_sample)
    assert len(churn_preds) == 5
    assert set(churn_preds).issubset({0, 1})

    cluster_preds = kmeans_model.predict(X_sample)
    assert len(cluster_preds) == 5
    assert set(cluster_preds).issubset({0, 1})

def test_metrics_summary_structure():
    metrics_path = os.path.join(MODELS_DIR, "metrics_summary.json")
    if not os.path.exists(metrics_path):
        metrics_path = os.path.join(REPORTS_DIR, "metrics_summary.json")

    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "engagement_models" in data
    assert "churn_models" in data
    assert "clustering" in data
    assert "Keras_DNN" in data["engagement_models"]
    assert data["engagement_models"]["Keras_DNN"]["accuracy"] > 0.90
