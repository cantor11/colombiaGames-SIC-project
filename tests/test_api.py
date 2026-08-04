"""
Pruebas Unitarias e Integrales para el Backend REST API (src/api/main.py).
"""
import pytest
import os
import sys
from fastapi.testclient import TestClient

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.api.main import app

client = TestClient(app)

SAMPLE_PLAYER = {
    "Age": 25,
    "Gender": "Male",
    "Location": "USA",
    "GameGenre": "Action",
    "PlayTimeHours": 15.5,
    "InGamePurchases": 1,
    "GameDifficulty": "Medium",
    "SessionsPerWeek": 8,
    "AvgSessionDurationMinutes": 45,
    "PlayerLevel": 32,
    "AchievementsUnlocked": 18
}

def test_root_health_check():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert data["service"] == "PredictivePlayer REST API"

def test_predict_engagement():
    response = client.post("/predict/engagement", json=SAMPLE_PLAYER)
    assert response.status_code == 200
    data = response.json()
    assert "engagement_level" in data
    assert data["engagement_level"] in ["Low", "Medium", "High"]
    assert "probabilities" in data
    assert "model_used" in data

def test_predict_churn():
    response = client.post("/predict/churn", json=SAMPLE_PLAYER)
    assert response.status_code == 200
    data = response.json()
    assert "churn_risk" in data
    assert data["churn_risk"] in [0, 1]
    assert "churn_probability" in data
    assert "risk_level" in data

def test_predict_cluster():
    response = client.post("/predict/cluster", json=SAMPLE_PLAYER)
    assert response.status_code == 200
    data = response.json()
    assert "cluster_id" in data
    assert data["cluster_id"] in [0, 1]
    assert "cluster_description" in data

def test_predict_all():
    response = client.post("/predict/all", json=SAMPLE_PLAYER)
    assert response.status_code == 200
    data = response.json()
    assert "engagement" in data
    assert "churn" in data
    assert "cluster" in data

def test_invalid_input_validation():
    invalid_player = SAMPLE_PLAYER.copy()
    invalid_player["Age"] = 5 # Menor al limite ge=10
    response = client.post("/predict/engagement", json=invalid_player)
    assert response.status_code == 422 # Unprocessable Entity
