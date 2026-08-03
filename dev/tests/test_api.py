"""
Pruebas Unitarias e Integracion para la API REST PredictivePlayer.
"""
import pytest
from fastapi.testclient import TestClient
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from dev.api.main import app

client = TestClient(app)

SAMPLE_PLAYER = {
    "Age": 28,
    "Gender": "Female",
    "Location": "Europe",
    "GameGenre": "RPG",
    "PlayTimeHours": 22.5,
    "InGamePurchases": 1,
    "GameDifficulty": "Hard",
    "SessionsPerWeek": 12,
    "AvgSessionDurationMinutes": 60,
    "PlayerLevel": 45,
    "AchievementsUnlocked": 30
}

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "PredictivePlayer" in data["service"]

def test_predict_engagement():
    response = client.post("/predict/engagement", json=SAMPLE_PLAYER)
    assert response.status_code == 200
    data = response.json()
    assert "engagement_level" in data
    assert data["engagement_level"] in ["Low", "Medium", "High"]
    assert "probabilities" in data

def test_predict_churn():
    response = client.post("/predict/churn", json=SAMPLE_PLAYER)
    assert response.status_code == 200
    data = response.json()
    assert "churn_risk" in data
    assert data["churn_risk"] in [0, 1]
    assert 0.0 <= data["churn_probability"] <= 1.0

def test_predict_cluster():
    response = client.post("/predict/cluster", json=SAMPLE_PLAYER)
    assert response.status_code == 200
    data = response.json()
    assert "cluster_id" in data
    assert isinstance(data["cluster_id"], int)

def test_predict_all():
    response = client.post("/predict/all", json=SAMPLE_PLAYER)
    assert response.status_code == 200
    data = response.json()
    assert "engagement" in data
    assert "churn" in data
    assert "cluster" in data

def test_invalid_input():
    invalid_player = SAMPLE_PLAYER.copy()
    invalid_player["Age"] = 5 # Fuera del rango permitido (10-100)
    response = client.post("/predict/engagement", json=invalid_player)
    assert response.status_code == 422 # Unprocessable Entity
