"""
Pruebas Unitarias para el Módulo Frontend Streamlit (front/utils.py).
"""
import pytest
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from front.utils import PRESET_PROFILES, predict_player_data, check_api_health, get_metrics_summary

def test_preset_profiles_structure():
    assert "Jugador Casual" in PRESET_PROFILES
    assert "Jugador Hardcore / VIP (Alto Engagement)" in PRESET_PROFILES
    
    casual = PRESET_PROFILES["Jugador Casual"]
    assert casual["PlayTimeHours"] < 10.0
    assert casual["InGamePurchases"] == 0

def test_predict_player_data_local_or_api():
    sample_payload = PRESET_PROFILES["Jugador Casual"]
    res = predict_player_data(sample_payload)
    
    assert "engagement" in res
    assert "churn" in res
    assert "cluster" in res
    assert res["engagement"]["engagement_level"] in ["Low", "Medium", "High"]
    assert res["churn"]["churn_risk"] in [0, 1]
    assert res["cluster"]["cluster_id"] in [0, 1]

def test_get_metrics_summary():
    metrics = get_metrics_summary()
    assert "engagement_models" in metrics
    assert "churn_models" in metrics
