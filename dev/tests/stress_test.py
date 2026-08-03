"""
Script de Prueba de Latencia y Carga Simula para la API PredictivePlayer.
Mide el tiempo de respuesta promedio de las inferencias.
"""
import time
from fastapi.testclient import TestClient
import numpy as np
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from dev.api.main import app

def run_stress_test(num_requests: int = 100):
    client = TestClient(app)
    
    sample_payload = {
        "Age": 24,
        "Gender": "Male",
        "Location": "USA",
        "GameGenre": "Action",
        "PlayTimeHours": 18.0,
        "InGamePurchases": 0,
        "GameDifficulty": "Medium",
        "SessionsPerWeek": 9,
        "AvgSessionDurationMinutes": 50,
        "PlayerLevel": 20,
        "AchievementsUnlocked": 15
    }

    latencies = []

    print(f"--- Iniciando prueba de estrés: {num_requests} peticiones a /predict/all ---")
    
    with TestClient(app) as test_client:
        for i in range(num_requests):
            start_time = time.perf_counter()
            response = test_client.post("/predict/all", json=sample_payload)
            end_time = time.perf_counter()

            if response.status_code != 200:
                print(f"Error en la peticion {i}: HTTP {response.status_code}")
                continue

            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)

    latencies = np.array(latencies)
    print("\n=== RESULTADOS DE LATENCIA Y RENDIMIENTO ===")
    print(f"Total peticiones exitosas: {len(latencies)} / {num_requests}")
    print(f"Latencia promedio: {np.mean(latencies):.2f} ms")
    print(f"Latencia mediana (p50): {np.median(latencies):.2f} ms")
    print(f"Latencia percentil 95 (p95): {np.percentile(latencies, 95):.2f} ms")
    print(f"Latencia mínima: {np.min(latencies):.2f} ms")
    print(f"Latencia máxima: {np.max(latencies):.2f} ms")

if __name__ == "__main__":
    run_stress_test(100)
