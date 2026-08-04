"""
Script de Prueba de Carga y Benchmark de Latencia para la API REST PredictivePlayer (src/api/main.py).
"""
import time
import requests
import numpy as np

API_URL = "http://127.0.0.1:8000"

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

def run_stress_test(num_requests: int = 100):
    print(f"--- Iniciando Benchmark de Latencia ({num_requests} peticiones a /predict/all) ---")
    latencies = []
    successes = 0

    for i in range(num_requests):
        start_time = time.perf_counter()
        try:
            res = requests.post(f"{API_URL}/predict/all", json=SAMPLE_PLAYER, timeout=5.0)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            if res.status_code == 200:
                successes += 1
                latencies.append(elapsed_ms)
        except Exception as e:
            print(f"Peticion {i+1} fallo: {e}")

    if latencies:
        mean_lat = np.mean(latencies)
        p50_lat = np.percentile(latencies, 50)
        p95_lat = np.percentile(latencies, 95)
        p99_lat = np.percentile(latencies, 99)
        min_lat = np.min(latencies)
        max_lat = np.max(latencies)

        print("\n--- Resultados del Benchmark de Latencia ---")
        print(f"Peticiones exitosas: {successes} / {num_requests} ({successes/num_requests*100:.1f}%)")
        print(f"Latencia Promedio:  {mean_lat:.2f} ms")
        print(f"Mediana (p50):       {p50_lat:.2f} ms")
        print(f"Percentil 95 (p95):  {p95_lat:.2f} ms")
        print(f"Percentil 99 (p99):  {p99_lat:.2f} ms")
        print(f"Min / Max:          {min_lat:.2f} ms / {max_lat:.2f} ms")
    else:
        print("No se registraron respuestas exitosas. Asegurate de que el servidor Uvicorn este activo.")

if __name__ == "__main__":
    run_stress_test(100)
