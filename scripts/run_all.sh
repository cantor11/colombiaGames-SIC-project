#!/usr/bin/env bash
# Script de ejecucion integral para Linux/macOS
# 1. Ejecuta pruebas automatizadas
# 2. Inicia la API REST FastAPI en segundo plano y la Aplicacion Web Streamlit
echo "=== PredictivePlayer: Ejecucion Integral del Proyecto ==="
echo "[1/3] Ejecutando suite de pruebas automatizadas..."
pytest tests/

if [ $? -eq 0 ]; then
    echo "[2/3] Iniciando API REST Backend (FastAPI) en segundo plano..."
    uvicorn src.api.main:app --reload --port 8000 &
    sleep 3

    echo "[3/3] Iniciando Aplicacion Web Frontend (Streamlit)..."
    streamlit run frontend/app.py
else
    echo "Error en las pruebas. Corrige los fallos antes de lanzar la aplicacion."
    exit 1
fi
