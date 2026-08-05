#!/usr/bin/env bash
# Script de ejecucion de API REST FastAPI para Linux/macOS
echo "Iniciando servidor API REST FastAPI en http://127.0.0.1:8000..."
uvicorn src.api.main:app --reload --port 8000
