# Script de ejecucion de API REST FastAPI para Windows (PowerShell)
Write-Host "Iniciando servidor API REST FastAPI en http://127.0.0.1:8000..." -ForegroundColor Green
uvicorn src.api.main:app --reload --port 8000
