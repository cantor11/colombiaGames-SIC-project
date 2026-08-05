# Script de ejecucion integral para Windows (PowerShell)
# 1. Ejecuta pruebas automatizadas
# 2. Inicia la API REST FastAPI en segundo plano y la Aplicacion Web Streamlit
Write-Host "=== PredictivePlayer: Ejecucion Integral del Proyecto ===" -ForegroundColor Cyan
Write-Host "[1/3] Ejecutando suite de pruebas automatizadas..." -ForegroundColor Yellow
pytest tests/

if ($LASTEXITCODE -eq 0) {
    Write-Host "[2/3] Iniciando API REST Backend (FastAPI) en segundo plano..." -ForegroundColor Yellow
    Start-Process -FilePath "uvicorn" -ArgumentList "src.api.main:app --reload --port 8000" -WindowStyle Hidden
    Start-Sleep -Seconds 3

    Write-Host "[3/3] Iniciando Aplicacion Web Frontend (Streamlit)..." -ForegroundColor Green
    streamlit run frontend/app.py
} else {
    Write-Host "Error en las pruebas. Corrige los fallos antes de lanzar la aplicacion." -ForegroundColor Red
}
