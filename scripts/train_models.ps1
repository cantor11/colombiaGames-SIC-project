# Script de entrenamiento de modelos para Windows (PowerShell)
Write-Host "Iniciando entrenamiento y evaluacion de modelos..." -ForegroundColor Green
python src/train.py
Write-Host "Entrenamiento completado exitosamente." -ForegroundColor Green
