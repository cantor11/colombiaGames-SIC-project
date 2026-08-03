"""
Esquemas Pydantic para Validacion de Entrada y Salida de la API REST PredictivePlayer.
"""
from pydantic import BaseModel, Field
from typing import Dict, Optional

class PlayerInput(BaseModel):
    Age: int = Field(..., ge=10, le=100, description="Edad del jugador (10-100)")
    Gender: str = Field(..., description="Genero: Male o Female")
    Location: str = Field(..., description="Ubicacion: USA, Europe, Asia, Other")
    GameGenre: str = Field(..., description="Genero del juego: Sports, Action, Strategy, Simulation, RPG")
    PlayTimeHours: float = Field(..., ge=0.0, description="Horas semanales de juego")
    InGamePurchases: int = Field(..., ge=0, le=1, description="Compras dentro del juego (0 o 1)")
    GameDifficulty: str = Field(..., description="Dificultad del juego: Easy, Medium, Hard")
    SessionsPerWeek: int = Field(..., ge=0, description="Sesiones de juego por semana")
    AvgSessionDurationMinutes: int = Field(..., ge=0, description="Duracion promedio de sesion en minutos")
    PlayerLevel: int = Field(..., ge=1, le=100, description="Nivel alcanzado en el juego (1-100)")
    AchievementsUnlocked: int = Field(..., ge=0, le=100, description="Logros desbloqueados (0-100)")

    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }

class EngagementPredictionResponse(BaseModel):
    engagement_level: str = Field(..., description="Nivel predicho: Low, Medium, High")
    probabilities: Dict[str, float] = Field(..., description="Probabilidades asociadas a cada clase")

class ChurnPredictionResponse(BaseModel):
    churn_risk: int = Field(..., description="Indicador de deserción: 1 (Riesgo Alto), 0 (Retenido)")
    churn_probability: float = Field(..., description="Probabilidad estimada de churn")
    risk_level: str = Field(..., description="Nivel de riesgo descriptivo: Alto, Bajo")

class ClusterPredictionResponse(BaseModel):
    cluster_id: int = Field(..., description="ID del clúster comercial asignado")
    cluster_description: str = Field(..., description="Descripción del perfil psicográfico del jugador")

class FullPredictionResponse(BaseModel):
    engagement: EngagementPredictionResponse
    churn: ChurnPredictionResponse
    cluster: ClusterPredictionResponse
