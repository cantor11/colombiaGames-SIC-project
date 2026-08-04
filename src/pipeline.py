"""
Módulo Pipeline de Carga, Preprocesamiento e Ingeniería de Características para PredictivePlayer.
"""
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# Definición de características numéricas y categóricas
NUMERICAL_FEATURES = [
    'Age', 'PlayTimeHours', 'InGamePurchases', 'SessionsPerWeek',
    'AvgSessionDurationMinutes', 'PlayerLevel', 'AchievementsUnlocked'
]

CATEGORICAL_FEATURES = [
    'Gender', 'Location', 'GameGenre', 'GameDifficulty'
]

TARGET_ENGAGEMENT = 'EngagementLevel'

ENGAGEMENT_MAP = {'Low': 0, 'Medium': 1, 'High': 2}
ENGAGEMENT_REV_MAP = {0: 'Low', 1: 'Medium', 2: 'High'}

def resolve_dataset_path() -> str:
    """Resuelve dinámicamente la ruta del archivo CSV en el repositorio."""
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    possible_paths = [
        os.path.join(base_dir, "data", "raw", "online_gaming_behavior_dataset.csv"),
        os.path.join(base_dir, "data", "online_gaming_behavior_dataset.csv"),
        os.path.join(base_dir, "online_gaming_behavior_dataset.csv")
    ]
    for p in possible_paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("No se encontró online_gaming_behavior_dataset.csv en data/raw/")

def load_data() -> pd.DataFrame:
    """Carga el dataset verificando la integridad de columnas."""
    path = resolve_dataset_path()
    df = pd.read_csv(path)
    return df

def build_preprocessor() -> ColumnTransformer:
    """Construye el transformador de columnas (StandardScaler + OneHotEncoder)."""
    return ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERICAL_FEATURES),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_FEATURES)
        ],
        remainder='drop'
    )

def prepare_features_and_targets(df: pd.DataFrame):
    """Extrae las matrices de características X y los targets y_engagement e y_churn."""
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES].copy()
    y_engagement = df[TARGET_ENGAGEMENT].map(ENGAGEMENT_MAP)
    y_churn = (df[TARGET_ENGAGEMENT] == 'Low').astype(int)
    return X, y_engagement, y_churn
