"""
Pipeline de Preprocesamiento e Ingeniería de Características para PredictivePlayer.
"""
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

NUMERICAL_FEATURES = [
    'Age', 'PlayTimeHours', 'InGamePurchases', 
    'SessionsPerWeek', 'AvgSessionDurationMinutes', 
    'PlayerLevel', 'AchievementsUnlocked'
]

CATEGORICAL_FEATURES = [
    'Gender', 'Location', 'GameGenre', 'GameDifficulty'
]

TARGET_ENGAGEMENT = 'EngagementLevel'
ENGAGEMENT_MAP = {'Low': 0, 'Medium': 1, 'High': 2}
ENGAGEMENT_REV_MAP = {0: 'Low', 1: 'Medium', 2: 'High'}

def resolve_dataset_path(filepath: str = None) -> str:
    """
    Resuelve dinámicamente la ruta del dataset buscando en ubicaciones estándar.
    """
    if filepath and os.path.exists(filepath):
        return os.path.abspath(filepath)
        
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidates = [
        os.path.join(project_root, "data", "online_gaming_behavior_dataset.csv"),
        os.path.join(project_root, "online_gaming_behavior_dataset.csv"),
        os.path.join(os.getcwd(), "data", "online_gaming_behavior_dataset.csv"),
        os.path.join(os.getcwd(), "online_gaming_behavior_dataset.csv")
    ]
    
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
            
    raise FileNotFoundError("No se encontró el dataset online_gaming_behavior_dataset.csv en ninguna ubicación conocida.")

def load_data(filepath: str = None) -> pd.DataFrame:
    """Carga el dataset resolviendo dinámicamente la ruta del archivo."""
    resolved_path = resolve_dataset_path(filepath)
    return pd.read_csv(resolved_path)

def build_preprocessor() -> ColumnTransformer:
    """
    Crea y retorna un ColumnTransformer flexible con StandardScaler y OneHotEncoder.
    OneHotEncoder utiliza handle_unknown='ignore' para procesar dinámicamente
    cualquier categoría externa nueva sin fallar.
    """
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERICAL_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES)
        ],
        remainder='drop'
    )
    return preprocessor

def prepare_features_and_targets(df: pd.DataFrame):
    """
    Extrae la matriz de características X, target Engagement (y_engagement) y Churn (y_churn).
    Churn se define dinámicamente como 1 si EngagementLevel == 'Low', 0 en otro caso.
    """
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES].copy()
    y_engagement = df[TARGET_ENGAGEMENT].map(ENGAGEMENT_MAP)
    y_churn = (df[TARGET_ENGAGEMENT] == 'Low').astype(int)
    
    return X, y_engagement, y_churn
