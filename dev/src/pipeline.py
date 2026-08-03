"""
Pipeline de Preprocesamiento e Ingeniería de Características para PredictivePlayer.
"""
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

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

def load_data(filepath: str) -> pd.DataFrame:
    """Carga el dataset desde la ruta dada."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"El archivo {filepath} no existe.")
    df = pd.read_csv(filepath)
    return df

def build_preprocessor() -> ColumnTransformer:
    """Crea y retorna un ColumnTransformer con StandardScaler y OneHotEncoder."""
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
    Extrae matriz de caracteristicas X, target Engagement (y_engagement) y Churn (y_churn).
    Churn se define como 1 si EngagementLevel == 'Low', 0 en otro caso.
    """
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES].copy()
    
    y_engagement = df[TARGET_ENGAGEMENT].map(ENGAGEMENT_MAP)
    y_churn = (df[TARGET_ENGAGEMENT] == 'Low').astype(int)
    
    return X, y_engagement, y_churn
