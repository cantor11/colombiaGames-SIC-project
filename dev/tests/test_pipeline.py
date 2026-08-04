"""
Pruebas Unitarias para el Módulo de Pipeline y Preprocesamiento (pipeline.py).
"""
import pytest
import os
import sys
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from dev.src.pipeline import (
    load_data, resolve_dataset_path, build_preprocessor, prepare_features_and_targets,
    NUMERICAL_FEATURES, CATEGORICAL_FEATURES
)

def test_resolve_dataset_path():
    path = resolve_dataset_path()
    assert os.path.exists(path)
    assert path.endswith(".csv")

def test_load_data():
    df = load_data()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert "EngagementLevel" in df.columns

def test_prepare_features_and_targets():
    df = load_data()
    X, y_engagement, y_churn = prepare_features_and_targets(df)
    
    assert X.shape[0] == len(df)
    assert X.shape[1] == len(NUMERICAL_FEATURES) + len(CATEGORICAL_FEATURES)
    assert len(y_engagement) == len(df)
    assert len(y_churn) == len(df)
    assert set(y_churn.unique()).issubset({0, 1})

def test_build_preprocessor_transformation():
    df = load_data()
    X, _, _ = prepare_features_and_targets(df)
    preprocessor = build_preprocessor()
    
    X_proc = preprocessor.fit_transform(X)
    assert isinstance(X_proc, np.ndarray)
    assert X_proc.shape[0] == len(df)
    assert X_proc.shape[1] == 21 # 7 numericas + 14 one-hot categoricas

def test_unseen_categorical_handling():
    df = load_data()
    X, _, _ = prepare_features_and_targets(df)
    preprocessor = build_preprocessor()
    preprocessor.fit(X)
    
    # Crear muestra con categoria desconocida
    sample = X.iloc[0:1].copy()
    sample.loc[sample.index[0], 'Location'] = 'MarsCity'
    sample.loc[sample.index[0], 'GameGenre'] = 'FuturisticVR'
    
    # Debe transformar sin fallar gracias a handle_unknown='ignore'
    X_unseen_proc = preprocessor.transform(sample)
    assert X_unseen_proc.shape[1] == 21
