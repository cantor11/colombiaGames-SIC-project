"""
Script de Entrenamiento, Evaluación y Serialización de Modelos para PredictivePlayer.
Incluye modelos supervisados (LogisticRegression, RandomForest, XGBoost, Keras Deep Neural Network),
clustering K-Means y exportación de métricas e historial de pérdida (Loss curves).
"""
import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

# Suprimir logs informativos de TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    classification_report, roc_auc_score, f1_score, recall_score,
    precision_score, silhouette_score, accuracy_score
)
from imblearn.over_sampling import SMOTE

# Permitir importaciones relativas
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.pipeline import (
    load_data, build_preprocessor, prepare_features_and_targets,
    ENGAGEMENT_REV_MAP
)

def build_keras_engagement_model(input_dim: int, num_classes: int = 3):
    """Construye una Red Neuronal Profunda (Keras Sequential MLP) para clasificación de Engagement."""
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def build_keras_churn_model(input_dim: int):
    """Construye una Red Neuronal Profunda (Keras Sequential MLP) para clasificación binaria de Churn."""
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

def train_and_evaluate():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    models_dir = os.path.join(project_root, "models")
    reports_dir = os.path.join(project_root, "reports")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    print("Cargando dataset...")
    df = load_data()
    X, y_engagement, y_churn = prepare_features_and_targets(df)

    # 1. Preprocesamiento y Ajuste del Transformador
    preprocessor = build_preprocessor()
    X_processed = preprocessor.fit_transform(X)

    preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Preprocesador guardado en: {preprocessor_path}")

    # División de datos (80/20)
    X_train, X_test, y_eng_train, y_eng_test, y_churn_train, y_churn_test = train_test_split(
        X_processed, y_engagement, y_churn, test_size=0.2, random_state=42, stratify=y_engagement
    )

    metrics_report = {}

    # ------------------------------------------------------------------
    # 2. Entrenamiento Supervisado: Clasificación de Engagement (Multiclase)
    # ------------------------------------------------------------------
    print("\n--- Entrenando Modelos de Clasificación de Engagement ---")
    eng_models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, random_state=42, eval_metric='mlogloss')
    }

    best_eng_model = None
    best_eng_f1 = -1
    best_eng_name = ""
    metrics_report["engagement_models"] = {}

    for name, model in eng_models.items():
        model.fit(X_train, y_eng_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)

        acc = accuracy_score(y_eng_test, preds)
        f1_macro = f1_score(y_eng_test, preds, average='macro')
        
        try:
            auc = roc_auc_score(y_eng_test, probs, multi_class='ovr')
        except Exception:
            auc = 0.0

        metrics_report["engagement_models"][name] = {
            "accuracy": float(acc),
            "f1_macro": float(f1_macro),
            "roc_auc_ovr": float(auc)
        }
        print(f"Engagement [{name}] - Accuracy: {acc:.4f}, F1-Macro: {f1_macro:.4f}, ROC-AUC: {auc:.4f}")

        if f1_macro > best_eng_f1:
            best_eng_f1 = f1_macro
            best_eng_model = model
            best_eng_name = name

    # 2b. Entrenamiento de Red Neuronal Profunda Keras para Engagement
    print("\n--- Entrenando Red Neuronal Keras (Deep Learning MLP) para Engagement ---")
    keras_eng_model = build_keras_engagement_model(input_dim=X_train.shape[1], num_classes=3)
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    history_eng = keras_eng_model.fit(
        X_train, y_eng_train,
        validation_split=0.15,
        epochs=30,
        batch_size=64,
        callbacks=[early_stop],
        verbose=0
    )

    keras_eng_probs = keras_eng_model.predict(X_test, verbose=0)
    keras_eng_preds = np.argmax(keras_eng_probs, axis=1)
    
    keras_acc = accuracy_score(y_eng_test, keras_eng_preds)
    keras_f1 = f1_score(y_eng_test, keras_eng_preds, average='macro')
    keras_auc = roc_auc_score(y_eng_test, keras_eng_probs, multi_class='ovr')

    metrics_report["engagement_models"]["Keras_DNN"] = {
        "accuracy": float(keras_acc),
        "f1_macro": float(keras_f1),
        "roc_auc_ovr": float(keras_auc)
    }
    metrics_report["keras_eng_history"] = {
        "loss": [float(x) for x in history_eng.history['loss']],
        "val_loss": [float(x) for x in history_eng.history['val_loss']],
        "accuracy": [float(x) for x in history_eng.history['accuracy']],
        "val_accuracy": [float(x) for x in history_eng.history['val_accuracy']]
    }
    print(f"Engagement [Keras_DNN] - Accuracy: {keras_acc:.4f}, F1-Macro: {keras_f1:.4f}, ROC-AUC: {keras_auc:.4f}")

    keras_eng_path = os.path.join(models_dir, "keras_engagement_model.keras")
    keras_eng_weights_path = os.path.join(models_dir, "keras_engagement_weights.weights.h5")
    keras_eng_model.save(keras_eng_path)
    keras_eng_model.save_weights(keras_eng_weights_path)
    print(f"Modelo Keras de Engagement guardado en: {keras_eng_path} y pesos en: {keras_eng_weights_path}")

    eng_model_path = os.path.join(models_dir, "engagement_model.joblib")
    joblib.dump(eng_models["XGBoost"], eng_model_path)

    # ------------------------------------------------------------------
    # 3. Entrenamiento Supervisado: Clasificación de Churn (Binario + SMOTE)
    # ------------------------------------------------------------------
    print("\n--- Aplicando SMOTE para balanceo de Churn ---")
    smote = SMOTE(random_state=42)
    X_train_churn_res, y_churn_train_res = smote.fit_resample(X_train, y_churn_train)

    print("--- Entrenando Modelos de Clasificación de Churn ---")
    churn_models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
    }

    best_churn_model = None
    best_churn_auc = -1
    best_churn_name = ""

    metrics_report["churn_models"] = {}

    for name, model in churn_models.items():
        model.fit(X_train_churn_res, y_churn_train_res)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_churn_test, probs)
        rec = recall_score(y_churn_test, preds)
        prec = precision_score(y_churn_test, preds)
        f1 = f1_score(y_churn_test, preds)

        metrics_report["churn_models"][name] = {
            "roc_auc": float(auc),
            "recall": float(rec),
            "precision": float(prec),
            "f1_score": float(f1)
        }
        print(f"Churn [{name}] - ROC-AUC: {auc:.4f}, Recall: {rec:.4f}, Precision: {prec:.4f}, F1: {f1:.4f}")

        if auc > best_churn_auc:
            best_churn_auc = auc
            best_churn_model = model
            best_churn_name = name

    # 3b. Red Neuronal Keras para Churn
    print("\n--- Entrenando Red Neuronal Keras (Deep Learning MLP) para Churn ---")
    keras_churn_model = build_keras_churn_model(input_dim=X_train_churn_res.shape[1])
    history_churn = keras_churn_model.fit(
        X_train_churn_res, y_churn_train_res,
        validation_split=0.15,
        epochs=30,
        batch_size=64,
        callbacks=[early_stop],
        verbose=0
    )
    keras_churn_probs = keras_churn_model.predict(X_test, verbose=0).ravel()
    keras_churn_preds = (keras_churn_probs >= 0.5).astype(int)

    kc_auc = roc_auc_score(y_churn_test, keras_churn_probs)
    kc_rec = recall_score(y_churn_test, keras_churn_preds)
    kc_prec = precision_score(y_churn_test, keras_churn_preds)
    kc_f1 = f1_score(y_churn_test, keras_churn_preds)

    metrics_report["churn_models"]["Keras_DNN"] = {
        "roc_auc": float(kc_auc),
        "recall": float(kc_rec),
        "precision": float(kc_prec),
        "f1_score": float(kc_f1)
    }
    metrics_report["keras_churn_history"] = {
        "loss": [float(x) for x in history_churn.history['loss']],
        "val_loss": [float(x) for x in history_churn.history['val_loss']],
        "accuracy": [float(x) for x in history_churn.history['accuracy']],
        "val_accuracy": [float(x) for x in history_churn.history['val_accuracy']]
    }
    print(f"Churn [Keras_DNN] - ROC-AUC: {kc_auc:.4f}, Recall: {kc_rec:.4f}, Precision: {kc_prec:.4f}, F1: {kc_f1:.4f}")

    keras_churn_path = os.path.join(models_dir, "keras_churn_model.keras")
    keras_churn_weights_path = os.path.join(models_dir, "keras_churn_weights.weights.h5")
    keras_churn_model.save(keras_churn_path)
    keras_churn_model.save_weights(keras_churn_weights_path)
    print(f"Modelo Keras de Churn guardado en: {keras_churn_path} y pesos en: {keras_churn_weights_path}")

    churn_model_path = os.path.join(models_dir, "churn_model.joblib")
    joblib.dump(best_churn_model, churn_model_path)

    # ------------------------------------------------------------------
    # 4. Entrenamiento No Supervisado: Clustering K-Means
    # ------------------------------------------------------------------
    print("\n--- Entrenando Clustering K-Means ---")
    k_values = [2, 3, 4, 5]
    best_k = 2
    best_sil = -1
    best_kmeans = None
    clustering_eval = {}

    sample_idx = np.random.choice(X_processed.shape[0], size=min(5000, X_processed.shape[0]), replace=False)
    X_sample = X_processed[sample_idx]

    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_processed)
        sil = silhouette_score(X_sample, labels[sample_idx])
        inertia = float(kmeans.inertia_)
        
        clustering_eval[k] = {"inertia": inertia, "silhouette": float(sil)}
        print(f"K-Means (k={k}) - Inercia: {inertia:.2f}, Coeficiente de Silueta: {sil:.4f}")

        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_kmeans = kmeans

    print(f"Clúster óptimo seleccionado: k={best_k} (Silueta: {best_sil:.4f})")
    kmeans_path = os.path.join(models_dir, "kmeans_model.joblib")
    joblib.dump(best_kmeans, kmeans_path)

    metrics_report["clustering"] = {
        "optimal_k": best_k,
        "eval_by_k": clustering_eval,
        "best_silhouette": float(best_sil)
    }

    metrics_models_path = os.path.join(models_dir, "metrics_summary.json")
    metrics_reports_path = os.path.join(reports_dir, "metrics_summary.json")
    
    with open(metrics_models_path, "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=4)
    with open(metrics_reports_path, "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=4)

    print(f"\nResumen de métricas guardado en: {metrics_models_path} y {metrics_reports_path}")
    print("Entrenamiento completado exitosamente.")

if __name__ == "__main__":
    train_and_evaluate()
