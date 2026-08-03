"""
Script de Entrenamiento, Evaluacion y Serializacion de Modelos para PredictivePlayer.
"""
import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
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
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from dev.src.pipeline import (
    load_data, build_preprocessor, prepare_features_and_targets,
    ENGAGEMENT_REV_MAP
)

def train_and_evaluate():
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "online_gaming_behavior_dataset.csv"))
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
    os.makedirs(models_dir, exist_ok=True)

    print(f"Cargando datos desde: {data_path}")
    df = load_data(data_path)
    X, y_engagement, y_churn = prepare_features_and_targets(df)

    # 1. Preprocesamiento y Ajuste del Transformador
    preprocessor = build_preprocessor()
    X_processed = preprocessor.fit_transform(X)

    # Guardar el preprocesador
    preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Preprocesador guardado en: {preprocessor_path}")

    # Divisió de datos
    X_train, X_test, y_eng_train, y_eng_test, y_churn_train, y_churn_test = train_test_split(
        X_processed, y_engagement, y_churn, test_size=0.2, random_state=42, stratify=y_engagement
    )

    metrics_report = {}

    # ------------------------------------------------------------------
    # 2. Entrenamiento Supervisado: Clasificacion de Engagement (Multiclase)
    # ------------------------------------------------------------------
    print("\n--- Entrenando Modelos de Clasificacion de Engagement ---")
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

    print(f"Modelo ganador para Engagement: {best_eng_name} (F1: {best_eng_f1:.4f})")
    eng_model_path = os.path.join(models_dir, "engagement_model.joblib")
    joblib.dump(best_eng_model, eng_model_path)

    # ------------------------------------------------------------------
    # 3. Entrenamiento Supervisado: Clasificacion de Churn (Binario + SMOTE)
    # ------------------------------------------------------------------
    print("\n--- Aplicando SMOTE para balanceo de Churn ---")
    smote = SMOTE(random_state=42)
    X_train_churn_res, y_churn_train_res = smote.fit_resample(X_train, y_churn_train)

    print("--- Entrenando Modelos de Clasificacion de Churn ---")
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

    print(f"Modelo ganador para Churn: {best_churn_name} (ROC-AUC: {best_churn_auc:.4f})")
    churn_model_path = os.path.join(models_dir, "churn_model.joblib")
    joblib.dump(best_churn_model, churn_model_path)

    # ------------------------------------------------------------------
    # 4. Entrenamiento No Supervisado: Clustering K-Means (Metodo Codo / Silueta)
    # ------------------------------------------------------------------
    print("\n--- Entrenando Clustering K-Means ---")
    k_values = [2, 3, 4, 5]
    best_k = 3
    best_sil = -1
    best_kmeans = None
    clustering_eval = {}

    # Muestra para calculo rapido de silueta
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

    print(f"Cluster optimo seleccionado: k={best_k} (Silueta: {best_sil:.4f})")
    kmeans_path = os.path.join(models_dir, "kmeans_model.joblib")
    joblib.dump(best_kmeans, kmeans_path)

    metrics_report["clustering"] = {
        "optimal_k": best_k,
        "eval_by_k": clustering_eval,
        "best_silhouette": float(best_sil)
    }

    # Guardar resumen de metricas en JSON
    metrics_path = os.path.join(models_dir, "metrics_summary.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=4)

    print(f"\nResumen de metricas guardado en: {metrics_path}")
    print("Entrenamiento completado exitosamente.")

if __name__ == "__main__":
    train_and_evaluate()
