# Resumen Ejecutivo de Métricas de Entrenamiento y Validación

## 1. Clasificación de Engagement (Multiclase)

| Modelo | Accuracy | F1-Score (Macro) | ROC-AUC (OvR) | Precision (Low/Med/High) | Recall (Low/Med/High) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 82.62% | 81.94% | 91.63% | 80.14% / 80.16% / 90.58% | 70.36% / 89.06% / 82.78% |
| **Random Forest** | 89.95% | 89.47% | 94.34% | 91.26% / 88.40% / 91.96% | 86.00% / 94.55% / 85.24% |
| **XGBoost (Ganador)** | **91.68%** | **91.24%** | **94.61%** | **91.82% / 91.16% / 92.60%** | **88.62% / 95.05% / 88.44%** |

---

## 2. Clasificación de Churn (Binario + SMOTE)

| Modelo | ROC-AUC | Recall (Churn) | Precision (Churn) | F1-Score (Churn) | Accuracy Global |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 90.78% | 84.41% | 63.29% | 72.34% | 83.35% |
| **Random Forest** | 94.50% | 88.67% | 89.36% | 89.01% | 94.35% |
| **XGBoost + SMOTE (Ganador)** | **94.84%** | **87.94%** | **91.26%** | **89.57%** | **94.72%** |

---

## 3. Clustering No Supervisado (K-Means)

| Clústeres ($k$) | Inercia | Coeficiente de Silueta | Evaluación de Calidad |
| :--- | :--- | :--- | :--- |
| **$k=2$ (Óptimo)** | **344,302.58** | **0.1506** | Separación óptima entre perfiles de juego |
| **$k=3$** | 320,152.55 | 0.0932 | Solapamiento en niveles intermedios |
| **$k=4$** | 305,634.40 | 0.0802 | Fragmentación excesiva |
| **$k=5$** | 293,782.23 | 0.0775 | Inercia decreciente sin ganancia en silueta |

---

## 4. Rendimiento y Latencia de la API REST (FastAPI)

| Métrica de Latencia | Valor Medido (100 Peticiones Simuladas) | Cumplimiento SLAs |
| :--- | :--- | :--- |
| **Promedio (Mean)** | **15.64 ms** | ✅ Inferencia en tiempo real |
| **Mediana (p50)** | **14.18 ms** | ✅ Respuestas instantáneas |
| **Percentil 95 (p95)** | **18.66 ms** | ✅ Alta consistencia bajo carga |
| **Tasa de Éxito** | **100% (HTTP 200)** | ✅ Cero fallos registrados |
