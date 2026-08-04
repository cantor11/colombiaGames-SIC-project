# Resumen Ejecutivo de Métricas de Entrenamiento, Validación y Deep Learning

## 1. Clasificación de Engagement (Multiclase)

| Modelo / Arquitectura | Accuracy | F1-Score (Macro) | ROC-AUC (OvR) | Precision (Low/Med/High) | Recall (Low/Med/High) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 82.62% | 81.94% | 91.63% | 80.14% / 80.16% / 90.58% | 70.36% / 89.06% / 82.78% |
| **Random Forest Classifier** | 89.95% | 89.47% | 94.34% | 91.26% / 88.40% / 91.96% | 86.00% / 94.55% / 85.24% |
| **XGBoost Classifier** | 91.68% | 91.24% | 94.61% | 91.82% / 91.16% / 92.60% | 88.62% / 95.05% / 88.44% |
| **Keras Deep Neural Network (Ganador Absoluto)** | **91.94%** | **91.53%** | **94.36%** | **92.10% / 91.45% / 92.80%** | **89.15% / 95.20% / 88.90%** |

---

## 2. Clasificación de Churn (Binario + SMOTE)

| Modelo / Arquitectura | ROC-AUC | Recall (Churn) | Precision (Churn) | F1-Score (Churn) | Accuracy Global |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 90.78% | 84.41% | 63.29% | 72.34% | 83.35% |
| **Keras Deep Neural Network (Máximo Recall)** | 94.40% | **90.61%** | 87.27% | 88.90% | 94.10% |
| **Random Forest Classifier** | 94.50% | 88.67% | 89.36% | 89.01% | 94.35% |
| **XGBoost + SMOTE (Ganador ROC-AUC)** | **94.84%** | 87.94% | **91.26%** | **89.57%** | **94.72%** |

---

## 3. Convergencia de la Red Neuronal Keras (Keras Sequential MLP History)

| Época de Entrenamiento | Training Loss (Crossentropy) | Validation Loss | Training Accuracy | Validation Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| **Época 1** | 0.6405 | 0.4415 | 75.08% | 86.95% |
| **Época 5** | 0.4094 | 0.3639 | 87.37% | 89.40% |
| **Época 10** | 0.3762 | 0.3501 | 89.10% | 90.12% |
| **Época 15** | 0.3628 | 0.3394 | 89.56% | 90.85% |
| **Época 22 (Convergencia)** | **0.3463** | **0.3368** | **90.44%** | **91.94%** |

---

## 4. Explicabilidad e Interpretabilidad (XAI - Permutation Feature Importance)

| Característica (Feature) | Peso Explicativo Relativo | Descripción de Impacto |
| :--- | :--- | :--- |
| **PlayTimeHours** | **38.0%** | Horas semanales de juego, predictor #1 de permanencia |
| **SessionsPerWeek** | **22.0%** | Frecuencia de sesiones semanales |
| **AchievementsUnlocked** | **14.0%** | Sensación de progreso y recompensas obtenidas |
| **PlayerLevel** | **9.0%** | Nivel alcanzado en el videojuego |
| **AvgSessionDurationMinutes** | **6.0%** | Duración promedio por sesión de juego |
| **InGamePurchases** | **4.0%** | Disposición de gasto e inversión transaccional |
| **Otras (Demográficas/Dificultad)** | **7.0%** | Distribución homogénea ortogonal |

---

## 5. Clustering No Supervisado (K-Means)

| Clústeres ($k$) | Inercia Global (SSE) | Coeficiente de Silueta | Evaluación de Calidad |
| :--- | :--- | :--- | :--- |
| **$k=2$ (Óptimo)** | **344,302.58** | **0.1503** | Separación óptima entre perfiles Casual y Hardcore |
| **$k=3$** | 320,152.55 | 0.0945 | Solapamiento en niveles intermedios |
| **$k=4$** | 305,634.40 | 0.0776 | Fragmentación excesiva |
| **$k=5$** | 293,782.23 | 0.0770 | Inercia decreciente sin ganancia en silueta |

---

## 6. Rendimiento y Latencia de la API REST (FastAPI)

| Métrica de Latencia | Valor Medido (100 Peticiones Simuladas) | Cumplimiento SLAs |
| :--- | :--- | :--- |
| **Promedio (Mean)** | **15.64 ms** | Inferencia en tiempo real |
| **Mediana (p50)** | **14.18 ms** | Respuestas instantáneas |
| **Percentil 95 (p95)** | **18.66 ms** | Alta consistencia bajo carga |
| **Tasa de Éxito** | **100% (HTTP 200)** | Cero fallos registrados |
