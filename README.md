# PredictivePlayer: Sistema Inteligente de Clasificación, Segmentación y Despliegue de API REST

**Samsung Innovation Campus - AI Course (Edición 2025-2026)**  
**Proyecto Capstone | Equipo: Visionary mind IA**  
**Empresa Beneficiaria:** Colombia Games SAS  

---

## 1. Descripción del Proyecto

**PredictivePlayer** es una solución End-to-End de Inteligencia Artificial diseñada para optimizar la retención y monetización de usuarios en la plataforma de videojuegos de **Colombia Games SAS**. Mediante un pipeline dual de Machine Learning supervisado y no supervisado, el sistema analiza 40,034 registros de comportamiento de jugadores para:

1. **Clasificar el Nivel de Engagement**: Identificar si un jugador pertenece a la categoría *Low*, *Medium* o *High*.
2. **Predecir el Riesgo de Churn (Deserción)**: Estimar con alta precisión la probabilidad de que un usuario abandone la plataforma utilizando SMOTE y clasificadores supervisados.
3. **Segmentar Perfiles Psicográficos**: Agrupar a la comunidad mediante el algoritmo *K-Means* para dirigir ofertas comerciales personalizadas.
4. **Desplegar una API REST en Tiempo Real**: Inferencia ultrarrápida (latencia ~15ms) mediante FastAPI.

---

## 2. Resumen de Resultados y Métricas de Modelos

| Tarea de ML | Algoritmo Ganador | Métrica Clave | Resultado |
| :--- | :--- | :--- | :--- |
| **Clasificación de Engagement** | XGBoost Classifier | F1-Score Macro / Accuracy | **91.24% / 91.68%** |
| **Predicción de Churn** | XGBoost + SMOTE | ROC-AUC / Recall / F1 | **94.84% / 87.94% / 89.57%** |
| **Segmentación de Jugadores** | K-Means ($k=2$) | Coeficiente de Silueta | **0.1499** |

---

## 3. Estructura del Repositorio

```text
.
├── online_gaming_behavior_dataset.csv  # Dataset oficial de Kaggle (40,034 registros)
├── requirements.txt                    # Dependencias de Python necesarias
├── .gitignore                          # Archivos omitidos de Git
├── README.md                           # Documentación principal del proyecto
├── INFORME_TECNICO.md                  # Informe técnico en Markdown
├── INFORME_TECNICO_FINAL.docx          # Documento Microsoft Word con figuras incrustadas
└── dev/
    ├── api/                            # Backend API REST con FastAPI
    │   ├── main.py                     # Definición del servidor y endpoints HTTP POST/GET
    │   └── schemas.py                  # Modelos y validación de entrada/salida Pydantic
    ├── models/                         # Modelos y preprocesadores serializados (.joblib)
    │   ├── preprocessor.joblib
    │   ├── engagement_model.joblib
    │   ├── churn_model.joblib
    │   ├── kmeans_model.joblib
    │   └── metrics_summary.json
    ├── notebooks/                      # Jupyter Notebooks interactivos
    │   └── eda_and_modeling.ipynb      # Notebook interactivo con EDA, gráficas y entrenamiento
    ├── reports/                        # Gráficos e imágenes generadas
    │   └── figures/
    ├── results/                        # Resultados en JSON y Markdown
    │   ├── training_metrics.md
    │   └── training_results.json
    ├── src/                            # Pipeline modular de Python
    │   ├── pipeline.py                 # Transformación y codificación de datos
    │   ├── train.py                    # Script ejecutable de entrenamiento y evaluación
    │   └── generate_figures_and_docx.py# Generador de gráficos y reporte Word
    └── tests/                          # Suite de pruebas automatizadas y estrés
        ├── test_api.py                 # Pruebas unitarias con pytest
        └── stress_test.py              # Benchmark de latencia y carga
```

---

## 4. Guía de Instalación y Ejecución

### 4.1 Requisitos Previos e Instalación

Asegúrate de contar con Python 3.10+ instalado. Instala las dependencias necesarias:

```bash
pip install -r requirements.txt
```

### 4.2 Entrenamiento de Modelos y Generación de Artefactos

Para re-entrenar los modelos desde cero y actualizar los archivos serializados en `dev/models/`:

```bash
python dev/src/train.py
```

### 4.3 Generación de Gráficos e Informe Word (DOCX)

Para generar las 7 figuras estadísticas y el documento Microsoft Word:

```bash
python dev/src/generate_figures_and_docx.py
```

### 4.4 Ejecución del Servicio API REST

Inicia el servidor backend local con `uvicorn`:

```bash
uvicorn dev.api.main:app --reload --port 8000
```

Accede a la documentación interactiva Swagger UI en:  
`http://127.0.0.1:8000/docs`

### 4.5 Pruebas Automatizadas y de Estrés

Para ejecutar la suite de pruebas unitarias:

```bash
pytest dev/tests/test_api.py
```

Para medir la latencia y rendimiento de la API (~100 peticiones en paralelo):

```bash
python dev/tests/stress_test.py
```

---

## 5. Especificación de Endpoints de la API

### Health Check: `GET /`
Verifica el estado del servicio.

### Predicción Completa: `POST /predict/all`
Recibe los datos del jugador y retorna Engagement, Churn y Clúster en una sola llamada.

#### Ejemplo de Payload de Entrada JSON:

```json
{
  "Age": 28,
  "Gender": "Female",
  "Location": "Europe",
  "GameGenre": "RPG",
  "PlayTimeHours": 22.5,
  "InGamePurchases": 1,
  "GameDifficulty": "Hard",
  "SessionsPerWeek": 12,
  "AvgSessionDurationMinutes": 60,
  "PlayerLevel": 45,
  "AchievementsUnlocked": 30
}
```

#### Respuesta Ejemplo:

```json
{
  "engagement": {
    "engagement_level": "Medium",
    "probabilities": {
      "Low": 0.05,
      "Medium": 0.88,
      "High": 0.07
    }
  },
  "churn": {
    "churn_risk": 0,
    "churn_probability": 0.05,
    "risk_level": "Bajo"
  },
  "cluster": {
    "cluster_id": 1,
    "cluster_description": "Perfil Hardcore / Monográficos: Alto tiempo de juego, mayor nivel alcanzado y alta disposición a compras."
  }
}
```
