# PredictivePlayer: Sistema Inteligente de Clasificación, Segmentación y API REST

**Samsung Innovation Campus - AI Course (Edición 2025-2026)**  
**Proyecto Capstone | Equipo:** Visionary mind IA  
**Integrantes:** Junior Cantor (Líder), Alan van Grieken, Santiago Veloza, Julián Castañeda, Juan Jimenez  
**Empresa Beneficiaria:** Colombia Games SAS  
**Nivel de Madurez Tecnológica (TRL):** TRL 6 (Prototipo validado en entorno relevante)  

---

## 1. Resumen Ejecutivo y Caso de Negocio

El proyecto **PredictivePlayer** aborda la problemática estratégica de deserción de usuarios (*churn*) e ineficiencia en la monetización dentro de la plataforma de videojuegos de **Colombia Games SAS**. Mediante una solución basada en Inteligencia Artificial y Aprendizaje Profundo (Deep Learning con TensorFlow/Keras), el sistema predice en tiempo real el nivel de *engagement* del jugador, su probabilidad de abandono y lo asigna a un clúster de comportamiento psicográfico.

### Métricas Clave de Rendimiento:
- **Clasificación de Engagement (Multiclase)**: Red Neuronal Profunda (`Keras Sequential MLP`) alcanzando una exactitud (Accuracy) del **91.94%**, F1-Score Macro del **91.53%** y ROC-AUC del **94.36%**.
- **Clasificación de Churn (Binario + SMOTE)**: Ensamble `XGBoost` alcanzando un ROC-AUC del **94.84%** y un F1-Score del **89.57%** (Keras DL Recall: **90.61%**).
- **Segmentación de Usuarios**: Algoritmo `K-Means` con $k=2$ clústeres óptimos (Coeficiente de Silueta: **0.1503**).
- **Despliegue de Inferencia (API REST & Web UI)**: Latencia media de respuesta de **15.64 ms** servida mediante **FastAPI** e interfaz gráfica web interactiva con **Streamlit**.

---

## 2. Arquitectura del Sistema

```
                        +----------------------------------------+
                        |   Dataset: 40,034 Jugadores (CSV)     |
                        +----------------------------------------+
                                           |
                                           v
                        +----------------------------------------+
                        | Pipeline: StandardScaler & OneHotEncoder|
                        +----------------------------------------+
                                           |
                +--------------------------+--------------------------+
                |                                                     |
                v                                                     v
+-------------------------------+                     +-------------------------------+
| TensorFlow / Keras DL MLP     |                     | Machine Learning & Clustering |
| - Dense (128, 64, 32, 3/1)    |                     | - XGBoost & Random Forest     |
| - BatchNormalization          |                     | - SMOTE (Balanceo de Churn)   |
| - Dropout (0.3/0.2)           |                     | - K-Means (Segmentacion k=2)  |
+-------------------------------+                     +-------------------------------+
                |                                                     |
                +--------------------------+--------------------------+
                                           |
                                           v
                        +----------------------------------------+
                        |  Microservicio API REST (FastAPI)       |
                        |  - POST /predict/engagement (Keras/XGB)|
                        |  - POST /predict/churn (XGB/Keras)     |
                        |  - POST /predict/cluster (K-Means)     |
                        |  - POST /predict/all (Evaluación 3-in-1)|
                        +----------------------------------------+
                                           |
                                           v
                        +----------------------------------------+
                        |   Interfaz Web Interactiva (Streamlit) |
                        |   - front/app.py                        |
                        |   - Inferencia con Perfiles Sinteticos  |
                        +----------------------------------------+
```

---

## 3. Estructura del Repositorio

```
colombiaGames-SIC-project/
├── data/                               # Datasets del proyecto
│   └── online_gaming_behavior_dataset.csv
├── docs/                               # Documentación oficial Capstone
│   └── INFORME_TECNICO_FINAL.docx      # Informe técnico final en formato Word (.docx 1.4 MB)
├── front/                              # Aplicación Web Interactiva Streamlit
│   ├── app.py                          # Dashboard Web principal
│   ├── utils.py                        # Perfiles de prueba y conectividad API REST
│   └── requirements.txt                # Dependencias del frontend
├── dev/
│   ├── api/                            # Backend API REST con FastAPI
│   │   ├── main.py                     # Servidor FastAPI con soporte Keras DL y XGBoost
│   │   └── schemas.py                  # Modelos Pydantic y metadatos de respuesta
│   ├── models/                         # Modelos serializados (.keras y .joblib)
│   │   ├── preprocessor.joblib
│   │   ├── engagement_model.joblib
│   │   ├── churn_model.joblib
│   │   ├── keras_engagement_model.keras
│   │   ├── keras_churn_model.keras
│   │   ├── kmeans_model.joblib
│   │   └── metrics_summary.json
│   ├── notebooks/                      # Jupyter Notebooks
│   │   ├── eda_and_modeling.ipynb      # Notebook interactivo con EDA, Keras DL y XAI
│   │   └── eda_and_modeling_executed.ipynb
│   ├── reports/                        # Figuras y gráficos generados (9 figuras PNG)
│   │   └── figures/
│   ├── results/                        # Resumen de métricas en Markdown
│   │   └── training_metrics.md
│   ├── src/                            # Pipeline modular de Python
│   │   ├── pipeline.py                 # Transformación de datos y codificación
│   │   └── train.py                    # Script ejecutable de entrenamiento Keras y ML
│   └── tests/                          # Suite de pruebas automatizadas y estrés (17 tests)
│       ├── test_api.py                 # Pruebas de endpoints FastAPI
│       ├── test_front.py               # Pruebas del módulo frontend Streamlit
│       ├── test_models.py              # Pruebas de inferencia de modelos .keras y .joblib
│       ├── test_pipeline.py            # Pruebas de transformación de características
│       └── stress_test.py              # Benchmark de latencia (100 peticiones)
├── INFORME_TECNICO.md                  # Informe técnico alternativo en Markdown
├── requirements.txt                    # Dependencias del proyecto
└── README.md                           # Documentación principal
```

---

## 4. Guía de Instalación y Ejecución

### 4.1 Requisitos Previos e Instalación

Instala las dependencias del proyecto:

```bash
pip install -r requirements.txt
```

### 4.2 Entrenamiento de Modelos Keras DL y Machine Learning

Para re-entrenar todos los modelos desde cero y actualizar los archivos serializados en `dev/models/`:

```bash
python dev/src/train.py
```

### 4.3 Iniciar la Aplicación Web (Streamlit Frontend)

Para lanzar el portal web interactivo:

```bash
streamlit run front/app.py
```

Accede a la interfaz desde tu navegador: `http://localhost:8501`

### 4.4 Iniciar la API REST en Producción (Backend FastAPI)

Inicia el servidor Uvicorn:

```bash
uvicorn dev.api.main:app --reload --port 8000
```

- **Swagger UI**: `http://127.0.0.1:8000/docs`
- **ReDoc**: `http://127.0.0.1:8000/redoc`

### 4.5 Ejecutar la Suite de Pruebas y Benchmark de Latencia

Para ejecutar las 17 pruebas unitarias e integrales:

```bash
pytest dev/tests/
```

Para realizar la prueba de carga y benchmark de latencia:

```bash
python dev/tests/stress_test.py
```
