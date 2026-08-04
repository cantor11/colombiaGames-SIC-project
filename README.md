# PredictivePlayer: Sistema Inteligente de Clasificación, Segmentación y API REST

**Samsung Innovation Campus - AI Course (Edición 2025-2026)**  
**Proyecto Capstone | Equipo:** Visionary mind IA  
**Integrantes:** Junior Cantor (Líder), Alan van Grieken, Santiago Veloza, Julián Castañeda, Juan Jimenez  
**Empresa Beneficiaria:** Colombia Games SAS  
**Nivel de Madurez Tecnológica (TRL):** TRL 6 (Prototipo validado en entorno relevante)  

---

## 1. Resumen Ejecutivo y Caso de Negocio

El proyecto **PredictivePlayer** aborda la problemática estratégica de deserción de usuarios (*churn*) e ineficiencia en la monetización dentro de la plataforma de videojuegos de **Colombia Games SAS**. Mediante una solución basada en Inteligencia Artificial y Aprendizaje Profundo (Deep Learning con TensorFlow/Keras), el sistema predice en tiempo real y de forma simultánea 3 tareas clave: el nivel de *engagement* del jugador, su probabilidad de abandono (*churn*) y su segmentación comercial de comportamiento.

### Métricas Clave de Rendimiento:
- **Clasificación de Engagement (Multiclase)**: Red Neuronal Profunda (`Keras Sequential MLP`) alcanzando una exactitud (Accuracy) del **91.94%**, F1-Score Macro del **91.53%** y ROC-AUC del **94.36%**.
- **Clasificación de Churn (Binario + SMOTE)**: Ensamble `XGBoost` alcanzando un ROC-AUC del **94.84%** y un F1-Score del **89.57%** (Keras DL Recall: **90.61%**).
- **Segmentación de Usuarios (K-Means)**: Algoritmo `K-Means` separando con claridad el **Perfil 0 (Monetizable / Comprador)** del **Perfil 1 (Free-to-Play / F2P)** con Coeficiente de Silueta de **0.1503**.
- **Despliegue de Inferencia (API REST & Web UI)**: Latencia media de respuesta de **15.64 ms** servida mediante **FastAPI** e interfaz gráfica web interactiva con **Streamlit**.

---

## 2. Estructura del Repositorio

```
colombiaGames-SIC-project/
├── data/
│   └── raw/                            # Dataset original del proyecto
│       └── online_gaming_behavior_dataset.csv
├── docs/                               # Documentación oficial Capstone
│   ├── INFORME_TECNICO.pdf             # Informe técnico final en formato PDF
│   ├── Diapositivas_PredictivePlayer.pdf # Diapositivas oficiales de presentación
│   ├── SIC CAPSTONE - Action Plan Formalizado.pdf
│   └── SIC_AI_Capstone Project_Action Plan.docx.pdf
├── frontend/                           # Aplicación Web Interactiva Streamlit
│   ├── app.py                          # Dashboard Web principal
│   └── utils.py                        # Perfiles de prueba y conectividad API REST
├── models/                             # Modelos serializados (.keras, .weights.h5 y .joblib)
│   ├── preprocessor.joblib
│   ├── engagement_model.joblib
│   ├── churn_model.joblib
│   ├── keras_engagement_model.keras
│   ├── keras_engagement_weights.weights.h5
│   ├── keras_churn_model.keras
│   ├── keras_churn_weights.weights.h5
│   ├── kmeans_model.joblib
│   └── metrics_summary.json
├── notebooks/                          # Jupyter Notebooks de análisis exploratorio
│   ├── eda_and_modeling.ipynb
│   └── eda_and_modeling_executed.ipynb
├── reports/                            # Gráficas y reportes de métricas
│   ├── figures/                        # 9 Figuras PNG explicativas
│   ├── metrics_summary.json
│   └── training_metrics.md
├── src/                                # Código Fuente Modular
│   ├── api/                            # Servicio API REST FastAPI
│   │   ├── main.py                     # Servidor FastAPI (Keras DL y XGBoost)
│   │   └── schemas.py                  # Modelos Pydantic y metadatos
│   ├── pipeline.py                     # Carga y transformación de datos
│   └── train.py                        # Script ejecutable de entrenamiento Keras y ML
├── tests/                              # Suite de Pruebas Automatizadas en la Raíz
│   ├── test_api.py                     # Pruebas de endpoints FastAPI
│   ├── test_front.py                   # Pruebas del módulo frontend Streamlit
│   ├── test_models.py                  # Pruebas de inferencia de modelos
│   ├── test_pipeline.py                # Pruebas de transformación de características
│   └── stress_test.py                  # Benchmark de latencia (100 peticiones)
├── .gitignore                          # Exclusiones de control de versiones
├── INFORME_TECNICO.md                  # Informe técnico en Markdown
├── requirements.txt                    # Dependencias unificadas del proyecto
└── README.md                           # Guía oficial del repositorio
```

---

## 3. Guía de Instalación y Ejecución

### 3.1 Requisitos Previos e Instalación

Instala todas las dependencias unificadas del proyecto:

```bash
pip install -r requirements.txt
```

### 3.2 Entrenamiento de Modelos Keras DL y Machine Learning

Para re-entrenar todos los modelos desde cero y actualizar los archivos serializados en `models/`:

```bash
python src/train.py
```

### 3.3 Iniciar la Aplicación Web (Frontend Streamlit)

Para lanzar la interfaz gráfica web interactiva:

```bash
streamlit run frontend/app.py
```

Accede a la interfaz desde tu navegador: `http://localhost:8501`

### 3.4 Iniciar el Backend API REST (FastAPI)

Para desplegar el servicio de microservicios:

```bash
uvicorn src.api.main:app --reload --port 8000
```

- **Swagger UI (Documentación Interactiva)**: `http://127.0.0.1:8000/docs`
- **ReDoc**: `http://127.0.0.1:8000/redoc`

### 3.5 Ejecutar la Suite de Pruebas y Benchmark de Latencia

Para ejecutar las 17 pruebas unitarias e integrales:

```bash
pytest tests/
```

Para realizar el benchmark de latencia (100 peticiones en ráfaga):

```bash
python tests/stress_test.py
```
