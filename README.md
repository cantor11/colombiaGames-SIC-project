# PredictivePlayer: Sistema Inteligente de Clasificación, Segmentación y API REST

**Samsung Innovation Campus - AI Course (Edición 2025-2026)**  
**Proyecto Capstone | Equipo:** Visionary mind IA  
**Integrantes:** Junior Cantor (Líder), Alan van Grieken, Santiago Veloza, Julián Castañeda, Juan Jimenez  
**Empresa Beneficiaria:** Colombia Games SAS  
**Nivel de Madurez Tecnológica (TRL):** TRL 6 (Prototipo validado en entorno relevante)

---

## 1. Resumen Ejecutivo y Caso de Negocio

El proyecto **PredictivePlayer** aborda la problemática estratégica de deserción de usuarios (_churn_) e ineficiencia en la monetización dentro de la plataforma de videojuegos de **Colombia Games SAS**. Mediante una solución basada en Inteligencia Artificial y Aprendizaje Profundo (Deep Learning con TensorFlow/Keras), el sistema predice en tiempo real y de forma simultánea 3 tareas clave: el nivel de _engagement_ del jugador, su probabilidad de abandono (_churn_) y su segmentación comercial de comportamiento.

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
│   ├── GUIA_PREPARACION_ENTREVISTA_COLOMBIA_GAMES.md # Guía técnica para entrevista con Colombia Games
│   ├── INFORME_TECNICO_PREDICTIVEPLAYER.pdf # Informe técnico final en formato PDF (Presentación mejorada)
│   ├── Diapositivas_PredictivePlayer.pdf # Diapositivas oficiales de presentación
│   ├── Video_presentacion_Visionary_mind_ia.mov # Video demostrativo de presentación (3 min)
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
│   └── training_metrics.md
├── scripts/                            # Scripts de automatización (.ps1 para Windows, .sh para Linux)
│   ├── install_dependencies.ps1 / .sh
│   ├── train_models.ps1 / .sh
│   ├── run_api.ps1 / .sh
│   ├── run_frontend.ps1 / .sh
│   ├── run_tests.ps1 / .sh
│   ├── run_all.ps1 / .sh
│   └── README.md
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
├── requirements.txt                    # Dependencias unificadas del proyecto
└── README.md                           # Guía oficial del repositorio
```

---

## 3. Guía de Instalación y Ejecución

### 3.1 Automatización con Scripts (`/scripts`)

El proyecto incluye scripts de automatización para **Windows (PowerShell `.ps1`)** y **Linux / macOS (Bash `.sh`)** en la carpeta `scripts/`:

- **Ejecución Integral Completa (Pruebas + API + Frontend)**:
  - Windows: `.\scripts\run_all.ps1`
  - Linux/macOS: `./scripts/run_all.sh`
- **Instalación de Dependencias**:
  - Windows: `.\scripts\install_dependencies.ps1`
  - Linux/macOS: `./scripts/install_dependencies.sh`
- **Entrenamiento de Modelos**:
  - Windows: `.\scripts\train_models.ps1`
  - Linux/macOS: `./scripts/train_models.sh`
- **Iniciar Backend API REST**:
  - Windows: `.\scripts\run_api.ps1`
  - Linux/macOS: `./scripts/run_api.sh`
- **Iniciar Frontend Web Streamlit**:
  - Windows: `.\scripts\run_frontend.ps1`
  - Linux/macOS: `./scripts/run_frontend.sh`

---

### 3.2 Ejecución Manual de Comandos

#### 1. Instalación de Dependencias

```bash
pip install -r requirements.txt
```

#### 2. Entrenamiento de Modelos

```bash
python src/train.py
```

#### 3. Iniciar Aplicación Web (Frontend Streamlit)

```bash
streamlit run frontend/app.py
```

Acceso desde el navegador: `http://localhost:8501`

#### 4. Iniciar Backend API REST (FastAPI)

```bash
uvicorn src.api.main:app --reload --port 8000
```

- **Swagger UI**: `http://127.0.0.1:8000/docs`
- **ReDoc**: `http://127.0.0.1:8000/redoc`

#### 5. Ejecutar Pruebas Automatizadas y Benchmark

```bash
pytest tests/
python tests/stress_test.py
```
