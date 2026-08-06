# Guía Definitiva de Preparación de Entrevistas Técnicas - Colombia Games SAS

**Proyecto:** PredictivePlayer (Samsung Innovation Campus AI Course 2025-2026)  
**Rol:** Ingeniero de Software & AI Lead  
**Empresa Beneficiaria:** Colombia Games SAS  
**Nivel TRL:** TRL 6 (Prototipo Validado en Entorno Relevante)  

---

## Bloque 1: Problema de Negocio y Caso de Uso (Dolores a Sanar)

### ¿Qué problema de negocio busca resolver PredictivePlayer para Colombia Games SAS?
**Respuesta:**  
En la industria de videojuegos *Free-to-Play* (F2P), la retención de usuarios y la monetización son los dos factores críticos para la supervivencia financiera. Colombia Games SAS enfrentaba tres dolores principales:
1. **Deserción silenciosa (Churn no detectado):** Los jugadores abandonan el juego sin previo aviso, haciendo que las campañas de reactivación sean tardías e ineficaces.
2. **Monetización ineficiente:** No se identificaban de forma temprana los usuarios con alta propensión a realizar compras in-game (*In-Game Purchases*), aplicando las mismas promociones a todos los usuarios por igual.
3. **Falta de personalización:** Imposibilidad de segmentar automáticamente a la comunidad según su comportamiento real de juego (horas semanales, nivel alcanzado, logros desbloqueados).

**Solución:**  
PredictivePlayer implementa un sistema multimodelo de IA que evalúa en tiempo real cada registro de jugador y entrega simultáneamente 3 respuestas:
- Nivel de **Engagement** (*Low, Medium, High*) mediante **Keras Deep Learning (MLP)** y **XGBoost**.
- Riesgo de **Churn** (*0 o 1*) con probabilidad continua mediante **XGBoost + SMOTE** y **Keras DL**.
- **Clúster Comercial** (*Monetizable / Comprador vs Free-to-Play*) mediante **K-Means**.

---

## Bloque 2: Selección y Justificación de Arquitectura de Modelos

### ¿Por qué eligió una Red Neuronal Profunda (Keras Sequential MLP) para el Engagement?
**Respuesta:**  
El nivel de *engagement* representa una interacción no lineal compleja entre múltiples dimensiones temporales y conductuales (ej. relación entre *PlayTimeHours*, *SessionsPerWeek* y *AvgSessionDurationMinutes*). 
- La arquitectura Keras MLP estructurada (`Dense(128) -> BatchNormalization -> Dropout(0.3) -> Dense(64) -> Dropout(0.2) -> Dense(32) -> Softmax(3)`) permite aprender representaciones jerárquicas y fronteras de decisión suaves entre las clases *Low*, *Medium* y *High*.
- **Resultado:** Alcanzó un **91.63% de Accuracy**, **91.19% de F1-Macro** y **94.49% de ROC-AUC**, compitiendo al nivel de XGBoost (91.68% Acc) y superando ampliamente a la Regresión Logística (82.62%).

### ¿Por qué usó XGBoost + SMOTE para la clasificación de Churn?
**Respuesta:**  
En el dataset, los usuarios en riesgo de Churn severo representan una minoría. Si entrenáramos directamente sin balanceo, el modelo tendería a sesgarse hacia la clase mayoritaria (*Retenidos*).
1. **SMOTE (Synthetic Minority Over-sampling Technique):** Sintetizó ejemplos en el espacio de características numéricas para balancear la clase minoritaria antes del ajuste.
2. **XGBoost Classifier:** Los árboles de decisión potenciados por gradiente (*Gradient Boosted Decision Trees*) manejan de forma nativa interacciones complejas no lineales y son robustos ante outliers.
- **Resultado:** XGBoost logró el mejor rendimiento global en Churn con un **ROC-AUC del 94.84%**, una **Precisión del 91.26%** y un **F1-Score del 89.57%**. Si se priorizara la captura máxima de deserciones (*Recall*), Keras DL alcanza un **91.04% de Recall**.

### ¿Por qué seleccionó K-Means para la segmentación no supervisada?
**Respuesta:**  
K-Means es computacionalmente eficiente ($O(k \cdot n \cdot d)$) y altamente interpretable para equipos de marketing y producto. Al evaluar diferentes valores de $k \in [2, 3, 4, 5]$ mediante el Coeficiente de Silueta e Inercia (*Elbow Method*), $k=2$ resultó ser la partición matemáticamente más limpia (Silueta: **0.1486**).
- El algoritmo separó automáticamente el dataset en dos perfiles comerciales claros:
  - **Clúster ID 0 (Perfil Monetizable / Comprador):** Usuarios con propensión activa a compras *in-game*.
  - **Clúster ID 1 (Perfil Free-to-Play / No Comprador):** Usuarios casuales sin transacciones financieras.

---

## Bloque 3: Validación Técnica, Métricas y Control de Overfitting

### ¿Cómo sabe que los modelos están bien entrenados y no sufren de Overfitting?
**Respuesta:**  
Se aplicó un riguroso protocolo de validación cruzada e inspección de curvas de aprendizaje:
1. **División de Datos:** División estratificada 80% entrenamiento / 20% prueba (`test_size=0.2`, `stratify=y_engagement`), garantizando la misma distribución de clases en ambos conjuntos.
2. **Monitoreo de Curvas de Pérdida en Keras:** Durante el entrenamiento de la Red Neuronal, se separó un 15% de datos para validación continua (`validation_split=0.15`). Las curvas `loss` vs `val_loss` convergieron suavemente sin divergencia (Pérdida de validación final: `0.3423`).
3. **Early Stopping:** Se utilizó un *callback* `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)` que detuvo automáticamente el entrenamiento cuando la pérdida de validación dejó de mejorar, restaurando los mejores pesos del modelo.
4. **Métricas Multidimensionales:** No dependemos únicamente del Accuracy. Validamos **F1-Score Macro** (91.19% Keras / 91.24% XGBoost) y **ROC-AUC One-vs-Rest** (94.49%), lo que garantiza un comportamiento equilibrado en las 3 clases.

---

## Bloque 4: Preprocesamiento e Ingeniería de Características

### ¿Cómo preparó los datos y cómo maneja categorías no vistas en producción?
**Respuesta:**  
Diseñamos un pipeline modular con Scikit-Learn (`ColumnTransformer`) que aplica:
1. **Variables Numéricas (7):** `StandardScaler()` para normalizar características continuas como *PlayTimeHours*, *PlayerLevel*, *SessionsPerWeek*, reduciendo el sesgo por diferencias de escala.
2. **Variables Categóricas (4):** `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` sobre *Gender*, *Location*, *GameGenre* y *GameDifficulty*.
- **Manejo de Categorías No Vistas:** La configuración `handle_unknown='ignore'` garantiza que si un usuario en producción ingresa una ubicación o género no visto durante el entrenamiento (ej. un valor fuera de catálogo), el codificador asignará automáticamente ceros en los vectores correspondientes en lugar de lanzar una excepción en tiempo de ejecución.
- **Dimensión de Entrada:** Genera una matriz procesada limpia de **21 dimensiones** lista para los modelos Keras, XGBoost y K-Means.

---

## Bloque 5: Explicabilidad e Interpretabilidad (XAI)

### ¿Cómo explica las predicciones a los tomadores de decisiones de Colombia Games SAS?
**Respuesta:**  
Utilizamos **Permutation Feature Importance** (Importancia por Permutación de Características) para medir cuánto se degrada la métrica del modelo al desordenar aleatoriamente cada variable.
- **Top 3 Variables con Mayor Peso Explicativo:**
  1. **PlayTimeHours (38%):** Es el indicador principal; reducciones drásticas en horas semanales de juego anticipan Churn antes de cualquier otro síntoma.
  2. **SessionsPerWeek (22%):** La frecuencia de inicio de sesión confirma el hábito del jugador.
  3. **AchievementsUnlocked (14%):** Refleja la progresión en el juego y el enganche emocional con las mecánicas.
- **Impacto para el Negocio:** Permite a Colombia Games SAS comprender el *por qué* de una alerta de Churn o Engagement bajo, facilitando la creación de campañas de retención específicas basadas en horas de juego o recompensas de logros.

---

## Bloque 6: Arquitectura de Software, API REST y Despliegue

### ¿Cómo está estructurado el sistema y cuál es el rendimiento de la API en producción?
**Respuesta:**  
Diseñamos una arquitectura modular orientada a microservicios:
- **Backend API REST (FastAPI + Pydantic):** Expone endpoints validados estricta y tipadamente (`/predict/engagement`, `/predict/churn`, `/predict/cluster` y `/predict/all`).
- **Pruebas de Estrés y Latencia (`tests/stress_test.py`):** En ráfagas de 100 peticiones concurrentes, la API registró un **100% de tasa de éxito** con una **latencia promedio de 24.30 ms** (mediana p50: **19.10 ms**, p95: **41.16 ms**).
- **Serialización de Alta Compatibilidad:** Guardamos los pesos de Keras en archivos `.weights.h5` e instanciamos la arquitectura en memoria, garantizando carga instantánea sin errores de deserialización entre versiones de Python/TensorFlow.
- **Frontend Interactivo (Streamlit):** Panel web con estado reactivo (`st.session_state`) que ofrece inferencia en tiempo real de las 3 tareas, 4 perfiles predefinidos de prueba, gráficos de probabilidades y fallback local automático si la API no está disponible.
- **Calidad de Código:** Suite completa de **17 pruebas automatizadas (`pytest tests/`) con 100% de éxito**.

---

## Bloque 7: Ética en IA, Gobernanza y Evolución Futura

### ¿Qué consideraciones éticas se tuvieron en cuenta y cómo evolucionaría este proyecto?
**Respuesta:**  
- **Auditoría de Sesgos y Privacidad:** El modelo excluye atributos protegidos sensibles. Las variables utilizadas son puramente conductuales e interactiva del entorno de juego. No se almacena información de identificación personal (PII).
- **Hoja de Ruta Futura (Siguientes Pasos):**
  1. **Sistema Recomendador de Compras IAP:** Desarrollar un modelo de filtrado colaborativo/neuronal para sugerir compras in-game personalizadas según el clúster comercial del usuario.
  2. **Dificultad Adaptativa con Reinforcement Learning (RL):** Utilizar RL para ajustar la dificultad del juego (*GameDifficulty*) en tiempo real y evitar la frustración de jugadores en riesgo de Churn.
  3. **MLOps e Infraestructura:** Empaquetar el servicio en contenedores **Docker** y desplegarlo en un cluster Kubernetes con seguimiento de experimentos en **MLflow** y re-entrenamiento automatizado con datos de producción.
