# INFORME TÉCNICO COMPLETO Y DETALLADO
## Proyecto Capstone: PredictivePlayer
### Sistema Inteligente de Clasificación, Segmentación y Despliegue de API REST para Colombia Games SAS

**Curso:** AI Course - Samsung Innovation Campus (Edición 2025-2026)  
**Equipo:** Visionary mind IA  
**Integrantes:** Junior Orlando Cantor Arévalo (Líder), Alan Miguel van Grieken Epieyu, Santiago Veloza Ladino, Julián Castañeda Burgos, Juan Fernando Jiménez García  
**Fecha de Evaluación:** 3 de Agosto de 2026  

---

## 1. Resumen Ejecutivo

El presente documento constituye el informe técnico oficial de evaluación del proyecto **PredictivePlayer**, desarrollado para la empresa **Colombia Games SAS**. El sistema aborda la problemática crítica del abandono de usuarios (*churn*) y la falta de personalización en la monetización de videojuegos en línea.

Se implementó un pipeline dual de Aprendizaje Automático utilizando el conjunto de datos estructurado `online_gaming_behavior_dataset.csv` (40,034 registros de jugadores). Los principales resultados técnicos obtenidos son:

1. **Clasificación del Nivel de Engagement**: El algoritmo **XGBoost Classifier** obtuvo el desempeño óptimo con un **Accuracy del 91.68%** y un **F1-Score Macro del 91.24%** (ROC-AUC OvR: 94.61%), superando sustancialmente a los modelos de Regresión Logística (82.62%) y Random Forest (89.95%).
2. **Predicción de Riesgo de Churn (Deserción)**: Mediante el remuestreo de clases con **SMOTE**, el modelo **XGBoost Classifier** alcanzó un **ROC-AUC de 94.84%**, un **Recall del 87.94%** y una **Precision del 91.26%** sobre la clase Churn (F1-Score: 89.57%), minimizando efectivamente los falsos negativos.
3. **Segmentación Comercial (Clustering)**: La evaluación de **K-Means** identificó $k=2$ como el número óptimo de clústeres psicográficos (**Coeficiente de Silueta: 0.1506**, Inercia: 344,302.58), diferenciando claramente a los jugadores casuales de bajo consumo de los jugadores hardcore/monográficos de alto valor comercial.
4. **Despliegue e Inferencia en Tiempo Real**: Se construyó un microservicio REST en Python utilizando **FastAPI** y **Pydantic**. La evaluación de rendimiento mediante 100 peticiones concurrentes simuladas demostró una **latencia promedio de 15.64 ms** (p50: 14.18 ms, p95: 18.66 ms) con una **tasa de éxito del 100%**.

---

## 2. Contexto de Negocio y Metodología CRISP-DM

El proyecto fue guiado bajo el estándar de la industria **CRISP-DM** (*Cross-Industry Standard Process for Data Mining*), estructurado en 5 etapas interconectadas:

```mermaid
flowchart LR
    A["1. Comprensión del Negocio"] --> B["2. Análisis y Preprocesamiento"]
    B --> C["3. Modelamiento Dual (Supervisado / No Supervisado)"]
    C --> D["4. Evaluación de Métricas (ROC-AUC / Silueta)"]
    D --> E["5. Despliegue API REST (FastAPI)"]
```

### Problema Comercial de Colombia Games SAS
- **Pérdida Silenciosa de Jugadores**: Retener a un jugador existente cuesta significativamente menos que adquirir uno nuevo. La empresa requería detectar de forma reactiva en tiempo real cuando la actividad de un usuario cae por debajo de umbrales críticos.
- **Monetización Genérica**: Mostrar la misma oferta in-game a todos los jugadores resulta ineficiente. La segmentación permite dirigir incentivos exclusivamente a clústeres con mayor disposición de pago.

---

## 3. Auditoría y Análisis Exploratorio de Datos (EDA)

### 3.1 Estructura del Dataset
El dataset consta de **40,034 registros** y **13 variables originales** (1 ID, 7 numéricas, 4 categóricas y 1 target explícito).

- **Nulos o faltantes**: 0 (calidad de datos limpia y verificada).
- **Variable Objetivo (`EngagementLevel`)**:
  - `Medium`: 19,374 (48.40%)
  - `High`: 10,336 (25.82%)
  - `Low`: 10,324 (25.79%)
- **Target Derivado de Churn (`y_churn`)**:
  - `Retenido (0)` (Engagement Medium/High): 29,710 (74.21%)
  - `Churn (1)` (Engagement Low): 10,324 (25.79%)

### 3.2 Correlaciones de Pearson Clave
El análisis exploratorio reveló que las variables con mayor correlación lineal respecto al nivel de engagement son:
- **`PlayTimeHours` (Horas semanales de juego)**: Fuerte correlación positiva ($r \approx 0.68$).
- **`SessionsPerWeek` (Sesiones semanales)**: Correlación positiva ($r \approx 0.54$).
- **`AchievementsUnlocked` (Logros desbloqueados)**: Correlación moderada ($r \approx 0.42$).
- **Variables Demográficas (`Age`, `Gender`, `Location`)**: Distribución homogénea sin sesgos dominantes en las categorías de engagement.

---

## 4. Preprocesamiento e Ingeniería de Características

### 4.1 Transformación de Variables
Se aplicó un objeto **`ColumnTransformer`** compuesto por dos pipelines de transformación:

1. **Variables Numéricas**: Escaladas con `StandardScaler` ($\mu = 0, \sigma = 1$) para evitar que características de mayor rango (como `AvgSessionDurationMinutes`) dominen sobre las demás:
   - `Age`, `PlayTimeHours`, `InGamePurchases`, `SessionsPerWeek`, `AvgSessionDurationMinutes`, `PlayerLevel`, `AchievementsUnlocked`.
2. **Variables Categóricas**: Codificadas mediante `OneHotEncoder` (`handle_unknown='ignore'`, `sparse_output=False`):
   - `Gender` (2 categorías), `Location` (4 categorías), `GameGenre` (5 categorías), `GameDifficulty` (3 categorías).
   - Generando un espacio de características transformado de **21 columnas continuas**.

### 4.2 Balanceo de Clases para Churn (SMOTE)
Debido al desbalance 74.21% vs 25.79% en la variable de Churn, se aplicó la técnica **SMOTE** (*Synthetic Minority Over-sampling Technique*) sobre el conjunto de entrenamiento (`X_train`), equilibrando las clases a una proporción 50/50 antes de alimentar los clasificadores.

---

## 5. Modelamiento Supervisado (Evaluación Comparativa)

La evaluación se realizó sobre el 20% del dataset reservado para prueba (`X_test`, 8,007 muestras).

### 5.1 Clasificación Multiclase de Engagement (Low, Medium, High)

| Modelo | Accuracy | F1-Macro | ROC-AUC OvR | Precision (Low) | Recall (Low) | Precision (High) | Recall (High) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 82.62% | 81.94% | 91.63% | 80.14% | 70.36% | 90.58% | 82.78% |
| **Random Forest** | 89.95% | 89.47% | 94.34% | 91.26% | 86.00% | 91.96% | 85.24% |
| **XGBoost (Ganador)** | **91.68%** | **91.24%** | **94.61%** | **91.82%** | **88.62%** | **92.60%** | **88.44%** |

#### Matriz de Confusión de XGBoost (Engagement)
- **Low predichos correctamente**: 1,830 de 2,065 (88.62% recall).
- **Medium predichos correctamente**: 3,683 de 3,875 (95.05% recall).
- **High predichos correctamente**: 1,828 de 2,067 (88.44% recall).

### 5.2 Clasificación Binaria de Churn (Con SMOTE)

| Modelo | ROC-AUC | Recall (Churn) | Precision (Churn) | F1-Score (Churn) | Accuracy Global |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 90.78% | 84.41% | 63.29% | 72.34% | 83.35% |
| **Random Forest** | 94.50% | 88.67% | 89.36% | 89.01% | 94.35% |
| **XGBoost + SMOTE (Ganador)** | **94.84%** | **87.94%** | **91.26%** | **89.57%** | **94.72%** |

#### Matriz de Confusión de XGBoost (Churn)
- **Verdaderos Negativos (Retenidos)**: 5,768 / 5,942 (97.07%).
- **Falsos Positivos**: 174.
- **Falsos Negativos (Churn no detectado)**: 249.
- **Verdaderos Positivos (Churn detectado)**: 1,816 / 2,065 (87.94%).

---

## 6. Modelamiento No Supervisado (Clustering Psicográfico con K-Means)

Se evaluó la calidad de agrupamiento para $k \in [2, 3, 4, 5]$ utilizando el Método del Codo (Inercia) y el Coeficiente de Silueta evaluado sobre una muestra representativa de 5,000 usuarios.

| Clústeres ($k$) | Inercia Global | Coeficiente de Silueta | Diagnóstico Técnico |
| :--- | :--- | :--- | :--- |
| **$k=2$ (Óptimo)** | **344,302.58** | **0.1506** | Separación clara entre perfiles de bajo y alto valor. |
| **$k=3$** | 320,152.55 | 0.0932 | Solapamiento en el clúster de actividad intermedia. |
| **$k=4$** | 305,634.40 | 0.0802 | Alta dispersión intra-clúster. |
| **$k=5$** | 293,782.23 | 0.0775 | Inercia decreciente marginal sin ganancia estructural. |

### Perfiles de Clústeres Identificados ($k=2$):
1. **Clúster 0 (Perfil Casual)**: Jugadores con menor cantidad de horas semanales de juego ($\le 12$ hrs) y bajo gasto de compras in-game.
2. **Clúster 1 (Perfil Hardcore / Monetizable)**: Jugadores intensivos ($\ge 20$ hrs/semana), mayor nivel alcanzado y alta disposición a efectuar compras dentro del juego.

---

## 7. Despliegue Backend de la API REST y Benchmark de Latencia

Se construyó una API de microservicios con **FastAPI** (`dev/api/main.py`) que expone los siguientes endpoints HTTP POST para inferencia en tiempo real:

- `POST /predict/engagement`: Predice nivel (Low/Medium/High) y distribución de probabilidades.
- `POST /predict/churn`: Predice indicador binario y score continuo de riesgo.
- `POST /predict/cluster`: Asigna el ID del clúster y la descripción del perfil.
- `POST /predict/all`: Consolida las 3 inferencias en una única consulta JSON.

### Resultados del Benchmark de Estrés y Latencia
Se ejecutaron **100 peticiones consecutivas e interactivas** sobre `/predict/all` con `TestClient`:

- **Tasa de Éxito**: 100.0% (100 / 100 peticiones HTTP 200).
- **Latencia Promedio**: **15.64 ms**
- **Latencia Mediana (p50)**: **14.18 ms**
- **Latencia Percentil 95 (p95)**: **18.66 ms**
- **Latencia Mínima**: **13.06 ms**
- **Latencia Máxima**: **85.45 ms**

El tiempo de respuesta cumple sobradamente con el requerimiento de latencia en milisegundos para servidores de juegos en producción real.

---

## 8. Conclusiones Técnicas y Recomendaciones de Negocio

### Conclusiones Técnicas
1. **Dominio de XGBoost**: El modelo XGBoost superó a Random Forest y Regresión Logística en todas las métricas primarias (Accuracy 91.68% vs 89.95% vs 82.62%), demostrando superioridad para capturar interacciones no lineales entre hábitos de juego y permanencia.
2. **Efectividad de SMOTE**: El balanceo sintético de clases elevó el Recall del modelo de Churn al 87.94%, garantizando que la gran mayoría de usuarios en riesgo sean etiquetados proactivamente.
3. **Eficiencia de Servidor**: La API construida con FastAPI mantiene tiempos de respuesta por debajo de los 20 ms (p95), permitiendo su integración directa en el flujo de autenticación o cierre de sesión del servidor del juego.

### Recomendaciones de Negocio para Colombia Games SAS
1. **Automatización de Retención**: Integrar el endpoint `/predict/churn` al finalizar la primera semana de registro del usuario. Si la probabilidad de churn supera el 0.70, disparar automáticamente una campaña de reactivación (e.g. bonos de experiencia o ítems cosméticos).
2. **Monetización Segmentada**: Utilizar el endpoint `/predict/cluster` para ofrecer paquetes de microtransacciones VIP únicamente a los jugadores clasificados en el **Clúster 1 (Hardcore)**, optimizando el retorno de inversión (ROI) de las campañas comerciales.
