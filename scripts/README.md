# Módulo de Scripts de Automatización - PredictivePlayer

Este directorio contiene scripts de automatización para simplificar la instalación, entrenamiento, pruebas y despliegue del proyecto **PredictivePlayer**.

Cada tarea cuenta con su correspondiente versión para **Windows** (archivos `.ps1` para PowerShell) y **Linux / macOS** (archivos `.sh` para Bash).

---

## Catálogo de Scripts y Uso

### 1. Instalación de Dependencias

Instala todas las librerías necesarias especificadas en `requirements.txt`.

- **Windows (PowerShell)**:
  ```powershell
  .\scripts\install_dependencies.ps1
  ```
- **Linux / macOS (Bash)**:
  ```bash
  chmod +x scripts/*.sh
  ./scripts/install_dependencies.sh
  ```

---

### 2. Entrenamiento de Modelos

Ejecuta el pipeline completo de entrenamiento, evaluación y serialización de modelos Keras Deep Learning y Machine Learning.

- **Windows (PowerShell)**:
  ```powershell
  .\scripts\train_models.ps1
  ```
- **Linux / macOS (Bash)**:
  ```bash
  ./scripts/train_models.sh
  ```

---

### 3. Iniciar Backend API REST (FastAPI)

Despliega el microservicio FastAPI en `http://127.0.0.1:8000`.

- **Windows (PowerShell)**:
  ```powershell
  .\scripts\run_api.ps1
  ```
- **Linux / macOS (Bash)**:
  ```bash
  ./scripts/run_api.sh
  ```

---

### 4. Iniciar Frontend Web (Streamlit)

Lanza la interfaz gráfica interactiva en `http://localhost:8501`.

- **Windows (PowerShell)**:
  ```powershell
  .\scripts\run_frontend.ps1
  ```
- **Linux / macOS (Bash)**:
  ```bash
  ./scripts/run_frontend.sh
  ```

---

### 5. Ejecutar Suite de Pruebas Automatizadas

Ejecuta las 17 pruebas unitarias e integrales con `pytest`.

- **Windows (PowerShell)**:
  ```powershell
  .\scripts\run_tests.ps1
  ```
- **Linux / macOS (Bash)**:
  ```bash
  ./scripts/run_tests.sh
  ```

---

### 6. Ejecución Integral Completa (`run_all`)

Ejecuta secuencialmente la validación de pruebas, levanta el backend API REST en segundo plano e inicia la aplicación web interactiva.

- **Windows (PowerShell)**:
  ```powershell
  .\scripts\run_all.ps1
  ```
- **Linux / macOS (Bash)**:
  ```bash
  ./scripts/run_all.sh
  ```
