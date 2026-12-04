<div align="center">

# J.A.R.V.I.S. // Local Neural Core

**Asistente de voz 100% local, privado y sin conexión a la nube.**  
Activación por voz con **"Hey Jarvis"**, cerebro con **Ollama**, clonación de tu propia voz con **F5-TTS** e interfaz **3D tipo red neuronal** conectada a los archivos de tu computadora.

<br>

![Windows](https://img.shields.io/badge/Windows-10%20%2F%2011-0d1117?style=flat-square&logo=windows&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-0d1117?style=flat-square&logo=ollama&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11%2B-0d1117?style=flat-square&logo=python&logoColor=white)
![Three.js](https://img.shields.io/badge/Three.js-3D%20Neural%20UI-0d1117?style=flat-square&logo=threedotjs&logoColor=white)
![Offline](https://img.shields.io/badge/100%25-Offline-00ffa3?style=flat-square)

</div>

---

## // Qué puede hacer

- **Activación continua `"Hey Jarvis"`:** Escucha en segundo plano de forma local con `openWakeWord` sin enviar audio a internet.
- **Voz a texto local:** Transcripción en español con `faster-whisper`.
- **Cerebro en tu PC con Ollama:** Compatible con modelos locales como `dolphin3`, `gemma4`, `qwen2.5` o `llama3.1`.
- **Tu propia voz con F5-TTS (Español):** Graba 8 segundos desde el navegador o sube un `.wav` y haz que J.A.R.V.I.S. responda con tu voz en GPU (con respaldo rápido en **Piper TTS**).
- **Red Neuronal 3D Interactiva:** Visualiza las carpetas y archivos de tu computadora como nodos conectados en 3D, navega por voz (*"Entra a la carpeta..."*, *"Sube de carpeta"*) o con el mouse, previsualiza archivos y pregúntale a la IA sobre cualquiera de ellos.

---

## // Requisitos Previos

- **Sistema operativo:** Windows 10 / 11 (64-bit)
- **GPU recomendada:** NVIDIA con CUDA (8 GB VRAM recomendados para F5-TTS y Ollama)
- **Software instalado:**
  - [Ollama](https://ollama.com/download)
  - [Python 3.11+](https://www.python.org/downloads/)
  - [Node.js](https://nodejs.org/) (para `Three.js` en local)

---

## // Instalación Paso a Paso

### 1. Clonar el repositorio
```powershell
git clone https://github.com/TU_USUARIO/JARVIS.git
cd JARVIS
```

### 2. Descargar un modelo en Ollama
Inicia Ollama y descarga el modelo que prefieras (por ejemplo `dolphin3` o `qwen2.5:7b`):
```powershell
ollama serve
ollama pull dolphin3
```

### 3. Crear el entorno virtual e instalar dependencias de Python
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4. Instalar PyTorch con CUDA y F5-TTS (para clonar tu voz)
```powershell
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install f5-tts soundfile
```

### 5. Instalar Three.js para la interfaz 3D offline
```powershell
cd frontend
npm init -y
npm install three
cd ..
```

### 6. Descargar los modelos de voz y activación locales

Crea las carpetas de modelos y descarga los archivos necesarios:

```powershell
New-Item -ItemType Directory -Force -Path "models\piper", "models\f5_tts", "models\wakeword" | Out-Null

# Modelo pre-entrenado "Hey Jarvis"
.\.venv\Scripts\python.exe -c "import openwakeword; openwakeword.utils.download_models(model_names=['hey_jarvis'])"

# Voz rápida en español (Piper TTS)
curl.exe -L -o "models\piper\es_MX-ald-medium.onnx" "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/es/es_MX/ald/medium/es_MX-ald-medium.onnx"
curl.exe -L -o "models\piper\es_MX-ald-medium.onnx.json" "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/es/es_MX/ald/medium/es_MX-ald-medium.onnx.json"

# Modelo F5-TTS en español (Clonación de voz)
curl.exe -L -o "models\f5_tts\vocab.txt" "https://huggingface.co/jpgallegoar/F5-Spanish/resolve/main/vocab.txt"
curl.exe -L -o "models\f5_tts\model_1250000.safetensors" "https://huggingface.co/jpgallegoar/F5-Spanish/resolve/main/model_1250000.safetensors"
```

---

## ▸ Cómo Iniciarlo

Ejecuta el lanzador automático desde PowerShell:

```powershell
.\start_jarvis.ps1
```

Esto iniciará Ollama (si no está abierto), levantará el servidor local y abrirá automáticamente tu navegador en:

→ **`http://127.0.0.1:8000`**

---

## // Guía de Uso

### 1. Hablar con J.A.R.V.I.S.
- Di **"Hey Jarvis"** en voz alta y espera a que el indicador cambie a **Escuchando...**
- También puedes usar el botón del **micrófono** (Push-to-Talk) o escribir en la barra inferior.
- Puedes cambiar el modelo de Ollama en tiempo real desde el selector superior derecho.

### 2. Usar tu propia voz (F5-TTS)
1. Haz clic en **`CLONAR MI VOZ`** en la barra superior.
2. Presiona **`● GRABAR (8s)`** y lee una frase clara en un lugar silencioso *(o sube un archivo `.wav` de 5–10 segundos)*.
3. Haz clic en **`GUARDAR Y ACTIVAR F5-TTS`** (el texto se transcribe automáticamente si lo dejas vacío).
4. Presiona **`▶ PROBAR VOZ`** para escucharte.

### 3. Explorar tus archivos en la Red Neuronal 3D
- **Con el mouse:**
  - **Arrastrar:** rotar la red neuronal.
  - **Rueda:** hacer zoom.
  - **Clic en un nodo:** abrir el inspector lateral con vista previa del archivo y botón **Preguntar a JARVIS**.
  - **Doble clic en una carpeta:** entrar y mostrar solo el contenido de esa carpeta.
- **Por voz o texto:**
  - *"Entra a la carpeta JARVIS"* / *"Abre Documentos"* / *"Muéstrame Descargas"*
  - *"Sube de carpeta"* / *"Regresa"*
  - *"Abre el archivo start_jarvis"*
