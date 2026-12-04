# Plan de Implementación: JARVIS Local (Ollama + "Hey Jarvis" + Interfaz Red Neuronal)

**Carpeta del proyecto:** `C:\ruta\a\JARVIS`  
**Objetivo:** Asistente de voz 100% local y offline inspirado en *"I Built JARVIS to Work Completely Offline"*, activado por voz con **"Hey Jarvis"**, impulsado por **Ollama** y con una interfaz web tipo **red neuronal 3D interactiva** que reacciona al estado y al volumen de voz.

---

## 1. Diagnóstico de tu Equipo Actual

Al revisar tu sistema se detectó lo siguiente:
- **GPU:** `NVIDIA GeForce RTX 4060 Laptop GPU` (**8 GB VRAM**) — ideal para correr LLMs de 7B–8B parámetros y Whisper en GPU con baja latencia.
- **Ollama:** Instalado (`0.40.16`), actualmente detenido (se inicia con `ollama serve` o abriendo la app de Ollama).
- **Node.js:** Instalado (`v24.19.0`) — listo para el frontend 3D con Vite/Three.js.
- **Python:** Instalado (`3.14.6`). *Nota:* varias librerías de audio e IA (`openwakeword`, `onnxruntime`, `faster-whisper`, `pyaudio`) suelen publicar wheels precompilados primero para **Python 3.11 o 3.12**; se recomienda crear el entorno virtual del proyecto con Python 3.11/3.12 si alguna librería falla en 3.14.
- **FFmpeg:** No detectado en el `PATH` (necesario para decodificación/conversión de audio en algunos pipelines).

---

## 2. Arquitectura y Herramientas a Usar

```text
[Micrófono]
   │
   ▼ (chunks 16kHz / 80ms)
[openWakeWord: modelo pre-entrenado "hey_jarvis"]  ──► Detecta "Hey Jarvis"
   │
   ▼
[VAD (Silero VAD) + faster-whisper (GPU CUDA)]     ──► Audio a Texto (STT)
   │
   ▼
[Backend FastAPI + WebSockets] ◄────────────────────► [Frontend Red Neuronal 3D]
   │                                                    (Three.js + WebGL + Audio Analyser)
   ▼
[Ollama API local (http://127.0.0.1:11434)]        ──► Cerebro LLM + Tool Calling
   │
   ▼
[Piper TTS (ONNX local, voz es_MX / es_ES)]        ──► Texto a Voz + Amplitud en tiempo real
   │
   ▼
[Altavoces]
```

### Stack seleccionado
| Capa | Herramienta | Por qué usarla |
| :--- | :--- | :--- |
| **Wake Word** | `openWakeWord` (`hey_jarvis`) | Modelo pre-entrenado listo para usar, ligero, 100% offline en ONNX. |
| **Detección de silencio (VAD)** | `silero-vad` (o `webrtcvad`) | Detecta automáticamente cuándo terminaste de hablar tras decir "Hey Jarvis". |
| **Voz a Texto (STT)** | `faster-whisper` (`small` o `medium` en CUDA) | Hasta 4x más rápido que Whisper original en tu RTX 4060; excelente en español e inglés. |
| **Cerebro (LLM)** | **Ollama** (`qwen2.5:7b` o `llama3.1:8b`) | Cabe cómodo en tus 8 GB de VRAM, soporta *streaming* y *tool calling* local. |
| **Texto a Voz (TTS)** | **Piper TTS** (`rhasspy/piper`) | Voz neuronal ultra rápida en CPU/ONNX, con voces en español mexicano y castellano. |
| **Backend / Orquestador** | **Python + FastAPI + WebSockets** | Coordina el ciclo de audio y envía eventos en tiempo real (`idle`, `listening`, `thinking`, `speaking`, nivel de audio) a la UI. |
| **Interfaz Red Neuronal** | **HTML/JS + Three.js (WebGL) + Bloom** | Esfera/red de nodos y sinapsis 3D que pulsa al escuchar tu voz, acelera al pensar y modula ondas al hablar. |

---

## 3. Qué Debes Instalar Localmente (Todo dentro de `JARVIS`)

> **Nota:** Esta lista es de referencia; **no se ha instalado nada todavía**.

### A. Dependencias del sistema (una sola vez en Windows)
1. **FFmpeg** (si se requiere para formatos de audio):
   ```powershell
   winget install Gyan.FFmpeg
   ```
2. **Python 3.11 o 3.12** (recomendado si `openwakeword`/`onnxruntime` no tienen wheel para Python 3.14):
   ```powershell
   winget install Python.Python.3.11
   ```
3. **Iniciar Ollama** y descargar el modelo LLM (ej. `qwen2.5:7b` para español + herramientas):
   ```powershell
   ollama serve
   ollama pull qwen2.5:7b
   ```

### B. Entorno Python dentro de `C:\ruta\a\JARVIS`
```powershell
cd C:\ruta\a\JARVIS
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install fastapi uvicorn websockets httpx numpy sounddevice openwakeword onnxruntime faster-whisper piper-tts
```
*(Si `faster-whisper` usa tu RTX 4060 con CUDA, instalar también `torch` con soporte CUDA o `ctranslate2` compatible).*

### C. Modelos locales a guardar en `JARVIS\models\`
1. **Wake Word (`hey_jarvis`):** Se descarga automático con `openwakeword.utils.download_models(models=["hey_jarvis"])`.
2. **Voz Piper TTS en español (México):**
   - `es_MX-ald-medium.onnx`
   - `es_MX-ald-medium.onnx.json`
3. **Whisper (`small` o `medium`):** Se descarga local la primera vez que `faster-whisper` lo carga en caché.

### D. Frontend (opcional con Vite o estático servido por FastAPI)
```powershell
cd C:\ruta\a\JARVIS\frontend
npm create vite@latest . -- --template vanilla
npm install three
```

---

## 4. Repositorios e IAs Pre-entrenadas Verificadas

### A. Modelos pre-entrenados para activación `"Hey Jarvis"`
- **`dscripka/openWakeWord`** — [GitHub](https://github.com/dscripka/openWakeWord) · [Doc `hey_jarvis`](https://github.com/dscripka/openWakeWord/blob/main/docs/models/hey_jarvis.md)
  - Incluye el modelo **`hey_jarvis`** pre-entrenado con ~200,000 clips sintéticos + ruido ambiental, listo para inferencia en ONNX/TFLite a 16 kHz.
- **Mirrors ONNX en Hugging Face:**
  - [`Soulcreek2/speechkit-wakeword-models`](https://huggingface.co/Soulcreek2/speechkit-wakeword-models/blob/main/hey_jarvis.onnx) (`hey_jarvis.onnx`)
  - [`WCPDR-AI/voice-models`](https://huggingface.co/WCPDR-AI/voice-models)
  - Demo oficial: [`davidscripka/openWakeWord`](https://huggingface.co/spaces/davidscripka/openWakeWord)

### B. Repositorios de referencia JARVIS Local (Ollama + Whisper + Piper + UI)
- **`tabitha-dev/jarvis-local-ai`** — [GitHub](https://github.com/tabitha-dev/jarvis-local-ai)
  - Enfocada específicamente en **Windows**, usa Python + Ollama + Whisper + Piper y trae un **HUD animado**.
- **`Ambidiosidad/jarvis`** — [GitHub](https://github.com/Ambidiosidad/jarvis)
  - Pipeline offline completo con Ollama (`gemma`, `qwen`), Whisper, Piper, memoria vectorial con Qdrant y **Web UI**.
- **`Couvbat/Jarvis`** — [GitHub](https://github.com/Couvbat/Jarvis)
  - Asistente local en Python con `faster-whisper`, Ollama, Piper TTS y `openWakeWord` con automatización del sistema.
- **`jasin-jesin/jarvis-offline-assistant`** — [GitHub](https://github.com/jasin-jesin/jarvis-offline-assistant)
  - Pipeline offline usando `openWakeWord` + Whisper + Llama (Ollama) + Piper TTS.

### C. Modelos TTS locales (Piper Voices)
- **Motor:** [`rhasspy/piper`](https://github.com/rhasspy/piper)
- **Catálogo oficial en Hugging Face:** [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices)
- **Voces en español recomendadas:**
  - `es_MX-ald-medium` (Español México, calidad media)
  - `es_MX-claude-high` (Español México, calidad alta)
  - `es_ES-davefx-medium` / `es_ES-sharvard-medium` (Español España)

### D. Modelos LLM recomendados en Ollama para RTX 4060 (8 GB VRAM)
- **`qwen2.5:7b`**: Muy buen español, rápido en 8 GB VRAM y sólido para *tool calling* (abrir apps, consultar hora/sistema, ejecutar scripts).
- **`llama3.1:8b`**: Excelente conversación general y soporte nativo de herramientas.
- **`gemma2:9b`** (cuantización Q4): Muy buena fluidez conversacional si no necesitas *tool calling* estricto.

---

## 5. Estructura de Carpetas Propuesta

```text
C:\ruta\a\JARVIS\
├── PLAN_DE_IMPLEMENTACION.md
├── .venv\                      # Entorno virtual Python
├── backend\
│   ├── main.py                 # Servidor FastAPI + WebSocket (/ws) + bucle principal
│   ├── wake_word.py            # Captura de micrófono + openWakeWord ("hey_jarvis")
│   ├── stt.py                  # faster-whisper en GPU + Silero VAD
│   ├── llm.py                  # Cliente Ollama (streaming + system prompt estilo JARVIS)
│   ├── tts.py                  # Piper TTS + cálculo de amplitud de audio para la UI
│   └── tools.py                # Acciones locales (abrir apps, clima, sistema, memoria)
├── models\
│   ├── wakeword\               # hey_jarvis.onnx
│   └── piper\                  # es_MX-ald-medium.onnx y .onnx.json
└── frontend\
    ├── index.html
    ├── main.js                 # Red neuronal 3D (Three.js + UnrealBloomPass + WebSocket)
    └── style.css               # Estilo HUD oscuro / cian-azul neón
```

---

## 6. Fases de Implementación

### Fase 1: Preparación del entorno y verificación de modelos
- Instalar/verificar Python 3.11 (o probar compatibilidad en 3.14), crear `.venv` en `JARVIS`.
- Levantar Ollama (`ollama serve`) y descargar `qwen2.5:7b`.
- Descargar el modelo `hey_jarvis` de `openWakeWord` y la voz `es_MX-ald-medium` de Piper.
- **Criterio de éxito:** Poder hacer una petición local a `http://127.0.0.1:11434/api/chat` y generar un `.wav` de prueba con Piper.

### Fase 2: Detección continua `"Hey Jarvis"` + STT
- Implementar `wake_word.py` leyendo audio del micrófono en bloques de `1280` samples (`80ms` a `16kHz`) con `sounddevice`.
- Al superar el umbral de confianza (ej. `0.5`–`0.6`), emitir sonido breve de confirmación y activar grabación hasta detectar silencio (VAD).
- Transcribir el audio grabado con `faster-whisper` (`small` en `cuda`, `float16`).
- **Criterio de éxito:** Decir *"Hey Jarvis, ¿qué hora es?"* y ver la transcripción exacta en consola en `< 1s`.

### Fase 3: Cerebro Ollama + Voz Piper (Loop completo en consola)
- Conectar la transcripción al endpoint `/api/chat` de Ollama en modo *streaming* con un `system prompt` conciso estilo JARVIS (respuestas cortas y naturales para voz).
- Enviar cada oración generada a Piper TTS y reproducirla mientras llega el resto de la respuesta (baja latencia).
- Agregar herramientas locales básicas en `tools.py` (hora/fecha, uso de CPU/RAM/GPU, abrir programas/URLs).
- **Criterio de éxito:** Conversación fluida por voz de principio a fin sin tocar el teclado.

### Fase 4: Interfaz Visual Tipo Red Neuronal 3D (Inspirada en el video)
- Crear el frontend con **Three.js**:
  - Núcleo de partículas + grafo de nodos conectados por líneas sinápticas (`BufferGeometry` + `LineSegments`) con efecto *glow* (`UnrealBloomPass` en paleta cian/azul eléctrico sobre fondo `#050811`).
  - **4 estados visuales sincronizados vía WebSocket:**
    1. `idle` (esperando "Hey Jarvis"): rotación lenta, pulsos suaves.
    2. `listening` (grabando tu voz): nodos expandiéndose y reaccionando a la amplitud del micrófono.
    3. `thinking` (Ollama procesando): impulsos rápidos viajando por las conexiones neuronales.
    4. `speaking` (Piper hablando): ondas y brillo modulados al ritmo del audio de salida.
  - Panel HUD discreto con la transcripción en vivo, respuesta actual y selector de modelo de Ollama.
- **Criterio de éxito:** Abrir `http://127.0.0.1:8000`, decir *"Hey Jarvis"* y ver la red neuronal cobrar vida y responder con voz.

### Fase 5: Pulido y Arranque Automático
- Crear un script `start_jarvis.ps1` en `JARVIS\` que verifique que Ollama esté corriendo, lance FastAPI y abra la UI en el navegador (modo app/kiosco opcional).
- Ajustar sensibilidad del wake word para evitar falsos positivos y configurar historial de conversación corto en memoria.
