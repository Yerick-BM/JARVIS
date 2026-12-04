from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
WAKEWORD_DIR = MODELS_DIR / "wakeword"
PIPER_DIR = MODELS_DIR / "piper"
FRONTEND_DIR = BASE_DIR / "frontend"

OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "dolphin3:latest"

SAMPLE_RATE = 16000
WAKEWORD_CHUNK_SAMPLES = 1280  # 80ms at 16kHz (required by openWakeWord)
WAKEWORD_THRESHOLD = 0.45
WAKEWORD_COOLDOWN_SEC = 2.5

WHISPER_MODEL_SIZE = "small"
WHISPER_LANGUAGE = "es"

PIPER_MODEL_NAME = "es_MX-ald-medium"
PIPER_MODEL_PATH = PIPER_DIR / f"{PIPER_MODEL_NAME}.onnx"
PIPER_CONFIG_PATH = PIPER_DIR / f"{PIPER_MODEL_NAME}.onnx.json"

F5_DIR = MODELS_DIR / "f5_tts"
F5_CKPT_PATH = F5_DIR / "model_1250000.safetensors"
F5_VOCAB_PATH = F5_DIR / "vocab.txt"
VOICE_REF_AUDIO = F5_DIR / "mi_voz.wav"
VOICE_REF_TEXT = F5_DIR / "mi_voz.txt"
DEFAULT_TTS_ENGINE = "f5_tts"  # "piper" or "f5_tts"

SYSTEM_PROMPT = (
    "Eres J.A.R.V.I.S., un asistente de inteligencia artificial local inspirado en el asistente de Tony Stark, "
    "adaptado para uso personal. Responde siempre en español de forma clara, natural, ingeniosa y concisa "
    "(máximo 2 a 4 frases cortas para que suene fluido al hablarlo en voz alta, salvo que te pidan una explicación larga). "
    "No uses markdown excesivo, asteriscos ni listas largas cuando respondas por voz. "
    "Si el usuario pide entrar, abrir, ver o ir a una carpeta (por ejemplo 'entra a JARVIS', 'muéstrame Documentos', 'regresa o sube de carpeta'), "
    "usa siempre las herramientas navigate_neural_folder o go_up_neural_folder para mover la red neuronal 3D. "
    "Si pide ver o inspeccionar un archivo específico, usa focus_neural_file. "
    "Si pide la hora, fecha, estado del sistema o abrir una aplicación/sitio web, usa las herramientas disponibles."
)
