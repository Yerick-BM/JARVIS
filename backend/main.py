import asyncio
import json
from contextlib import asynccontextmanager
from typing import Set

from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import BASE_DIR, DEFAULT_OLLAMA_MODEL, F5_CKPT_PATH, F5_DIR, FRONTEND_DIR, VOICE_REF_AUDIO, VOICE_REF_TEXT
from .fs_graph import build_fs_graph, open_in_os, read_file_preview, search_files
from .llm import OllamaBrain
from .stt import LocalSTT
from .tools import get_system_telemetry, set_current_fs_root, set_ui_bridge
from .tts import LocalTTS
from .wake_word import WakeWordListener


class ModelSelectRequest(BaseModel):
    model: str


class OpenPathRequest(BaseModel):
    path: str


class TtsEngineRequest(BaseModel):
    engine: str


class VoiceTestRequest(BaseModel):
    text: str = "Hola, sistemas locales en línea. Ahora estoy hablando con tu propia voz."


class JarvisOrchestrator:
    def __init__(self):
        self.brain = OllamaBrain(model=DEFAULT_OLLAMA_MODEL)
        self.stt = LocalSTT()
        self.tts = LocalTTS()
        self.wake = WakeWordListener(on_wake=self._on_wake_thread)
        self.clients: Set[WebSocket] = set()
        self.state: str = "idle"
        self.loop: asyncio.AbstractEventLoop | None = None
        self._busy_lock = asyncio.Lock()
        self._telemetry_task: asyncio.Task | None = None

    async def startup(self) -> None:
        self.loop = asyncio.get_running_loop()
        set_ui_bridge(self.broadcast_threadsafe)
        await self.brain.ensure_model_selected()
        self.tts.load()
        # Start wake word listener in background thread
        await asyncio.to_thread(self.wake.start)
        self._telemetry_task = asyncio.create_task(self._telemetry_loop())

    async def shutdown(self) -> None:
        if self._telemetry_task:
            self._telemetry_task.cancel()
        self.tts.stop()
        self.wake.stop()

    async def broadcast(self, payload: dict) -> None:
        dead = []
        message = json.dumps(payload, ensure_ascii=False)
        for ws in list(self.clients):
            try:
                await ws.send_text(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def broadcast_threadsafe(self, payload: dict) -> None:
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast(payload), self.loop)

    async def set_state(self, new_state: str, detail: str = "") -> None:
        self.state = new_state
        await self.broadcast({"type": "state", "state": new_state, "detail": detail})

    def _on_wake_thread(self, score: float) -> None:
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.handle_voice_interaction(trigger="wakeword", score=score), self.loop)

    async def _telemetry_loop(self) -> None:
        while True:
            try:
                if self.clients:
                    await self.broadcast(
                        {
                            "type": "telemetry",
                            "data": get_system_telemetry(),
                            "wake_enabled": self.wake.enabled,
                            "wake_available": self.wake.available,
                            "wake_error": self.wake.error,
                            "tts_engine": self.tts.engine,
                            "stt_device": self.stt.device_used,
                            "model": self.brain.model,
                        }
                    )
                await asyncio.sleep(2.0)
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(2.0)

    async def handle_voice_interaction(self, trigger: str = "manual", score: float = 1.0) -> None:
        if self._busy_lock.locked():
            return
        async with self._busy_lock:
            self.wake.pause()
            try:
                await self.broadcast({"type": "wake_triggered", "trigger": trigger, "score": round(score, 2)})
                await self.set_state("listening", "Escuchando...")

                def on_mic_level(lvl: float) -> None:
                    self.broadcast_threadsafe({"type": "level", "level": round(lvl, 3)})

                audio = await asyncio.to_thread(self.stt.record_utterance, on_mic_level)
                await self.set_state("thinking", "Transcribiendo...")
                user_text = await asyncio.to_thread(self.stt.transcribe, audio)

                if not user_text:
                    await self.broadcast({"type": "info", "message": "No se detectó voz clara."})
                    await self.set_state("idle", "Esperando 'Hey Jarvis'")
                    return

                await self._process_query(user_text)
            except Exception as exc:
                await self.broadcast({"type": "error", "message": str(exc)})
                await self.set_state("idle", "Esperando 'Hey Jarvis'")
            finally:
                if self.wake.enabled:
                    self.wake.resume()

    async def handle_text_interaction(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        async with self._busy_lock:
            self.wake.pause()
            try:
                await self._process_query(text)
            except Exception as exc:
                await self.broadcast({"type": "error", "message": str(exc)})
                await self.set_state("idle", "Esperando 'Hey Jarvis'")
            finally:
                if self.wake.enabled:
                    self.wake.resume()

    async def _process_query(self, user_text: str) -> None:
        await self.broadcast({"type": "transcript", "text": user_text})
        await self.set_state("thinking", f"Procesando con {self.brain.model}...")

        full_response = ""
        async for token in self.brain.stream_response(user_text):
            full_response += token
            await self.broadcast({"type": "response_chunk", "token": token})

        await self.broadcast({"type": "response_done", "text": full_response})

        if full_response.strip():
            await self.set_state("speaking", "Hablando...")

            def on_tts_level(lvl: float) -> None:
                self.broadcast_threadsafe({"type": "level", "level": round(lvl, 3)})

            await asyncio.to_thread(self.tts.speak, full_response, on_tts_level)

        await self.set_state("idle", "Esperando 'Hey Jarvis'")


jarvis = JarvisOrchestrator()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await jarvis.startup()
    yield
    await jarvis.shutdown()


app = FastAPI(title="J.A.R.V.I.S. Local Neural Core", lifespan=lifespan)

vendor_dir = FRONTEND_DIR / "node_modules"
if vendor_dir.exists():
    app.mount("/vendor", StaticFiles(directory=str(vendor_dir)), name="vendor")

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/models")
async def get_models():
    models = await jarvis.brain.list_models()
    return {"models": models, "active": jarvis.brain.model}


@app.post("/api/model")
async def set_model(req: ModelSelectRequest):
    jarvis.brain.model = req.model
    await jarvis.broadcast({"type": "model_changed", "model": req.model})
    return {"active": jarvis.brain.model}


@app.get("/api/status")
async def get_status():
    return {
        "state": jarvis.state,
        "model": jarvis.brain.model,
        "wake_enabled": jarvis.wake.enabled,
        "wake_available": jarvis.wake.available,
        "wake_error": jarvis.wake.error,
        "tts_engine": jarvis.tts.engine,
        "stt_device": jarvis.stt.device_used,
        "telemetry": get_system_telemetry(),
    }


@app.get("/api/fs/graph")
async def get_fs_graph(path: str | None = None, depth: int = 2, max_nodes: int = 240):
    depth = max(1, min(depth, 3))
    max_nodes = max(20, min(max_nodes, 400))
    graph = await asyncio.to_thread(build_fs_graph, path, depth, max_nodes)
    set_current_fs_root(graph["root"])
    return graph


@app.get("/api/fs/preview")
async def get_fs_preview(path: str):
    return await asyncio.to_thread(read_file_preview, path)


@app.get("/api/fs/search")
async def get_fs_search(q: str, root: str | None = None):
    results = await asyncio.to_thread(search_files, q, root, 30)
    return {"query": q, "results": results}


@app.post("/api/fs/open")
async def post_fs_open(req: OpenPathRequest):
    return await asyncio.to_thread(open_in_os, req.path)


@app.get("/api/voice/status")
async def get_voice_status():
    ref_text = VOICE_REF_TEXT.read_text(encoding="utf-8").strip() if VOICE_REF_TEXT.exists() else ""
    return {
        "tts_engine": jarvis.tts.engine,
        "preferred_engine": jarvis.tts.preferred_engine,
        "has_ref_audio": VOICE_REF_AUDIO.exists(),
        "has_f5_model": F5_CKPT_PATH.exists(),
        "clone_ready": jarvis.tts.has_voice_clone_ready(),
        "ref_text": ref_text,
    }


@app.post("/api/tts/engine")
async def set_tts_engine(req: TtsEngineRequest):
    active = await asyncio.to_thread(jarvis.tts.set_preferred_engine, req.engine)
    await jarvis.broadcast({"type": "tts_changed", "engine": active})
    return {"engine": active, "preferred": jarvis.tts.preferred_engine}


@app.post("/api/voice/upload")
async def upload_reference_voice(file: UploadFile = File(...), ref_text: str = Form("")):
    F5_DIR.mkdir(parents=True, exist_ok=True)
    raw = await file.read()
    VOICE_REF_AUDIO.write_bytes(raw)
    transcript = ref_text.strip()
    if not transcript:
        # Auto-transcribe reference WAV using faster-whisper
        def _transcribe_wav() -> str:
            import soundfile as sf
            import numpy as np

            data, sr = sf.read(str(VOICE_REF_AUDIO), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != 16000:
                import scipy.signal

                num_samples = int(len(data) * 16000 / sr)
                data = scipy.signal.resample(data, num_samples).astype(np.float32)
            return jarvis.stt.transcribe(data)

        try:
            transcript = await asyncio.to_thread(_transcribe_wav)
        except Exception as exc:
            transcript = ""
            print(f"[VOICE] Auto-transcribe error: {exc}")

    VOICE_REF_TEXT.write_text(transcript, encoding="utf-8")
    jarvis.tts.invalidate_ref_cache()
    active = await asyncio.to_thread(jarvis.tts.set_preferred_engine, "f5_tts")
    await jarvis.broadcast({"type": "tts_changed", "engine": active})
    return {
        "ok": True,
        "ref_text": transcript,
        "tts_engine": active,
        "clone_ready": jarvis.tts.has_voice_clone_ready(),
    }


@app.post("/api/voice/test")
async def test_voice(req: VoiceTestRequest):
    if jarvis._busy_lock.locked():
        return {"ok": False, "busy": True}

    async def _run():
        async with jarvis._busy_lock:
            await jarvis.set_state("speaking", f"Probando voz ({jarvis.tts.engine})...")
            def on_lvl(lvl: float) -> None:
                jarvis.broadcast_threadsafe({"type": "level", "level": round(lvl, 3)})
            await asyncio.to_thread(jarvis.tts.speak, req.text, on_lvl)
            await jarvis.set_state("idle", "Esperando 'Hey Jarvis'")

    asyncio.create_task(_run())
    return {"ok": True}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    jarvis.clients.add(ws)
    await ws.send_text(
        json.dumps(
            {
                "type": "init",
                "state": jarvis.state,
                "model": jarvis.brain.model,
                "wake_enabled": jarvis.wake.enabled,
                "wake_available": jarvis.wake.available,
                "wake_error": jarvis.wake.error,
                "tts_engine": jarvis.tts.engine,
            },
            ensure_ascii=False,
        )
    )
    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            action = msg.get("action")
            if action == "text_query":
                asyncio.create_task(jarvis.handle_text_interaction(msg.get("text", "")))
            elif action == "trigger_listen":
                asyncio.create_task(jarvis.handle_voice_interaction(trigger="manual"))
            elif action == "toggle_wakeword":
                if jarvis.wake.enabled:
                    jarvis.wake.stop()
                else:
                    await asyncio.to_thread(jarvis.wake.start)
                await jarvis.broadcast(
                    {
                        "type": "wake_status",
                        "enabled": jarvis.wake.enabled,
                        "available": jarvis.wake.available,
                        "error": jarvis.wake.error,
                    }
                )
            elif action == "set_model":
                model_name = msg.get("model", "")
                if model_name:
                    jarvis.brain.model = model_name
                    await jarvis.broadcast({"type": "model_changed", "model": model_name})
            elif action == "clear_history":
                jarvis.brain.clear_history()
                await jarvis.broadcast({"type": "info", "message": "Memoria de conversación reiniciada."})
            elif action == "interrupt":
                jarvis.tts.stop()
    except WebSocketDisconnect:
        jarvis.clients.discard(ws)
    except Exception:
        jarvis.clients.discard(ws)
