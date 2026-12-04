import threading
import time
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

from .config import (
    SAMPLE_RATE,
    WAKEWORD_CHUNK_SAMPLES,
    WAKEWORD_COOLDOWN_SEC,
    WAKEWORD_DIR,
    WAKEWORD_THRESHOLD,
)


class WakeWordListener:
    """Continuously listens for 'Hey Jarvis' using openWakeWord ONNX."""

    def __init__(self, on_wake: Callable[[float], None]):
        self.on_wake = on_wake
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._paused = threading.Event()
        self.enabled = False
        self.available = False
        self.error: Optional[str] = None
        self._model = None
        self._last_trigger = 0.0

    def _load_model(self) -> bool:
        if self._model is not None:
            return True
        try:
            import openwakeword
            from openwakeword.model import Model

            local_onnx = WAKEWORD_DIR / "hey_jarvis.onnx"
            if local_onnx.exists():
                self._model = Model(wakeword_models=[str(local_onnx)], inference_framework="onnx")
            else:
                openwakeword.utils.download_models(model_names=["hey_jarvis"])
                self._model = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
            self.available = True
            self.error = None
            return True
        except Exception as exc:
            self.available = False
            self.error = str(exc)
            print(f"[WAKEWORD] Unable to load openWakeWord: {exc}")
            return False

    def start(self) -> bool:
        if self._thread and self._thread.is_alive():
            self.enabled = True
            self._paused.clear()
            return True
        if not self._load_model():
            self.enabled = False
            return False
        self._stop_event.clear()
        self._paused.clear()
        self.enabled = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        if self._model is not None:
            try:
                self._model.reset()
            except Exception:
                pass
        self._paused.clear()

    def stop(self) -> None:
        self.enabled = False
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        def callback(indata, frame_count, time_info, status):
            if self._paused.is_set() or not self.enabled or self._stop_event.is_set():
                return
            pcm16 = (indata[:, 0] * 32767.0).astype(np.int16)
            preds = self._model.predict(pcm16)
            score = max(preds.values()) if preds else 0.0
            now = time.time()
            if score >= WAKEWORD_THRESHOLD and (now - self._last_trigger) >= WAKEWORD_COOLDOWN_SEC:
                self._last_trigger = now
                self._paused.set()
                self.on_wake(float(score))

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=WAKEWORD_CHUNK_SAMPLES,
                callback=callback,
            ):
                while not self._stop_event.is_set():
                    time.sleep(0.1)
        except Exception as exc:
            self.error = str(exc)
            self.enabled = False
            print(f"[WAKEWORD] Microphone stream error: {exc}")
