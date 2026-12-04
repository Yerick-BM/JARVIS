import threading
import time
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

from .config import SAMPLE_RATE, WHISPER_LANGUAGE, WHISPER_MODEL_SIZE


class LocalSTT:
    def __init__(self, model_size: str = WHISPER_MODEL_SIZE, language: str = WHISPER_LANGUAGE):
        self.model_size = model_size
        self.language = language
        self._model = None
        self._lock = threading.Lock()
        self.device_used = "unloaded"

    def load(self, force_cpu: bool = False) -> None:
        with self._lock:
            if self._model is not None and not force_cpu:
                return
            from faster_whisper import WhisperModel

            if not force_cpu:
                try:
                    import ctypes
                    ctypes.WinDLL("cublas64_12.dll")
                    self._model = WhisperModel(self.model_size, device="cuda", compute_type="float16")
                    self.device_used = "cuda"
                    return
                except Exception:
                    pass
            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            self.device_used = "cpu"

    def record_utterance(
        self,
        on_level: Optional[Callable[[float], None]] = None,
        max_duration_sec: float = 12.0,
        silence_duration_sec: float = 1.4,
        silence_threshold: float = 0.015,
        initial_wait_sec: float = 3.5,
    ) -> np.ndarray:
        """Records from the default microphone until silence is detected after speech."""
        chunk_samples = int(SAMPLE_RATE * 0.08)  # 80ms chunks
        frames = []
        speech_started = False
        silence_time = 0.0
        elapsed = 0.0
        stop_event = threading.Event()

        def callback(indata, frame_count, time_info, status):
            nonlocal speech_started, silence_time, elapsed
            if stop_event.is_set():
                return
            audio = indata[:, 0].copy()
            frames.append(audio)
            rms = float(np.sqrt(np.mean(audio**2)))
            level = min(1.0, rms * 10.0)
            if on_level:
                on_level(level)

            dt = frame_count / SAMPLE_RATE
            elapsed += dt
            if rms >= silence_threshold:
                speech_started = True
                silence_time = 0.0
            else:
                if speech_started:
                    silence_time += dt

            if speech_started and silence_time >= silence_duration_sec:
                stop_event.set()
            elif not speech_started and elapsed >= initial_wait_sec:
                stop_event.set()
            elif elapsed >= max_duration_sec:
                stop_event.set()

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=chunk_samples,
            callback=callback,
        ):
            while not stop_event.is_set():
                time.sleep(0.05)

        if on_level:
            on_level(0.0)

        if not frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(frames)

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size < SAMPLE_RATE * 0.3:
            return ""
        self.load()
        try:
            segments, _ = self._model.transcribe(
                audio,
                language=self.language,
                beam_size=1,
                vad_filter=True,
            )
            return " ".join(seg.text.strip() for seg in segments).strip()
        except Exception as exc:
            if "cublas" in str(exc).lower() and self.device_used != "cpu":
                self.load(force_cpu=True)
                segments, _ = self._model.transcribe(
                    audio,
                    language=self.language,
                    beam_size=1,
                    vad_filter=True,
                )
                return " ".join(seg.text.strip() for seg in segments).strip()
            raise
