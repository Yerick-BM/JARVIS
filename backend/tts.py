import re
import subprocess
import threading
import time
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

from .config import (
    DEFAULT_TTS_ENGINE,
    F5_CKPT_PATH,
    F5_VOCAB_PATH,
    PIPER_CONFIG_PATH,
    PIPER_MODEL_PATH,
    VOICE_REF_AUDIO,
    VOICE_REF_TEXT,
)


def _clean_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"[*_`#>~¡¿]", "", text)
    text = text.replace("100%", "cien por ciento").replace("%", " por ciento")
    text = re.sub(r"\s+", " ", text).strip()
    return text


class LocalTTS:
    def __init__(self):
        self._voice = None
        self._f5_model = None
        self._f5_vocoder = None
        self._f5_device = "cpu"
        self._f5_ref_cache: tuple[str, str, str] | None = None
        self._lock = threading.Lock()
        self._stop_flag = threading.Event()
        self.preferred_engine: str = DEFAULT_TTS_ENGINE
        self.engine = "unloaded"

    def has_voice_clone_ready(self) -> bool:
        return VOICE_REF_AUDIO.exists() and F5_CKPT_PATH.exists() and F5_VOCAB_PATH.exists()

    def set_preferred_engine(self, engine_name: str) -> str:
        if engine_name in ("piper", "f5_tts"):
            self.preferred_engine = engine_name
            self.load()
        return self.engine

    def load(self) -> None:
        with self._lock:
            if self.preferred_engine == "f5_tts" and self.has_voice_clone_ready():
                if self._load_f5_unlocked():
                    self.engine = "f5_tts"
                    return
            if self._load_piper_unlocked():
                self.engine = "piper"
                return
            self.engine = "sapi"

    def _load_piper_unlocked(self) -> bool:
        if self._voice is not None:
            return True
        if PIPER_MODEL_PATH.exists():
            try:
                from piper_tts.voice import PiperVoice

                config_path = str(PIPER_CONFIG_PATH) if PIPER_CONFIG_PATH.exists() else None
                self._voice = PiperVoice.load(str(PIPER_MODEL_PATH), config_path=config_path)
                return True
            except Exception as exc:
                print(f"[TTS] Piper load failed: {exc}")
        return False

    def _load_f5_unlocked(self) -> bool:
        if self._f5_model is not None and self._f5_vocoder is not None:
            return True
        try:
            import soundfile as sf
            import torch
            import torchaudio
            from f5_tts.infer.utils_infer import load_model, load_vocoder
            from f5_tts.model import DiT

            # torchaudio 2.11+ defaults to torchcodec which requires FFmpeg shared DLLs on Windows;
            # use soundfile directly for WAV loading.
            def _sf_load(filepath, *args, **kwargs):
                data, sr = sf.read(str(filepath), dtype="float32", always_2d=True)
                return torch.from_numpy(data.T.copy()), int(sr)

            torchaudio.load = _sf_load

            self._f5_device = "cuda" if torch.cuda.is_available() else "cpu"
            self._f5_vocoder = load_vocoder("vocos", is_local=False, device=self._f5_device)
            model_arc = dict(
                dim=1024,
                depth=22,
                heads=16,
                ff_mult=2,
                text_dim=512,
                text_mask_padding=False,
                conv_layers=4,
                pe_attn_head=1,
            )
            self._f5_model = load_model(
                DiT,
                model_arc,
                str(F5_CKPT_PATH),
                mel_spec_type="vocos",
                vocab_file=str(F5_VOCAB_PATH),
                device=self._f5_device,
            )
            print(f"[TTS] F5-TTS Spanish loaded on {self._f5_device}")
            return True
        except Exception as exc:
            print(f"[TTS] F5-TTS load failed, falling back to Piper: {exc}")
            return False

    def invalidate_ref_cache(self) -> None:
        self._f5_ref_cache = None

    def stop(self) -> None:
        self._stop_flag.set()
        try:
            sd.stop()
        except Exception:
            pass

    def speak(self, text: str, on_level: Optional[Callable[[float], None]] = None) -> None:
        cleaned = _clean_for_speech(text)
        if not cleaned:
            return
        self.load()
        self._stop_flag.clear()

        if self.engine == "f5_tts" and self._f5_model is not None:
            self._speak_f5(cleaned, on_level)
        elif self.engine == "piper" and self._voice is not None:
            self._speak_piper(cleaned, on_level)
        else:
            self._speak_sapi(cleaned, on_level)

        if on_level:
            on_level(0.0)

    def _play_float_audio(self, audio_f32: np.ndarray, sample_rate: int, on_level: Optional[Callable[[float], None]]) -> None:
        if audio_f32.size == 0:
            return
        block = int(sample_rate * 0.05)
        with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32") as stream:
            for idx in range(0, len(audio_f32), block):
                if self._stop_flag.is_set():
                    break
                segment = audio_f32[idx : idx + block]
                rms = float(np.sqrt(np.mean(segment**2)))
                if on_level:
                    on_level(min(1.0, rms * 4.5))
                stream.write(segment)

    def _speak_f5(self, text: str, on_level: Optional[Callable[[float], None]]) -> None:
        try:
            from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text

            ref_text_raw = VOICE_REF_TEXT.read_text(encoding="utf-8").strip() if VOICE_REF_TEXT.exists() else ""
            if not ref_text_raw:
                ref_text_raw = "Hola, esta es una muestra de mi voz para el asistente local."
            ref_text_raw = _clean_for_speech(ref_text_raw)
            ref_path_str = str(VOICE_REF_AUDIO)

            if self._f5_ref_cache is None or self._f5_ref_cache[0] != ref_text_raw:
                proc_audio, proc_text = preprocess_ref_audio_text(ref_path_str, ref_text_raw)
                self._f5_ref_cache = (ref_text_raw, proc_audio, proc_text)

            _, proc_audio, proc_text = self._f5_ref_cache
            # 16 steps is the minimum on CPU for intelligible speech (8 steps garbles phonemes)
            steps = 32 if self._f5_device == "cuda" else 16
            audio_segment, final_sr, _ = infer_process(
                proc_audio,
                proc_text,
                text,
                self._f5_model,
                self._f5_vocoder,
                mel_spec_type="vocos",
                nfe_step=steps,
                cfg_strength=2.0,
                sway_sampling_coef=-1.0,
                speed=1.0,
                device=self._f5_device,
            )
            audio_f32 = np.asarray(audio_segment, dtype=np.float32)
            self._play_float_audio(audio_f32, int(final_sr), on_level)
        except Exception as exc:
            print(f"[TTS] F5-TTS synthesis error, falling back to Piper: {exc}")
            if self._load_piper_unlocked():
                self._speak_piper(text, on_level)
            else:
                self._speak_sapi(text, on_level)

    def _speak_piper(self, text: str, on_level: Optional[Callable[[float], None]]) -> None:
        pcm_chunks = []
        sample_rate = 22050
        try:
            if hasattr(self._voice, "config") and hasattr(self._voice.config, "sample_rate"):
                sample_rate = int(self._voice.config.sample_rate)
            if hasattr(self._voice, "synthesize_stream_raw"):
                for raw in self._voice.synthesize_stream_raw(text):
                    pcm_chunks.append(np.frombuffer(raw, dtype=np.int16))
            else:
                for chunk in self._voice.synthesize(text):
                    if hasattr(chunk, "sample_rate"):
                        sample_rate = int(chunk.sample_rate)
                    if hasattr(chunk, "audio_int16_bytes"):
                        pcm_chunks.append(np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16))
                    elif hasattr(chunk, "audio_float_array"):
                        pcm_chunks.append((chunk.audio_float_array * 32767).astype(np.int16))
        except Exception as exc:
            print(f"[TTS] Piper synthesis error: {exc}")
            self._speak_sapi(text, on_level)
            return

        if not pcm_chunks:
            return
        audio_i16 = np.concatenate(pcm_chunks)
        audio_f32 = audio_i16.astype(np.float32) / 32768.0
        self._play_float_audio(audio_f32, sample_rate, on_level)

    def _speak_sapi(self, text: str, on_level: Optional[Callable[[float], None]]) -> None:
        safe = text.replace("'", " ")
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "try { $v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'es' } | Select-Object -First 1; "
            "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) } } catch {}; "
            "$s.Rate = 1; "
            f"$s.Speak('{safe}')"
        )
        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        phase = 0.0
        while proc.poll() is None:
            if self._stop_flag.is_set():
                proc.terminate()
                break
            if on_level:
                on_level(0.35 + 0.35 * abs(np.sin(phase)))
                phase += 0.6
            time.sleep(0.06)
