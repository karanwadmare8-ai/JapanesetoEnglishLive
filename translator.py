"""Whisper (faster-whisper): Japanese speech -> English text."""
import os
import re
import sys

import numpy as np
from faster_whisper import WhisperModel

# Whisper's built-in VAD needs onnxruntime, which has no wheel for brand-new
# Python versions (e.g. 3.15). Without it we skip that filter; our own
# segmenter already gates out silence.
try:
    import onnxruntime  # noqa: F401
    HAS_VAD = True
except ImportError:
    HAS_VAD = False

import config

# Whisper tends to invent these on near-silent audio.
HALLUCINATIONS = (
    "thank you for watching", "thanks for watching", "please subscribe",
    "subtitles by", "see you in the next", "thank you very much for watching",
    "ご視聴ありがとうございました",
)


def _pick_device():
    if config.DEVICE != "auto":
        return config.DEVICE
    try:
        import ctranslate2
        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        return "cpu"


def _add_nvidia_dll_dirs():
    """Let Windows find cublas etc. installed via `pip install nvidia-cublas-cu12`."""
    if not hasattr(os, "add_dll_directory"):
        return
    for base in sys.path:
        root = os.path.join(base, "nvidia")
        if not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            d = os.path.join(root, name, "bin")
            if os.path.isdir(d):
                os.add_dll_directory(d)
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


class Translator:
    def __init__(self):
        _add_nvidia_dll_dirs()
        self.device = _pick_device()
        try:
            self._load(self.device)
            self._warmup()
        except Exception as e:
            if self.device == "cpu":
                raise
            print(f"[translator] GPU failed ({e}); falling back to CPU.")
            self.device = "cpu"
            self._load("cpu")
        self.last = ""

    def _load(self, device):
        compute = "float16" if device == "cuda" else "int8"
        self.model = WhisperModel(config.MODEL_SIZE, device=device, compute_type=compute)

    def _warmup(self):
        # Runs one real encode so a missing GPU library fails here, not mid-video.
        segs, _ = self.model.transcribe(np.zeros(16000, dtype=np.float32),
                                        language=config.LANGUAGE, task="translate",
                                        beam_size=1, vad_filter=False)
        list(segs)

    def translate(self, audio: np.ndarray) -> str:
        segments, _info = self.model.transcribe(
            audio,
            language=config.LANGUAGE,
            task="translate",
            beam_size=config.BEAM_SIZE,
            best_of=5,
            temperature=(0.0, 0.2, 0.4, 0.6),   # retry hotter if the first try looks bad
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            vad_filter=HAS_VAD,
            vad_parameters=dict(min_silence_duration_ms=300),
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            return ""
        norm = re.sub(r"[^a-z ]", "", text.lower()).strip()
        if any(norm.startswith(h) for h in HALLUCINATIONS) or text == self.last:
            return ""
        self.last = text
        return text
