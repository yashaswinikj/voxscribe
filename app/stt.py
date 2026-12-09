"""Speech-to-text engine: faster-whisper (open source, self-hosted, CPU friendly).

Whisper handles Hindi/English code-switching reasonably well. For "Hinglish"
mode we pin language=hi and seed the decoder with a mixed-script prompt so
English words stay in English and Hindi words come out in Devanagari.
"""
import os
import threading
import numpy as np

SAMPLE_RATE = 16000
_model = None
_model_lock = threading.Lock()
_infer_lock = threading.Lock()

HINGLISH_PROMPT = "Hello, आज मैं office जा रहा हूँ। Meeting का time क्या है? Please update share कर दो।"


def get_model():
    global _model
    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel  # lazy: keeps API tests light
            _model = WhisperModel(
                os.getenv("WHISPER_MODEL", "small"),
                device=os.getenv("WHISPER_DEVICE", "cpu"),
                compute_type=os.getenv("WHISPER_COMPUTE", "int8"),
            )
    return _model


def transcribe(audio: np.ndarray, lang: str = "hinglish") -> tuple[str, str]:
    """audio: float32 mono 16 kHz in [-1, 1]. Returns (text, detected_language)."""
    model = get_model()
    kwargs = dict(beam_size=1, temperature=0.0, condition_on_previous_text=False,
                  vad_filter=True, vad_parameters={"min_silence_duration_ms": 400})
    if lang == "hinglish":
        kwargs.update(language="hi", initial_prompt=HINGLISH_PROMPT)
    elif lang in ("hi", "en"):
        kwargs["language"] = lang
    with _infer_lock:  # one inference at a time on small CPU boxes
        segments, info = model.transcribe(audio, **kwargs)
        text = " ".join(s.text.strip() for s in segments).strip()
    return text, info.language


# ---- tiny energy-based speech detector (decides when an utterance ended) ----
FRAME = SAMPLE_RATE // 10  # 100 ms
SPEECH_RMS = float(os.getenv("SPEECH_RMS", "0.012"))


def _frame_rms(audio: np.ndarray) -> np.ndarray:
    n = len(audio) // FRAME
    if n == 0:
        return np.zeros(0)
    f = audio[: n * FRAME].reshape(n, FRAME)
    return np.sqrt((f ** 2).mean(axis=1))


def has_speech(audio: np.ndarray) -> bool:
    r = _frame_rms(audio)
    return bool((r > SPEECH_RMS).any())


def tail_silent(audio: np.ndarray, seconds: float = 0.9) -> bool:
    r = _frame_rms(audio)
    k = int(seconds * 10)
    return len(r) >= k and bool((r[-k:] <= SPEECH_RMS).all())
