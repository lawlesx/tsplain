"""Speech to text: offline Whisper or ElevenLabs Scribe."""
from __future__ import annotations

import mimetypes
import os
import re
from pathlib import Path

from .. import config, registry
from ._http import VoiceServiceError, post_multipart

# Words a person says to this tool. They steer recognition towards the right spelling.
VOCABULARY = [
    "ARIMA", "SARIMA", "auto ARIMA", "VAR", "VECM", "GARCH", "GJR-GARCH", "EGARCH", "ETS", "Holt-Winters",
    "theta", "unobserved components", "local level", "cointegration", "lags", "horizon", "quarters",
    "seasonal period", "AIC", "BIC", "confidence interval", "student t", "differencing",
]

# Common mishearings of model names, fixed before the request is read.
FIXES = [
    (r"\ba[ -]?rima\b|\bare[ -]?rima\b|\barima's\b|\ba rimma\b", "arima"),
    (r"\bsa[ -]?rima\b|\bsa rimma\b", "sarima"),
    (r"\bv[ .]?a[ .]?r\b\.?", "var"),
    (r"\bvec[ -]?(?:m|em)\b|\bv[ .]?e[ .]?c[ .]?m\b", "vecm"),
    (r"\bgar[ -]?ch\b|\bgarage\b|\bg arch\b", "garch"),
    (r"\be[ .]?t[ .]?s\b", "ets"),
    (r"\bholt[ -]winter\b", "holt-winters"),
]


def fix_terms(text: str) -> str:
    out = text.strip()
    for pattern, repl in FIXES:
        out = re.sub(pattern, lambda m, r=repl: m.group(0) if m.group(0).lower() == r else r, out, flags=re.IGNORECASE)
    return out


def _keyterms(extra: list[str] | None = None) -> list[str]:
    terms = list(VOCABULARY)
    for c in extra or []:
        term = c.replace("_", " ")
        if term and len(term) <= 50 and not re.search(r"[<>{}\[\]\\]", term):
            terms.append(term)
    return list(dict.fromkeys(terms))[:100]


class WhisperTranscriber:
    """Offline transcription with faster-whisper. The model is downloaded once into
    ~/.tsplain/models/whisper and reused after that."""

    name = "whisper"

    def __init__(self, model_size: str | None = None):
        self.model_size = model_size or os.environ.get("TSPLAIN_WHISPER_MODEL", "small.en")
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError:
                raise RuntimeError("offline speech needs faster-whisper: uv sync --extra voice (or pip install 'tsplain[voice]')") from None
            root = config.sub("models") / "whisper"
            root.mkdir(parents=True, exist_ok=True)
            try:
                self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8", download_root=str(root))
            except Exception as exc:
                raise RuntimeError(
                    f"couldn't load the Whisper model '{self.model_size}'. The first use downloads it (about "
                    f"250 MB for small.en) from huggingface.co into {root}; after that it works offline. Details: {exc}"
                ) from None
        return self._model

    def __call__(self, audio: str | Path, columns: list[str] | None = None) -> str:
        model = self._load()
        prompt = "Time series request. " + ", ".join(_keyterms(columns)) + "."
        language = None if self.model_size.endswith(".en") else "en"
        segments, _ = model.transcribe(str(audio), initial_prompt=prompt, language=language, vad_filter=True)
        return fix_terms(" ".join(s.text.strip() for s in segments))


class ElevenLabsTranscriber:
    """ElevenLabs Scribe. Sends the recording to ElevenLabs; needs ELEVENLABS_API_KEY.
    Set ELEVENLABS_KEYTERMS=1 to bias recognition towards model and column names
    (ElevenLabs charges about 20% more for that)."""

    name = "elevenlabs"

    def __init__(self, api_key: str | None = None, model_id: str | None = None):
        self.api_key = api_key or os.environ.get("ELEVENLABS_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("ElevenLabs needs ELEVENLABS_API_KEY set in your environment")
        self.model_id = model_id or os.environ.get("ELEVENLABS_STT_MODEL", "scribe_v2")

    def __call__(self, audio: str | Path, columns: list[str] | None = None) -> str:
        path = Path(audio)
        fields = [("model_id", self.model_id), ("language_code", os.environ.get("ELEVENLABS_LANGUAGE", "en"))]
        if os.environ.get("ELEVENLABS_KEYTERMS", "").strip() in {"1", "true", "yes"}:
            fields += [("keyterms", t) for t in _keyterms(columns)]
        mime = mimetypes.guess_type(path.name)[0] or "audio/wav"
        data = post_multipart("/v1/speech-to-text", self.api_key, fields, "file", path.name, path.read_bytes(), mime)
        if "text" not in data:
            raise VoiceServiceError(f"unexpected answer from ElevenLabs: {str(data)[:200]}")
        return fix_terms(data["text"])


def default_stt() -> str:
    choice = os.environ.get("TSPLAIN_STT", "").strip().lower()
    if choice:
        return choice
    return "elevenlabs" if os.environ.get("ELEVENLABS_API_KEY") else "whisper"


def get_transcriber(name: str | None = None):
    name = (name or default_stt()).lower()
    if name in {"whisper", "local", "offline"}:
        return WhisperTranscriber()
    if name in {"elevenlabs", "11labs", "eleven"}:
        return ElevenLabsTranscriber()
    raise ValueError(f"unknown speech-to-text provider '{name}': use whisper or elevenlabs")


def transcribe(audio: str | Path, columns: list[str] | None = None, provider: str | None = None) -> str:
    return get_transcriber(provider)(audio, columns)


__all__ = ["transcribe", "get_transcriber", "fix_terms", "WhisperTranscriber", "ElevenLabsTranscriber",
           "VoiceServiceError", "registry"]
