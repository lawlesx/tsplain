"""Text to speech: the computer's own voice, or ElevenLabs."""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from .. import config
from ._http import post_json


def play(path: str | Path) -> bool:
    """Play an audio file with whatever player the computer has. Returns False if none was found."""
    path = str(path)
    system = platform.system()
    candidates = []
    if system == "Darwin":
        candidates.append(["afplay", path])
    if system == "Windows":
        candidates.append(["powershell", "-NoProfile", "-Command",
                           f"(New-Object Media.SoundPlayer '{path}').PlaySync()" if path.endswith(".wav")
                           else f"Start-Process -Wait '{path}'"])
    candidates += [["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path], ["mpg123", "-q", path],
                   ["paplay", path], ["aplay", "-q", path]]
    for cmd in candidates:
        if shutil.which(cmd[0]):
            subprocess.run(cmd, check=False)
            return True
    return False


class SystemVoice:
    """The computer's built-in voice: pyttsx3 if installed, else say (macOS), espeak (Linux)
    or SAPI (Windows). Nothing leaves the machine."""

    name = "system"

    def synthesize(self, text: str) -> tuple[bytes, str]:
        out = Path(tempfile.mkstemp(suffix=".wav")[1])
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.save_to_file(text, str(out))
            engine.runAndWait()
        except Exception:
            system = platform.system()
            if system == "Darwin" and shutil.which("say"):
                out = out.with_suffix(".aiff")
                subprocess.run(["say", "-o", str(out), text], check=True)
                return out.read_bytes(), "audio/aiff"
            exe = shutil.which("espeak-ng") or shutil.which("espeak")
            if exe:
                subprocess.run([exe, "-w", str(out), text], check=True)
            else:
                raise RuntimeError("no system voice found: uv sync --extra voice (or pip install pyttsx3; on Linux also install espeak)") from None
        return out.read_bytes(), "audio/wav"

    def speak(self, text: str) -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
            return
        except Exception:
            pass
        audio, mime = self.synthesize(text)
        suffix = ".aiff" if mime == "audio/aiff" else ".wav"
        path = Path(tempfile.mkstemp(suffix=suffix)[1])
        path.write_bytes(audio)
        if not play(path):
            print(f"(no audio player found; speech saved to {path})")


class ElevenLabsVoice:
    """ElevenLabs text to speech. Audio is cached in ~/.tsplain/voice so the same sentence
    isn't paid for twice. Choose a voice with ELEVENLABS_VOICE_ID."""

    name = "elevenlabs"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("ELEVENLABS_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("ElevenLabs needs ELEVENLABS_API_KEY set in your environment")
        self.voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
        self.model_id = os.environ.get("ELEVENLABS_TTS_MODEL", "eleven_multilingual_v2")

    def synthesize(self, text: str) -> tuple[bytes, str]:
        key = hashlib.sha256(f"{self.voice_id}|{self.model_id}|{text}".encode()).hexdigest()[:24]
        cached = config.sub("voice") / f"{key}.mp3"
        if cached.exists():
            return cached.read_bytes(), "audio/mpeg"
        audio = post_json(f"/v1/text-to-speech/{self.voice_id}?output_format=mp3_44100_128", self.api_key,
                          {"text": text, "model_id": self.model_id})
        cached.write_bytes(audio)
        return audio, "audio/mpeg"

    def speak(self, text: str) -> None:
        audio, _ = self.synthesize(text)
        path = Path(tempfile.mkstemp(suffix=".mp3")[1])
        path.write_bytes(audio)
        if not play(path):
            print(f"(no audio player found; speech saved to {path})")


class Silent:
    name = "off"

    def synthesize(self, text: str) -> tuple[bytes, str]:
        return b"", "audio/wav"

    def speak(self, text: str) -> None:
        return None


def default_tts() -> str:
    choice = os.environ.get("TSPLAIN_TTS", "").strip().lower()
    if choice:
        return choice
    return "elevenlabs" if os.environ.get("ELEVENLABS_API_KEY") else "system"


def get_voice(name: str | None = None):
    name = (name or default_tts()).lower()
    if name in {"system", "local", "offline"}:
        return SystemVoice()
    if name in {"elevenlabs", "11labs", "eleven"}:
        return ElevenLabsVoice()
    if name in {"off", "none", "silent"}:
        return Silent()
    raise ValueError(f"unknown text-to-speech provider '{name}': use system, elevenlabs or off")
