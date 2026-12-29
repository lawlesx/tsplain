"""Record from the microphone until you press Enter (needs sounddevice)."""
from __future__ import annotations

import queue
import tempfile
import wave
from pathlib import Path

SAMPLE_RATE = 16000


def record_until_enter(prompt: str = "Recording... press Enter when you're done.") -> Path:
    try:
        import numpy as np
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise RuntimeError("recording needs sounddevice and PortAudio: pip install 'tsplain[voice]' "
                           f"(on Linux also: sudo apt install libportaudio2). Details: {exc}") from None
    chunks: queue.Queue = queue.Queue()

    def callback(indata, frames, time, status):  # noqa: ARG001
        chunks.put(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback):
        input(prompt)
    frames = []
    while not chunks.empty():
        frames.append(chunks.get())
    audio = np.concatenate(frames) if frames else np.zeros((0, 1), dtype="int16")
    return write_wav(audio.tobytes())


def write_wav(pcm16: bytes, rate: int = SAMPLE_RATE) -> Path:
    path = Path(tempfile.mkstemp(suffix=".wav", prefix="tsplain_")[1])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm16)
    return path
