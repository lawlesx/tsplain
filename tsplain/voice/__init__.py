"""Voice: speak a request or a change, and hear the outline and results read back.

Speech to text (TSPLAIN_STT):
    whisper      offline, on your machine (faster-whisper). Default when no ElevenLabs key is set.
    elevenlabs   ElevenLabs Scribe; needs ELEVENLABS_API_KEY. The recording is sent to ElevenLabs.

Text to speech (TSPLAIN_TTS):
    system       your computer's own voice (pyttsx3, or say / espeak / Windows SAPI). Default when no key is set.
    elevenlabs   ElevenLabs voices; needs ELEVENLABS_API_KEY. The text read aloud is sent to ElevenLabs.
    off          no speech

Whatever is heard goes through the same reader and outline as typed text, so every
number can still be typed over and nothing runs until you confirm.
"""
from .stt import get_transcriber, transcribe
from .tts import get_voice

__all__ = ["get_transcriber", "transcribe", "get_voice"]
