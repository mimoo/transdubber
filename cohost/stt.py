"""Speech-to-text backends."""
import os
from io import BytesIO


class GroqSTT:
    """Transcribe audio using Groq's Whisper API."""

    def __init__(self, model: str = "whisper-large-v3", language: str | None = None):
        from groq import Groq

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not set. Get one at https://console.groq.com/keys"
            )
        self.client = Groq(api_key=api_key)
        self.model = model
        self.language = language

    def transcribe(self, wav_bytes: bytes) -> str:
        """Transcribe WAV audio bytes to text."""
        transcription = self.client.audio.transcriptions.create(
            file=("audio.wav", wav_bytes),
            model=self.model,
            language=self.language,
            temperature=0.0,
        )
        return transcription.text.strip()


class ElevenLabsSTT:
    """Transcribe audio using ElevenLabs Scribe API."""

    def __init__(self, model: str = "scribe_v2", language: str | None = None):
        from elevenlabs import ElevenLabs

        api_key = os.environ.get("ELEVENLABS_API_KEY")
        if not api_key:
            raise ValueError(
                "ELEVENLABS_API_KEY not set. Get one at https://elevenlabs.io"
            )
        self.client = ElevenLabs(api_key=api_key)
        self.model = model
        self.language = language

    def transcribe(self, wav_bytes: bytes) -> str:
        """Transcribe WAV audio bytes to text."""
        response = self.client.speech_to_text.convert(
            file=BytesIO(wav_bytes),
            model_id=self.model,
            language_code=self.language,
            tag_audio_events=False,
        )
        return response.text.strip()


def create_stt(backend: str, **kwargs):
    """Create an STT backend by name."""
    if backend == "groq":
        return GroqSTT(**kwargs)
    elif backend == "elevenlabs":
        return ElevenLabsSTT(**kwargs)
    else:
        raise ValueError(f"Unknown STT backend: {backend}")
