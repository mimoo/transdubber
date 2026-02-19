"""Speech-to-text via Groq Whisper API."""
import os
from groq import Groq


class GroqSTT:
    """Transcribe audio using Groq's Whisper API."""

    def __init__(self, model: str = "whisper-large-v3-turbo", language: str | None = None):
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
        )
        return transcription.text.strip()
