"""Text-to-speech backends for the co-host agent."""
import os
from abc import ABC, abstractmethod

import numpy as np


class TTSBackend(ABC):
    """Abstract TTS backend."""

    @abstractmethod
    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize text to audio. Returns (audio_array, sample_rate)."""

    def get_voices(self) -> list[tuple[str, str]]:
        """Return list of (voice_id, display_name) tuples."""
        return []

    def get_current_voice(self) -> str | None:
        """Return the current voice ID."""
        return None

    def set_voice(self, voice_id: str):
        """Change the active voice."""


class KokoroTTS(TTSBackend):
    """Local TTS via mlx-audio Kokoro model."""

    def __init__(self, voice: str = "af_heart", speed: float = 1.0,
                 model_name: str = "mlx-community/Kokoro-82M-bf16"):
        from mlx_audio.tts.utils import load_model
        self.model = load_model(model_name)
        self.voice = voice
        self.speed = speed
        self.sample_rate = 24000
        # Warmup: force JIT compilation so first real call is fast
        self.synthesize("Ready.")

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize text using Kokoro."""
        import mlx.core as mx

        results = list(self.model.generate(
            text=text,
            voice=self.voice,
            speed=self.speed,
        ))
        if not results:
            return np.array([], dtype=np.float32), self.sample_rate

        audio = results[0].audio
        if isinstance(audio, mx.array):
            audio = np.asarray(audio.astype(mx.float32))
        else:
            audio = np.asarray(audio, dtype=np.float32)

        return audio, self.sample_rate

    VOICES = [
        ("af_heart", "Heart (American Female)"),
        ("af_bella", "Bella (American Female)"),
        ("af_nicole", "Nicole (American Female)"),
        ("af_sarah", "Sarah (American Female)"),
        ("af_sky", "Sky (American Female)"),
        ("am_adam", "Adam (American Male)"),
        ("am_michael", "Michael (American Male)"),
        ("bf_emma", "Emma (British Female)"),
        ("bf_isabella", "Isabella (British Female)"),
        ("bm_george", "George (British Male)"),
        ("bm_lewis", "Lewis (British Male)"),
    ]

    def get_voices(self) -> list[tuple[str, str]]:
        return self.VOICES

    def get_current_voice(self) -> str:
        return self.voice

    def set_voice(self, voice_id: str):
        self.voice = voice_id

    @staticmethod
    def list_voices():
        """List available Kokoro voices."""
        for vid, desc in KokoroTTS.VOICES:
            print(f"  {vid:16} {desc}")


class ElevenLabsTTS(TTSBackend):
    """Cloud TTS via ElevenLabs API."""

    def __init__(self, voice_id: str = "k8tadX1CY82RBq6KcX5x", model_id: str = "eleven_flash_v2_5"):
        from elevenlabs.client import ElevenLabs
        api_key = os.environ.get("ELEVENLABS_API_KEY")
        if not api_key:
            raise ValueError(
                "ELEVENLABS_API_KEY not set. Get one at https://elevenlabs.io/api"
            )
        self.client = ElevenLabs(api_key=api_key)
        self.voice_id = voice_id
        self.model_id = model_id
        self.sample_rate = 22050

    def _voice_settings(self):
        """Voice settings tuned for expressive co-host delivery."""
        from elevenlabs import VoiceSettings
        return VoiceSettings(
            stability=0.3,           # lower = more expressive variation
            similarity_boost=0.75,   # keep voice identity
            style=0.6,              # higher = more dramatic delivery
            use_speaker_boost=True,  # enhance clarity
        )

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize text using ElevenLabs."""
        response = self.client.text_to_speech.convert(
            voice_id=self.voice_id,
            text=text,
            model_id=self.model_id,
            output_format="pcm_22050",
            voice_settings=self._voice_settings(),
        )
        # Response is an iterator of bytes
        pcm_bytes = b"".join(response)
        # Convert int16 PCM to float32
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        return audio, self.sample_rate

    def get_voices(self) -> list[tuple[str, str]]:
        response = self.client.voices.get_all()
        return [(v.voice_id, v.name) for v in response.voices]

    def get_current_voice(self) -> str:
        return self.voice_id

    def set_voice(self, voice_id: str):
        self.voice_id = voice_id

    def list_voices(self):
        """List available ElevenLabs voices."""
        response = self.client.voices.get_all()
        for voice in response.voices:
            print(f"  {voice.voice_id}  {voice.name}")


class NullTTS(TTSBackend):
    """No-op TTS for text-only mode."""

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        return np.array([], dtype=np.float32), 24000


def create_tts(backend: str, **kwargs) -> TTSBackend:
    """Create a TTS backend by name."""
    if backend == "kokoro":
        return KokoroTTS(**kwargs)
    elif backend == "elevenlabs":
        return ElevenLabsTTS(**kwargs)
    else:
        raise ValueError(f"Unknown TTS backend: {backend}")
