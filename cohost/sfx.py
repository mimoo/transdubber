"""Sound effects via ElevenLabs API."""
import hashlib
import os
from pathlib import Path

import numpy as np

# Disk cache directory
_CACHE_DIR = Path.home() / ".cache" / "cohost-sfx"


class SoundEffects:
    """Generate and cache sound effects from text descriptions."""

    def __init__(self):
        from elevenlabs.client import ElevenLabs
        api_key = os.environ.get("ELEVENLABS_API_KEY")
        if not api_key:
            raise ValueError(
                "ELEVENLABS_API_KEY not set. Get one at https://elevenlabs.io/api"
            )
        self.client = ElevenLabs(api_key=api_key)
        self.sample_rate = 24000
        self._cache: dict[str, np.ndarray] = {}
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, cache_key: str) -> Path:
        """Return disk cache path for a given key."""
        h = hashlib.md5(cache_key.encode()).hexdigest()[:12]
        return _CACHE_DIR / f"{h}.npy"

    def generate(self, description: str, duration: float = 2.0) -> tuple[np.ndarray, int]:
        """Generate a sound effect from a text description. Results are cached."""
        cache_key = f"{description}:{duration}"

        # Memory cache
        if cache_key in self._cache:
            return self._cache[cache_key], self.sample_rate

        # Disk cache
        disk_path = self._cache_path(cache_key)
        if disk_path.exists():
            audio = np.load(disk_path)
            self._cache[cache_key] = audio
            return audio, self.sample_rate

        # Generate via API
        response = self.client.text_to_sound_effects.convert(
            text=description,
            output_format="pcm_24000",
            duration_seconds=duration,
        )
        pcm_bytes = b"".join(response)
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        self._cache[cache_key] = audio
        np.save(disk_path, audio)
        return audio, self.sample_rate

    def preload(self, effects: dict[str, str]):
        """Pre-generate a set of effects. Keys are names, values are descriptions."""
        for name, description in effects.items():
            self.generate(description)


# Default effect descriptions the co-host can trigger
DEFAULT_EFFECTS = {
    "tada": "short triumphant fanfare celebration sound effect",
    "fail": "short comedy fail buzzer sound effect",
    "drumroll": "short dramatic drumroll",
    "applause": "brief audience applause and cheering",
    "thinking": "short quirky thinking pondering sound effect",
    "magic": "short magical sparkle whoosh sound effect",
    "suspense": "short dramatic suspense stinger",
    "laugh": "short sitcom laugh track",
}
