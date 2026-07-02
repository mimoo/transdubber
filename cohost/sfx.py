"""Sound effects via ElevenLabs API."""
import hashlib
import io
import os
from pathlib import Path

import numpy as np
import soundfile as sf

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
        self._cache: dict[str, tuple[np.ndarray, int]] = {}
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # Clear stale caches: v1 stored raw PCM with wrong assumptions,
        # v2 stored audio without its sample rate.
        _v3_marker = _CACHE_DIR / ".v3"
        if not _v3_marker.exists():
            for f in list(_CACHE_DIR.glob("*.npy")) + list(_CACHE_DIR.glob("*.npz")):
                f.unlink(missing_ok=True)
            _v3_marker.touch()

    def _cache_path(self, cache_key: str) -> Path:
        """Return disk cache path for a given key."""
        h = hashlib.md5(cache_key.encode()).hexdigest()[:12]
        return _CACHE_DIR / f"{h}.npz"

    def generate(self, description: str, duration: float = 2.0) -> tuple[np.ndarray, int]:
        """Generate a sound effect from a text description. Results are cached."""
        cache_key = f"{description}:{duration}"

        # Memory cache
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Disk cache
        disk_path = self._cache_path(cache_key)
        if disk_path.exists():
            data = np.load(disk_path)
            entry = (data["audio"], int(data["sr"]))
            self._cache[cache_key] = entry
            return entry

        # Generate via API — use MP3 for reliable format handling
        response = self.client.text_to_sound_effects.convert(
            text=description,
            output_format="mp3_44100_128",
            duration_seconds=duration,
        )
        mp3_bytes = b"".join(response)
        audio, sr = sf.read(io.BytesIO(mp3_bytes))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = audio.astype(np.float32)
        self._cache[cache_key] = (audio, sr)
        np.savez(disk_path, audio=audio, sr=np.int32(sr))
        return audio, sr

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
