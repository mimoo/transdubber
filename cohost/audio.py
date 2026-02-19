"""Audio recording (push-to-talk) and playback."""
import asyncio
import io

import numpy as np
import sounddevice as sd
import soundfile as sf
from pynput import keyboard


def _make_beep(freq: int = 800, duration: float = 0.08, sample_rate: int = 16000) -> np.ndarray:
    """Generate a short beep tone."""
    t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
    beep = (np.sin(2 * np.pi * freq * t) * 0.3).astype(np.float32)
    # Fade in/out to avoid clicks
    fade = int(sample_rate * 0.01)
    beep[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
    beep[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return beep


def _resolve_key(key_name: str):
    """Resolve a key name string to a pynput key."""
    try:
        return getattr(keyboard.Key, key_name)
    except AttributeError:
        pass
    if len(key_name) == 1:
        return keyboard.KeyCode.from_char(key_name)
    raise ValueError(f"Unknown key: {key_name!r}. Use e.g. 'space', 'ctrl_r', 'f5', or a single character.")


class AudioRecorder:
    """Push-to-talk recorder with configurable key."""

    def __init__(self, sample_rate: int = 16000, key: str = "space", min_duration: float = 0.3):
        self.sample_rate = sample_rate
        self.min_duration = min_duration
        self._ptt_key = _resolve_key(key)
        self._key_name = key
        self._press_event = asyncio.Event()
        self._release_event = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._listener: keyboard.Listener | None = None

    def _on_press(self, key):
        if key == self._ptt_key:
            if self._loop:
                self._loop.call_soon_threadsafe(self._press_event.set)

    def _on_release(self, key):
        if key == self._ptt_key:
            if self._loop:
                self._loop.call_soon_threadsafe(self._release_event.set)

    def start(self):
        """Start the keyboard listener."""
        self._loop = asyncio.get_event_loop()
        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.daemon = True
        self._listener.start()

    def stop(self):
        """Stop the keyboard listener."""
        if self._listener:
            self._listener.stop()

    async def wait_for_recording(self) -> bytes:
        """Wait for PTT key press, record until release, return WAV bytes."""
        self._press_event.clear()
        self._release_event.clear()

        print(f"\n[Hold {self._key_name.upper()} to talk]")
        await self._press_event.wait()

        # Beep on record start
        sd.play(_make_beep(800, 0.08, self.sample_rate), self.sample_rate)
        sd.wait()

        print("[Recording... release to send]")
        frames = []
        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=1024,
        )
        stream.start()

        self._release_event.clear()
        while not self._release_event.is_set():
            data, _ = stream.read(1024)
            frames.append(data.copy())
            await asyncio.sleep(0.01)

        stream.stop()
        stream.close()

        # Beep on record stop
        sd.play(_make_beep(400, 0.08, self.sample_rate), self.sample_rate)
        sd.wait()

        if not frames:
            return b""

        audio = np.concatenate(frames)

        # Discard very short recordings (accidental taps)
        duration = len(audio) / self.sample_rate
        if duration < self.min_duration:
            print("[Too short, ignoring]")
            return b""

        # Convert to WAV bytes
        buf = io.BytesIO()
        sf.write(buf, audio, self.sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()


class GUIAudioRecorder:
    """Push-to-talk recorder driven by external press/release events (from GUI)."""

    def __init__(self, press_event: asyncio.Event, release_event: asyncio.Event,
                 on_status=None, sample_rate: int = 16000, min_duration: float = 0.3):
        self.sample_rate = sample_rate
        self.min_duration = min_duration
        self._press_event = press_event
        self._release_event = release_event
        self._on_status = on_status

    def start(self):
        pass

    def stop(self):
        pass

    async def wait_for_recording(self) -> bytes:
        """Wait for press event, record until release, return WAV bytes."""
        self._press_event.clear()
        self._release_event.clear()

        await self._press_event.wait()

        if self._on_status:
            self._on_status("Recording...")

        frames = []
        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=1024,
        )
        stream.start()

        self._release_event.clear()
        while not self._release_event.is_set():
            data, _ = stream.read(1024)
            frames.append(data.copy())
            await asyncio.sleep(0.01)

        stream.stop()
        stream.close()

        if not frames:
            return b""

        audio = np.concatenate(frames)

        # Discard very short recordings (accidental taps)
        duration = len(audio) / self.sample_rate
        if duration < self.min_duration:
            return b""

        # Convert to WAV bytes
        buf = io.BytesIO()
        sf.write(buf, audio, self.sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()


class AudioPlayer:
    """Play audio arrays through speakers."""

    def __init__(self):
        self._interrupted = False

    def stop(self):
        """Stop current playback immediately."""
        self._interrupted = True
        sd.stop()

    async def play(self, audio: np.ndarray, sample_rate: int):
        """Play audio array. Blocks until playback finishes or interrupted."""
        if len(audio) == 0:
            return
        self._interrupted = False
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._play_sync, audio, sample_rate)

    def _play_sync(self, audio: np.ndarray, sample_rate: int):
        sd.play(audio, sample_rate)
        sd.wait()
