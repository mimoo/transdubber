"""Audio recording (push-to-talk / open-mic VAD) and playback."""
import asyncio
import collections
import contextlib
import io
import os
import threading
import time

import numpy as np
import sounddevice as sd
import soundfile as sf
from pynput import keyboard


_stderr_lock = threading.Lock()


@contextlib.contextmanager
def _suppress_stderr():
    """Suppress C-level stderr (PortAudio AUHAL warnings).

    Uses a lock so concurrent threads don't corrupt the fd.
    """
    with _stderr_lock:
        devnull = os.open(os.devnull, os.O_WRONLY)
        old_stderr = os.dup(2)
        os.dup2(devnull, 2)
        try:
            yield
        finally:
            os.dup2(old_stderr, 2)
            os.close(devnull)
            os.close(old_stderr)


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


class _CaptureEngine:
    """Callback-side capture state machine shared by both recorders.

    process() runs on the PortAudio callback thread, so the asyncio loop is
    never blocked by audio reads. begin_manual()/finish() run on the loop
    thread; a lock guards the state transitions between the two.

    Supports two capture modes:
    - manual (push-to-talk): begin_manual() .. finish()
    - VAD (open mic): speech above an adaptive noise floor starts a capture
      (including a short pre-buffer so onsets aren't clipped); sustained
      silence ends it and the done event is signalled.
    """

    _SPEECH_BLOCKS = 3      # ~190ms of speech (at 1024/16k) to trigger VAD
    _HANGOVER_BLOCKS = 13   # ~830ms of silence to end a VAD capture
    _PREBUFFER_BLOCKS = 8   # ~510ms kept from before the trigger
    _MIN_THRESHOLD = 500.0  # int16 RMS floor for speech detection

    def __init__(self, on_level=None):
        self.on_level = on_level
        self.vad_enabled = False
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._vad_started_event: asyncio.Event | None = None
        self._vad_done_event: asyncio.Event | None = None
        self._capturing = False
        self._manual = False
        self._frames: list[np.ndarray] = []
        self._prebuf: collections.deque = collections.deque(
            maxlen=self._PREBUFFER_BLOCKS,
        )
        self._noise_floor = 200.0
        self._speech_run = 0
        self._silence_run = 0

    def arm(self, loop: asyncio.AbstractEventLoop,
            vad_started_event: asyncio.Event, vad_done_event: asyncio.Event):
        """Reset state for a new wait_for_recording cycle."""
        with self._lock:
            self._loop = loop
            self._vad_started_event = vad_started_event
            self._vad_done_event = vad_done_event
            self._capturing = False
            self._manual = False
            self._frames = []
            self._speech_run = 0
            self._silence_run = 0

    def begin_manual(self, prebuffer_blocks: int = 2):
        """Start a push-to-talk capture (keeps ~130ms of onset pre-buffer)."""
        with self._lock:
            pre = list(self._prebuf)[-prebuffer_blocks:] if prebuffer_blocks else []
            self._frames = pre
            self._capturing = True
            self._manual = True

    def finish(self) -> np.ndarray | None:
        """Stop capturing and return the recorded audio (or None)."""
        with self._lock:
            self._capturing = False
            frames = self._frames
            self._frames = []
        if self.on_level:
            self.on_level(0.0)
        if not frames:
            return None
        return np.concatenate(frames)

    def _threshold(self) -> float:
        return max(3.5 * self._noise_floor, self._MIN_THRESHOLD)

    def _notify(self, event: asyncio.Event | None):
        if self._loop is not None and event is not None:
            self._loop.call_soon_threadsafe(event.set)

    def process(self, indata: np.ndarray):
        """Feed one callback block of int16 audio through the state machine."""
        data = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
        rms = float(np.sqrt(np.mean(data.astype(np.float32) ** 2)))
        capturing = False
        with self._lock:
            if self._capturing:
                self._frames.append(data)
                capturing = True
                if not self._manual:
                    if rms < self._threshold():
                        self._silence_run += 1
                    else:
                        self._silence_run = 0
                    if self._silence_run >= self._HANGOVER_BLOCKS:
                        self._capturing = False
                        self._notify(self._vad_done_event)
            else:
                self._prebuf.append(data)
                # Adapt the noise floor to the room while idle
                if rms < self._threshold():
                    self._noise_floor = 0.95 * self._noise_floor + 0.05 * rms
                if self.vad_enabled:
                    if rms >= self._threshold():
                        self._speech_run += 1
                    else:
                        self._speech_run = 0
                    if self._speech_run >= self._SPEECH_BLOCKS:
                        self._frames = list(self._prebuf)
                        self._capturing = True
                        self._manual = False
                        self._speech_run = 0
                        self._silence_run = 0
                        self._notify(self._vad_started_event)
        if capturing and self.on_level:
            self.on_level(min(1.0, rms / 8000.0))


def _audio_to_wav(audio: np.ndarray | None, sample_rate: int,
                  min_duration: float) -> bytes:
    """Encode captured int16 audio as WAV bytes, dropping too-short takes."""
    if audio is None or len(audio) == 0:
        return b""
    duration = len(audio) / sample_rate
    if duration < min_duration:
        return b""
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class AudioRecorder:
    """Push-to-talk (and optional open-mic VAD) recorder for CLI mode."""

    def __init__(self, sample_rate: int = 16000, key: str = "space",
                 min_duration: float = 0.3, device: int | None = None,
                 vad: bool = False):
        self.sample_rate = sample_rate
        self.min_duration = min_duration
        self.device = device
        self._ptt_key = _resolve_key(key)
        self._key_name = key
        self._press_event = asyncio.Event()
        self._release_event = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._listener: keyboard.Listener | None = None
        self._engine = _CaptureEngine()
        self._engine.vad_enabled = vad
        self.vad = vad
        self._stream: sd.InputStream | None = None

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
        self._loop = asyncio.get_running_loop()
        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.daemon = True
        self._listener.start()

    def stop(self):
        """Stop the keyboard listener and close the stream."""
        if self._listener:
            self._listener.stop()
        self._close_stream()

    def _callback(self, indata, _frames, _time_info, _status):
        self._engine.process(indata)

    def _open_stream(self):
        if self._stream is not None:
            return
        with _suppress_stderr():
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=1024,
                device=self.device,
                callback=self._callback,
            )
            self._stream.start()

    def _close_stream(self):
        if self._stream is not None:
            with _suppress_stderr():
                self._stream.stop()
                self._stream.close()
            self._stream = None

    async def wait_for_recording(self) -> bytes:
        """Wait for PTT press (or speech in VAD mode), return WAV bytes."""
        loop = asyncio.get_running_loop()
        vad_started = asyncio.Event()
        vad_done = asyncio.Event()
        self._engine.arm(loop, vad_started, vad_done)

        # Don't clear press if already set (user pressed during transition)
        if not self._press_event.is_set():
            self._press_event.clear()
        self._release_event.clear()

        if self.vad:
            self._open_stream()  # mic stays hot so VAD can listen
            print(f"\n[Speak, or hold {self._key_name.upper()} to talk]")
            press_w = asyncio.ensure_future(self._press_event.wait())
            vad_w = asyncio.ensure_future(vad_started.wait())
            done, pending = await asyncio.wait(
                {press_w, vad_w}, return_when=asyncio.FIRST_COMPLETED,
            )
            for t in pending:
                t.cancel()
            if press_w in done:
                print("[Recording... release to send]")
                self._engine.begin_manual(prebuffer_blocks=0)
                await self._release_event.wait()
            else:
                print("[Recording... pause to send]")
                await vad_done.wait()
            audio = self._engine.finish()
        else:
            print(f"\n[Press {self._key_name.upper()} to talk]")
            await self._press_event.wait()

            # Beep on record start
            sd.play(_make_beep(800, 0.08, self.sample_rate), self.sample_rate)
            sd.wait()

            print("[Recording... release to send]")
            self._open_stream()
            self._engine.begin_manual(prebuffer_blocks=0)
            await self._release_event.wait()
            audio = self._engine.finish()
            self._close_stream()

            # Beep on record stop
            sd.play(_make_beep(400, 0.08, self.sample_rate), self.sample_rate)
            sd.wait()

        wav = _audio_to_wav(audio, self.sample_rate, self.min_duration)
        if audio is not None and not wav:
            print("[Too short, ignoring]")
        return wav


class GUIAudioRecorder:
    """Recorder driven by external press/release events (from GUI).

    Keeps a persistent callback-based InputStream open on the selected device
    so CoreAudio stays warm and the asyncio loop never blocks on audio reads.
    Supports open-mic VAD capture alongside push-to-talk.
    """

    def __init__(self, press_event: asyncio.Event, release_event: asyncio.Event,
                 on_status=None, on_level=None, get_device=None,
                 sample_rate: int = 16000, min_duration: float = 0.3,
                 vad: bool = False):
        self.sample_rate = sample_rate
        self.min_duration = min_duration
        self._get_device = get_device or (lambda: None)
        self._press_event = press_event
        self._release_event = release_event
        self._on_status = on_status
        self._stream: sd.InputStream | None = None
        self._stream_device = None  # device index the current stream is on
        self._engine = _CaptureEngine(on_level=on_level)
        self._engine.vad_enabled = vad

    def set_vad(self, enabled: bool):
        """Toggle open-mic (VAD) capture; applies from the next idle wait."""
        self._engine.vad_enabled = enabled

    def start(self):
        pass

    def stop(self):
        self._close_stream()

    def _callback(self, indata, _frames, _time_info, _status):
        self._engine.process(indata)

    def _close_stream(self):
        if self._stream is not None:
            with _suppress_stderr():
                self._stream.stop()
                self._stream.close()
            self._stream = None
            self._stream_device = None

    def _ensure_stream(self):
        """Open (or reopen) the stream if the device changed."""
        device = self._get_device()
        if self._stream is not None and self._stream_device == device:
            return
        self._close_stream()
        with _suppress_stderr():
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=1024,
                device=device,
                callback=self._callback,
            )
            self._stream.start()
        self._stream_device = device

    async def wait_for_recording(self) -> bytes:
        """Wait for press (or speech in VAD mode), return WAV bytes."""
        # Ensure the stream is open (warms up the device while we wait)
        self._ensure_stream()

        loop = asyncio.get_running_loop()
        vad_started = asyncio.Event()
        vad_done = asyncio.Event()
        self._engine.arm(loop, vad_started, vad_done)

        # Don't clear press if already set (user pressed during transition)
        if not self._press_event.is_set():
            self._press_event.clear()
        self._release_event.clear()

        press_w = asyncio.ensure_future(self._press_event.wait())
        vad_w = asyncio.ensure_future(vad_started.wait())
        done, pending = await asyncio.wait(
            {press_w, vad_w}, return_when=asyncio.FIRST_COMPLETED,
        )
        for t in pending:
            t.cancel()

        if self._on_status:
            self._on_status("Recording...")

        if press_w in done:
            # Manual push-to-talk: reopen if the mic changed while waiting
            self._ensure_stream()
            self._engine.begin_manual()
            await self._release_event.wait()
        else:
            # VAD capture: ends on sustained silence, or on a press (which
            # acts as a manual "stop and send").
            press_stop = asyncio.ensure_future(self._press_event.wait())
            done_w = asyncio.ensure_future(vad_done.wait())
            d2, p2 = await asyncio.wait(
                {press_stop, done_w}, return_when=asyncio.FIRST_COMPLETED,
            )
            for t in p2:
                t.cancel()
            if press_stop in d2:
                self._press_event.clear()  # consumed as a stop action

        audio = self._engine.finish()
        return _audio_to_wav(audio, self.sample_rate, self.min_duration)


class AudioPlayer:
    """Play audio arrays through speakers.

    When *on_amplitude* is set, uses a persistent callback-based OutputStream
    so the CoreAudio session stays warm across sentences (no per-segment
    stream churn).  Falls back to afplay on macOS if PortAudio fails.
    """

    def __init__(self):
        self._interrupted = False
        self._proc = None  # afplay subprocess
        self.on_amplitude = None  # optional callback(float) for lip-sync

        # Persistent stream state (used when on_amplitude is set)
        self._stream: sd.OutputStream | None = None
        self._stream_sr: int | None = None
        self._play_data: np.ndarray | None = None
        self._play_pos = 0
        self._finished = threading.Event()
        self._finished.set()  # nothing playing initially
        self._data_lock = threading.Lock()

    # -- public API ---------------------------------------------------------

    def stop(self):
        """Stop current playback immediately."""
        self._interrupted = True
        # Wake up anyone waiting on _finished
        self._finished.set()
        # Kill the persistent callback stream
        self._close_stream()
        # Also stop any sd.play() based playback
        with _suppress_stderr():
            try:
                sd.stop()
            except Exception:
                pass
        # Kill afplay fallback if running
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()

    async def play(self, audio: np.ndarray, sample_rate: int):
        """Play audio array. Blocks until playback finishes or interrupted."""
        if len(audio) == 0:
            return
        self._interrupted = False
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._play_sync, audio, sample_rate)

    # -- internals ----------------------------------------------------------

    def _close_stream(self):
        """Close the persistent output stream if open."""
        stream = self._stream
        if stream is not None:
            self._stream = None
            self._stream_sr = None
            with _suppress_stderr():
                try:
                    stream.abort()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass

    def _ensure_stream(self, sample_rate: int):
        """Open (or reopen) a persistent output stream at the given rate."""
        if self._stream is not None and self._stream_sr == sample_rate:
            return
        self._close_stream()
        with _suppress_stderr():
            self._stream = sd.OutputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                blocksize=1024,
                callback=self._stream_callback,
            )
            self._stream.start()
        self._stream_sr = sample_rate

    def _stream_callback(self, outdata, frames, _time_info, _status):
        """Persistent stream callback — feeds current audio or silence."""
        try:
            with self._data_lock:
                data = self._play_data
                pos = self._play_pos

            if data is None or self._interrupted:
                outdata.fill(0)
                if self._interrupted:
                    self._finished.set()
                return

            chunk = data[pos:pos + frames]
            n = len(chunk)

            if n == 0:
                outdata.fill(0)
                self._finished.set()
                return

            outdata[:n, 0] = chunk
            if n < frames:
                outdata[n:, 0] = 0.0
                self._finished.set()

            with self._data_lock:
                self._play_pos = pos + frames

            # Report amplitude for lip sync
            if self.on_amplitude:
                rms = float(np.sqrt(np.mean(chunk ** 2)))
                self.on_amplitude(min(1.0, rms * 4.0))
        except Exception:
            outdata.fill(0)
            self._finished.set()

    def _play_sync(self, audio: np.ndarray, sample_rate: int):
        if self.on_amplitude:
            try:
                self._play_persistent(audio, sample_rate)
                return
            except Exception:
                pass
        try:
            with _suppress_stderr():
                sd.play(audio, sample_rate)
                sd.wait()
        except Exception:
            self._play_afplay(audio, sample_rate)

    def _play_persistent(self, audio: np.ndarray, sample_rate: int):
        """Play through the persistent callback stream (no stream churn)."""
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)

        self._ensure_stream(sample_rate)

        # Load audio data for the callback to consume
        with self._data_lock:
            self._play_data = arr
            self._play_pos = 0
        self._finished.clear()

        # Wait for playback to finish (with timeout to prevent deadlocks)
        while not self._finished.wait(timeout=0.1):
            if self._interrupted:
                break
            # Safety: if stream died, bail
            if self._stream is None or not self._stream.active:
                break

        # Let the last buffer drain
        if not self._interrupted:
            time.sleep(max(0.02, 1024 / sample_rate))

        # Clear data so callback outputs silence between segments
        with self._data_lock:
            self._play_data = None

        if self.on_amplitude:
            self.on_amplitude(0.0)

    def _play_afplay(self, audio: np.ndarray, sample_rate: int):
        """Fallback: write temp WAV and play with macOS afplay."""
        import subprocess
        import tempfile

        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        sf.write(path, audio, sample_rate)
        try:
            self._proc = subprocess.Popen(["afplay", path])
            self._proc.wait()
        finally:
            self._proc = None
            try:
                os.unlink(path)
            except OSError:
                pass


class ThinkingSound:
    """Subtle looping tone that plays while the agent is thinking.

    Uses a callback-based output stream so it loops seamlessly and can be
    stopped instantly without interfering with the main AudioPlayer.
    """

    def __init__(self, sample_rate: int = 44100):
        self._sr = sample_rate
        self._stream: sd.OutputStream | None = None
        self._phase = 0.0  # continuous phase for glitch-free looping

    @property
    def active(self) -> bool:
        """True while the thinking pad is playing."""
        return self._stream is not None

    def _build_params(self):
        """Generate parameters for a soft ambient chord pad (Am7)."""
        # Four voices forming Am7 with slight detuning for natural shimmer
        self._voices = [
            {"freq": 220.0 + 0.7, "mod_freq": 0.35},   # A3
            {"freq": 261.6 - 0.8, "mod_freq": 0.53},   # C4
            {"freq": 329.6 + 1.1, "mod_freq": 0.42},   # E4
            {"freq": 392.0 - 0.6, "mod_freq": 0.67},   # G4
        ]
        self._volume = 0.03  # quieter than before

    def start(self):
        """Start the thinking loop."""
        if self._stream is not None:
            return  # already playing
        self._build_params()
        self._phase = 0.0
        with _suppress_stderr():
            self._stream = sd.OutputStream(
                samplerate=self._sr,
                channels=1,
                dtype="float32",
                blocksize=1024,
                callback=self._callback,
            )
            self._stream.start()

    def stop(self):
        """Stop the thinking loop."""
        if self._stream is None:
            return
        with _suppress_stderr():
            self._stream.stop()
            self._stream.close()
        self._stream = None

    def _callback(self, outdata, frames, time_info, status):
        t = (self._phase + np.arange(frames)) / self._sr
        self._phase += frames
        # Mix four detuned voices with independent slow modulation
        mix = np.zeros(frames, dtype=np.float64)
        for v in self._voices:
            tone = np.sin(2 * np.pi * v["freq"] * t)
            env = 0.6 + 0.4 * np.sin(2 * np.pi * v["mod_freq"] * t)
            mix += tone * env
        mix /= len(self._voices)
        # Simple lowpass (moving average) for soft high-frequency rolloff
        kernel = np.ones(5) / 5
        mix = np.convolve(mix, kernel, mode="same")
        outdata[:, 0] = (mix * self._volume).astype(np.float32)
