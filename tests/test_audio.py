"""Tests for the capture engine state machine (no audio hardware needed)."""
import asyncio

import numpy as np

from cohost.audio import _audio_to_wav, _CaptureEngine

SR = 16000
BLOCK = 1024


def _silence():
    return np.zeros((BLOCK, 1), dtype=np.int16)


def _speech(amplitude=4000):
    return np.full((BLOCK, 1), amplitude, dtype=np.int16)


def _run(coro):
    return asyncio.run(coro)


def test_vad_triggers_on_speech_and_ends_on_silence():
    async def scenario():
        engine = _CaptureEngine()
        engine.vad_enabled = True
        started = asyncio.Event()
        done = asyncio.Event()
        engine.arm(asyncio.get_running_loop(), started, done)

        for _ in range(5):
            engine.process(_silence())
        assert not started.is_set()

        for _ in range(engine._SPEECH_BLOCKS):
            engine.process(_speech())
        await asyncio.sleep(0)  # let call_soon_threadsafe callbacks run
        assert started.is_set()

        # keep talking, then go quiet past the hangover
        for _ in range(10):
            engine.process(_speech())
        for _ in range(engine._HANGOVER_BLOCKS):
            engine.process(_silence())
        await asyncio.sleep(0)
        assert done.is_set()

        audio = engine.finish()
        assert audio is not None
        # capture includes prebuffer + speech + hangover silence
        assert len(audio) >= (engine._SPEECH_BLOCKS + 10) * BLOCK

    _run(scenario())


def test_vad_ignores_speech_when_disabled():
    async def scenario():
        engine = _CaptureEngine()
        engine.vad_enabled = False
        started = asyncio.Event()
        done = asyncio.Event()
        engine.arm(asyncio.get_running_loop(), started, done)
        for _ in range(20):
            engine.process(_speech())
        await asyncio.sleep(0)
        assert not started.is_set()
        assert engine.finish() is None

    _run(scenario())


def test_manual_capture_collects_frames():
    async def scenario():
        engine = _CaptureEngine()
        engine.arm(asyncio.get_running_loop(), asyncio.Event(), asyncio.Event())
        engine.process(_silence())  # lands in prebuffer only
        engine.begin_manual(prebuffer_blocks=0)
        for _ in range(4):
            engine.process(_speech())
        audio = engine.finish()
        assert audio is not None
        assert len(audio) == 4 * BLOCK

    _run(scenario())


def test_manual_capture_includes_onset_prebuffer():
    async def scenario():
        engine = _CaptureEngine()
        engine.arm(asyncio.get_running_loop(), asyncio.Event(), asyncio.Event())
        for _ in range(4):
            engine.process(_speech(1000))  # pre-press audio
        engine.begin_manual(prebuffer_blocks=2)
        engine.process(_speech())
        audio = engine.finish()
        assert len(audio) == 3 * BLOCK  # 2 prebuffer + 1 captured

    _run(scenario())


def test_noise_floor_adapts_threshold():
    engine = _CaptureEngine()
    base = engine._threshold()
    # a noisy room raises the floor... but only from sub-threshold sound
    for _ in range(200):
        engine.process(np.full((BLOCK, 1), 400, dtype=np.int16))
    assert engine._threshold() > base


def test_audio_to_wav_drops_short_takes():
    short = np.zeros(int(SR * 0.1), dtype=np.int16)
    assert _audio_to_wav(short, SR, min_duration=0.3) == b""
    assert _audio_to_wav(None, SR, min_duration=0.3) == b""
    ok = np.zeros(SR, dtype=np.int16)
    wav = _audio_to_wav(ok, SR, min_duration=0.3)
    assert wav.startswith(b"RIFF")
