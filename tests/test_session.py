"""Tests for the pure-logic parts of cohost.session."""
import asyncio

import numpy as np
import pytest

from cohost.session import CohostSession, SentenceBuffer, _clean_for_tts


# --- SentenceBuffer ---------------------------------------------------------

def test_sentence_buffer_splits_on_sentence_boundary():
    buf = SentenceBuffer()
    assert buf.feed("Hello there. ") == []
    assert buf.feed("How are you? I'm fine.") == ["Hello there.", "How are you?"]
    assert buf.flush() == "I'm fine."


def test_sentence_buffer_streams_partial_deltas():
    buf = SentenceBuffer()
    out = []
    for delta in ["Th", "is is", " a test. ", "And ano", "ther one. Done"]:
        out.extend(buf.feed(delta))
    assert out == ["This is a test.", "And another one."]
    assert buf.flush() == "Done"


def test_sentence_buffer_clause_split_when_long():
    buf = SentenceBuffer()
    long_clause = "well this is a fairly long clause that keeps going, "
    parts = buf.feed(long_clause + "and here is more")
    assert parts == ["well this is a fairly long clause that keeps going,"]


def test_sentence_buffer_no_clause_split_when_short():
    buf = SentenceBuffer()
    assert buf.feed("short, clause") == []
    assert buf.flush() == "short, clause"


def test_sentence_buffer_flush_empty():
    buf = SentenceBuffer()
    assert buf.flush() is None


# --- _clean_for_tts ---------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("**bold** and *italic*", "bold and italic"),
    ("`inline code` stays", "inline code stays"),
    ("[a link](https://example.com) here", "a link here"),
    ("# Header\ntext", "Header text"),
    ("- bullet one\n- bullet two", "bullet one bullet two"),
    ("see ref [1] end", "see ref end"),
    ("~~gone~~ kept", "gone kept"),
])
def test_clean_for_tts(raw, expected):
    assert _clean_for_tts(raw) == expected


def test_clean_for_tts_strips_code_blocks():
    raw = "Look at this:\n```python\nprint('hi')\n```\nneat right?"
    cleaned = _clean_for_tts(raw)
    assert "print" not in cleaned
    assert "neat right?" in cleaned


# --- CohostSession helpers --------------------------------------------------

class StubTTS:
    def __init__(self):
        self.calls = []

    def synthesize(self, text):
        self.calls.append(text)
        return np.zeros(10, dtype=np.float32), 24000


class StubSFX:
    def __init__(self):
        self.calls = []

    def generate(self, description):
        self.calls.append(description)
        return np.ones(5, dtype=np.float32), 44100


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    return CohostSession(
        stt=None, tts=StubTTS(), llm=None, recorder=None, player=None,
        sfx=StubSFX(),
    )


def test_process_sentence_plain_speech(session):
    queue = asyncio.Queue()
    asyncio.run(session._process_sentence("Hello **world**.", queue))
    assert session.tts.calls == ["Hello world."]
    assert queue.qsize() == 1


def test_process_sentence_interleaves_sfx(session):
    queue = asyncio.Queue()
    asyncio.run(session._process_sentence(
        "Nice work [SFX:tada] that passed!", queue,
    ))
    # speech, sfx, speech — in order
    assert queue.qsize() == 3
    assert session.tts.calls == ["Nice work", "that passed!"]
    assert len(session.sfx.calls) == 1


def test_process_sentence_unknown_sfx_dropped(session):
    queue = asyncio.Queue()
    asyncio.run(session._process_sentence("Boom [SFX:nope] done", queue))
    # unknown effect name: only the two speech segments are queued
    assert queue.qsize() == 2
    assert session.sfx.calls == []


def test_emit_streams_clean_text_and_queues_raw(session):
    started, appended = [], []
    session.on_chat_start = started.append
    session.on_chat_append = appended.append

    async def run():
        queue = asyncio.Queue()
        await session._emit("First bit! [SFX:tada]", queue)
        await session._emit("Second bit.", queue)
        return queue

    queue = asyncio.run(run())
    assert started == ["Co-host"]  # started exactly once
    assert "".join(appended) == "First bit! Second bit."
    # raw sentences (with SFX tags) go to the synth queue
    assert queue.get_nowait() == "First bit! [SFX:tada]"
    assert queue.get_nowait() == "Second bit."
