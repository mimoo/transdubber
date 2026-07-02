"""Tests for cohost.llm history, prompt building, and stream parsing."""
import pytest

import cohost.llm as llm_mod
from cohost.llm import ClaudeLLM, LLMEventType, _StreamState, parse_stream_message


@pytest.fixture
def llm(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "_HISTORY_PATH", tmp_path / "history.json")
    return ClaudeLLM(cwd=str(tmp_path))


def test_add_turn_persists_and_reloads(tmp_path, monkeypatch, llm):
    llm.add_turn("user", "hello")
    llm.add_turn("assistant", "hi there")
    reloaded = ClaudeLLM(cwd=str(tmp_path))
    assert reloaded._history == [
        {"role": "user", "text": "hello"},
        {"role": "assistant", "text": "hi there"},
    ]


def test_history_trimmed_to_max_turns(llm):
    for i in range(llm_mod._MAX_HISTORY_TURNS + 10):
        llm.add_turn("user", f"msg {i}")
    assert len(llm._history) == llm_mod._MAX_HISTORY_TURNS
    assert llm._history[-1]["text"] == f"msg {llm_mod._MAX_HISTORY_TURNS + 9}"


def test_add_turn_ignores_blank_and_bad_roles(llm):
    llm.add_turn("user", "   ")
    llm.add_turn("system", "nope")
    assert llm._history == []


def test_format_prompt_fresh_includes_transcript(llm):
    llm.add_turn("user", "earlier question")
    llm.add_turn("assistant", "earlier answer")
    prompt = llm._format_prompt("new question", resumed=False)
    assert "Host: earlier question" in prompt
    assert "Cohost: earlier answer" in prompt
    assert prompt.endswith("Cohost:")


def test_format_prompt_resumed_is_minimal(llm):
    llm.add_turn("user", "earlier question")
    prompt = llm._format_prompt("new question", resumed=True)
    assert "earlier question" not in prompt
    assert prompt.startswith("Host: new question")


def test_format_prompt_includes_continuation_hint(llm):
    prompt = llm._format_prompt("q", continuation_hint="already reacted", resumed=True)
    assert "already reacted" in prompt


def test_reset_clears_history_and_session(llm):
    llm.add_turn("user", "hello")
    llm._session_id = "some-session"
    llm.reset()
    assert llm._history == []
    assert llm._session_id is None
    assert llm.ui_history() == []


def test_history_for_quick_react_limits_turns(llm):
    for i in range(20):
        llm.add_turn("user", f"m{i}")
    lines = llm.history_for_quick_react(max_turns=5).splitlines()
    assert len(lines) == 5
    assert lines[-1] == "Host: m19"


def _stream_event(event, parent_tool_use_id=None):
    return {"type": "stream_event", "event": event,
            "parent_tool_use_id": parent_tool_use_id}


def test_parse_text_deltas_stream_as_they_arrive():
    state = _StreamState()
    events = parse_stream_message(_stream_event(
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hel"}},
    ), state)
    events += parse_stream_message(_stream_event(
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "lo"}},
    ), state)
    assert [(e.type, e.data) for e in events] == [
        (LLMEventType.TEXT_DELTA, "hel"),
        (LLMEventType.TEXT_DELTA, "lo"),
    ]


def test_parse_tool_start_and_end():
    state = _StreamState()
    start = parse_stream_message(_stream_event(
        {"type": "content_block_start",
         "content_block": {"type": "tool_use", "name": "WebSearch"}},
    ), state)
    stop = parse_stream_message(_stream_event(
        {"type": "content_block_stop", "index": 1},
    ), state)
    assert [(e.type, e.data) for e in start] == [(LLMEventType.TOOL_START, "WebSearch")]
    assert [e.type for e in stop] == [LLMEventType.TOOL_END]


def test_parse_ignores_thinking_and_non_text_deltas():
    state = _StreamState()
    events = parse_stream_message(_stream_event(
        {"type": "content_block_delta",
         "delta": {"type": "thinking_delta", "thinking": "hmm"}},
    ), state)
    events += parse_stream_message(_stream_event(
        {"type": "content_block_start", "content_block": {"type": "thinking"}},
    ), state)
    # A stop with no tool in flight emits nothing
    events += parse_stream_message(_stream_event(
        {"type": "content_block_stop", "index": 0},
    ), state)
    assert events == []


def test_parse_skips_assistant_text_when_deltas_were_streamed():
    state = _StreamState()
    parse_stream_message(_stream_event(
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}},
    ), state)
    dup = parse_stream_message(
        {"type": "assistant",
         "message": {"content": [{"type": "text", "text": "hi"}]}},
        state,
    )
    assert dup == []


def test_parse_assistant_fallback_without_stream_events():
    state = _StreamState()
    events = parse_stream_message(
        {"type": "assistant",
         "message": {"content": [{"type": "text", "text": "full message"}]}},
        state,
    )
    assert [(e.type, e.data) for e in events] == [
        (LLMEventType.TEXT_DELTA, "full message"),
    ]


def test_parse_skips_subagent_traffic():
    state = _StreamState()
    events = parse_stream_message(_stream_event(
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "sub"}},
        parent_tool_use_id="toolu_123",
    ), state)
    events += parse_stream_message(
        {"type": "assistant", "parent_tool_use_id": "toolu_123",
         "message": {"content": [{"type": "text", "text": "sub"}]}},
        state,
    )
    assert events == []
