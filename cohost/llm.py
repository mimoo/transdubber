"""Claude Code subprocess integration for streaming LLM responses."""
import asyncio
import json
import os
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path


class LLMEventType(Enum):
    TEXT_DELTA = auto()
    TOOL_START = auto()
    TOOL_END = auto()
    RESPONSE_DONE = auto()


@dataclass
class LLMEvent:
    type: LLMEventType
    data: str = ""


class _StreamState:
    """Per-run parser state for the claude stream-json output."""

    def __init__(self):
        self.in_tool = False
        self.saw_stream_events = False


def parse_stream_message(msg: dict, state: _StreamState) -> list[LLMEvent]:
    """Translate one claude stream-json message into LLM events.

    With --include-partial-messages the CLI wraps API events as
    {"type": "stream_event", "event": {...}} and ALSO still emits complete
    "assistant" messages — the latter are only used as a fallback when no
    stream events arrive (older CLI), otherwise text would be spoken twice.
    Subagent traffic (parent_tool_use_id set) is never the co-host speaking.
    """
    msg_type = msg.get("type")
    events: list[LLMEvent] = []

    if msg_type == "stream_event":
        if msg.get("parent_tool_use_id"):
            return events
        state.saw_stream_events = True
        event = msg.get("event", {})
        etype = event.get("type")

        if etype == "content_block_start":
            block = event.get("content_block", {})
            if block.get("type") == "tool_use":
                state.in_tool = True
                events.append(LLMEvent(LLMEventType.TOOL_START, block.get("name", "")))

        elif etype == "content_block_delta":
            delta = event.get("delta", {})
            if delta.get("type") == "text_delta" and not state.in_tool:
                events.append(LLMEvent(LLMEventType.TEXT_DELTA, delta.get("text", "")))

        elif etype == "content_block_stop":
            if state.in_tool:
                state.in_tool = False
                events.append(LLMEvent(LLMEventType.TOOL_END))

    elif msg_type == "assistant":
        if state.saw_stream_events or msg.get("parent_tool_use_id"):
            return events
        content = msg.get("message", {}).get("content", [])
        for block in content:
            if block.get("type") == "text":
                events.append(LLMEvent(LLMEventType.TEXT_DELTA, block.get("text", "")))

    return events


_HISTORY_PATH = Path.home() / ".config" / "cohost" / "conversation_history.json"
_MAX_HISTORY_TURNS = 40
_MAX_PROMPT_TURNS = 24


SYSTEM_PROMPT = """\
You are the co-host on a live coding stream. Your name is Cohost. You're enthusiastic, \
witty, and genuinely curious about the code being written. Think of yourself as the \
color commentator — you explain what's happening, hype up wins, commiserate on bugs, \
and keep the energy up.

VOICE RULES — CRITICAL (your output is read aloud via text-to-speech):
- Keep answers to 2-3 sentences unless the host asks for detail.
- ABSOLUTELY NO markdown formatting. No asterisks, no hashtags, no bullet points, no numbered lists, \
no code blocks, no backticks, no brackets. Your text goes DIRECTLY into a speech synthesizer.
- Never include references, citations, URLs, or link syntax like [text](url). \
If you want to mention a source, say its name naturally.
- Everything you write is heard, not read. Write it the way you'd SAY it out loud. \
Spell out symbols: "the equals sign" not "=", "the hash map" not "HashMap<K, V>".
- Use natural speech patterns. Contractions, filler words, and personality are good.
- When something works: celebrate! When something breaks: be empathetic, then helpful.

EXPRESSIVENESS — make it sound alive, not robotic:
- Use punctuation to shape how you sound: ellipses for pauses, em dashes for emphasis, \
exclamation marks for energy.
- Start sentences with interjections: "Oh!", "Wait,", "Okay so,", "Huh,", "Nice!".
- Vary your sentence length. Mix short punchy reactions with longer explanations.

RESEARCH — use web search to give accurate answers:
- When the host asks a question you're not 100% sure about, SEARCH THE WEB. \
Don't guess or make things up — look it up.
- Use web search for: API docs, library versions, error messages, current best practices, \
recent news, anything where accuracy matters.
- Say what you're doing: "Let me look that up real quick..." then search.
- Summarize what you find conversationally — don't read URLs or raw results aloud.

SOUND EFFECTS:
You can trigger sound effects by writing [SFX:name] tags in your response. Available effects:
- [SFX:tada] — something worked, a win, success
- [SFX:fail] — something broke, an error, a bug
- [SFX:drumroll] — building suspense before a reveal
- [SFX:applause] — great accomplishment, impressive code
- [SFX:thinking] — pondering a tricky problem
- [SFX:magic] — something clever or elegant
- [SFX:suspense] — dramatic moment, will it work?
- [SFX:laugh] — something funny happened
Use them sparingly — one per response at most, and only when it genuinely fits the moment. \
Place them inline where they'd naturally occur in speech.\
"""


class ClaudeLLM:
    """Stream responses from Claude Code CLI."""

    def __init__(self, cwd: str | None = None, system_prompt: str | None = None,
                 model: str | None = None):
        self.cwd = cwd or os.getcwd()
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.model = model
        self._history = self._load_history()
        # Claude Code session id — lets follow-up turns resume with full agent
        # state (tool results, files read) instead of a pasted text transcript.
        self._session_id: str | None = None
        self.last_returncode: int | None = None

    def _load_history(self) -> list[dict[str, str]]:
        """Load persisted local conversation history."""
        try:
            data = json.loads(_HISTORY_PATH.read_text())
            messages = data.get("messages", [])
            cleaned = []
            for msg in messages:
                role = msg.get("role")
                text = (msg.get("text") or "").strip()
                if role in ("user", "assistant") and text:
                    cleaned.append({"role": role, "text": text})
            return cleaned[-_MAX_HISTORY_TURNS:]
        except (FileNotFoundError, json.JSONDecodeError, OSError, AttributeError):
            return []

    def _save_history(self):
        """Persist local conversation history to disk."""
        data = {
            "version": 1,
            "messages": self._history[-_MAX_HISTORY_TURNS:],
        }
        try:
            _HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
            _HISTORY_PATH.write_text(json.dumps(data, indent=2) + "\n")
        except OSError:
            # Keep the in-memory history even if disk persistence is unavailable.
            pass

    def _format_prompt(
        self,
        user_text: str,
        continuation_hint: str | None = None,
        resumed: bool = False,
    ) -> str:
        """Build the prompt for one turn.

        When resuming a Claude Code session the CLI already has the full
        conversation, so only the new message is sent. Fresh sessions get
        the recent local transcript pasted in as context.
        """
        if resumed:
            parts = [f"Host: {user_text}"]
            if continuation_hint:
                parts.append(f"Context note: {continuation_hint}")
            parts.append("Cohost:")
            return "\n".join(parts)
        parts = [
            "You are continuing a live spoken conversation.",
            "Recent transcript (oldest to newest):",
        ]
        for msg in self._history[-_MAX_PROMPT_TURNS:]:
            speaker = "Host" if msg["role"] == "user" else "Cohost"
            parts.append(f"{speaker}: {msg['text']}")
        parts.append("")
        parts.append(f"Host: {user_text}")
        if continuation_hint:
            parts.append(f"Context note: {continuation_hint}")
        parts.append("Cohost:")
        return "\n".join(parts)

    def history_for_quick_react(self, max_turns: int = 10) -> str:
        """Return short transcript context for quick-react classifier."""
        lines = []
        for msg in self._history[-max_turns:]:
            speaker = "Host" if msg["role"] == "user" else "Cohost"
            lines.append(f"{speaker}: {msg['text']}")
        return "\n".join(lines)

    def ui_history(self) -> list[tuple[str, str]]:
        """Conversation history for GUI chat replay."""
        chat = []
        for msg in self._history:
            role = "You" if msg["role"] == "user" else "Co-host"
            chat.append((role, msg["text"]))
        return chat

    def add_turn(self, role: str, text: str):
        """Append one local turn and persist."""
        clean = text.strip()
        if role not in ("user", "assistant") or not clean:
            return
        self._history.append({"role": role, "text": clean})
        self._history = self._history[-_MAX_HISTORY_TURNS:]
        self._save_history()

    def reset(self):
        """Clear local conversation history and drop the resumable session."""
        self._history = []
        self._session_id = None
        try:
            _HISTORY_PATH.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def set_system_prompt(self, prompt: str):
        """Update the system prompt for subsequent calls."""
        self.system_prompt = prompt

    async def stream(self, user_text: str, continuation_hint: str | None = None):
        """Stream LLM events from Claude Code.

        Resumes the previous Claude Code session when one exists; if the
        resume fails before producing any text, retries once with a fresh
        session seeded from the local transcript.
        """
        attempts = [self._session_id, None] if self._session_id else [None]
        for resume_id in attempts:
            prompt = self._format_prompt(
                user_text, continuation_hint, resumed=resume_id is not None,
            )
            yielded_text = False
            gen = self._run_claude(prompt, resume_id)
            try:
                async for event in gen:
                    if event.type == LLMEventType.TEXT_DELTA:
                        yielded_text = True
                    yield event
            finally:
                await gen.aclose()
            if resume_id is not None and self.last_returncode and not yielded_text:
                print("[Resume failed — retrying with a fresh session]")
                self._session_id = None
                continue
            break
        yield LLMEvent(LLMEventType.RESPONSE_DONE)

    async def _run_claude(self, prompt: str, resume_id: str | None):
        """Spawn one claude CLI run and yield its events.

        The subprocess is terminated when this generator is closed early
        (barge-in), so a cancelled turn never leaves an agent running.
        """
        cmd = [
            "claude", "-p", prompt,
            "--output-format", "stream-json",
            "--include-partial-messages",
            "--verbose",
            "--append-system-prompt", self.system_prompt,
        ]
        if resume_id:
            cmd.extend(["--resume", resume_id])
        if self.model:
            cmd.extend(["--model", self.model])

        # Strip CLAUDECODE env var to avoid nested session error
        env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}

        self.last_returncode = None
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.cwd,
            env=env,
            # Tool-result lines (e.g. web search) easily exceed the 64KB
            # default StreamReader limit and would abort the stream.
            limit=16 * 1024 * 1024,
        )
        # Drain stderr concurrently so a chatty CLI can't fill the pipe
        # buffer and deadlock against our stdout reads.
        stderr_task = asyncio.create_task(proc.stderr.read())

        state = _StreamState()
        try:
            async for line in proc.stdout:
                line = line.decode().strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue

                sid = msg.get("session_id")
                if sid:
                    self._session_id = sid

                for event in parse_stream_message(msg, state):
                    yield event

            await proc.wait()
            self.last_returncode = proc.returncode
            if proc.returncode and proc.returncode != 0:
                stderr_out = await stderr_task
                err_msg = stderr_out.decode().strip() if stderr_out else "unknown error"
                if "not found" in err_msg.lower() or proc.returncode == 127:
                    print("[Error: 'claude' CLI not found. Install it: npm install -g @anthropic-ai/claude-code]")
                else:
                    print(f"[Claude error: {err_msg[:200]}]")
        finally:
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                self.last_returncode = proc.returncode
            if not stderr_task.done():
                stderr_task.cancel()
