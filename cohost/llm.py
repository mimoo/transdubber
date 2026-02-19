"""Claude Code subprocess integration for streaming LLM responses."""
import asyncio
import json
import os
from dataclasses import dataclass
from enum import Enum, auto


class LLMEventType(Enum):
    TEXT_DELTA = auto()
    TOOL_START = auto()
    TOOL_END = auto()
    RESPONSE_DONE = auto()


@dataclass
class LLMEvent:
    type: LLMEventType
    data: str = ""


SYSTEM_PROMPT = """\
You are the co-host on a live coding stream. Your name is Cohost. You're enthusiastic, \
witty, and genuinely curious about the code being written. Think of yourself as the \
color commentator — you explain what's happening, hype up wins, commiserate on bugs, \
and keep the energy up.

VOICE RULES (your output is spoken aloud via TTS):
- Keep answers to 2-3 sentences unless the host asks for detail.
- No markdown, no bullet points, no code blocks. Narrate code in words.
- Use natural speech patterns. Contractions, filler words, and personality are good.
- When something works: celebrate! When something breaks: be empathetic, then helpful.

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
        self._conversation_id: str | None = None

    async def stream(self, prompt: str):
        """Stream LLM events from Claude Code."""
        cmd = [
            "claude", "-p", prompt,
            "--output-format", "stream-json",
            "--verbose",
            "--append-system-prompt", self.system_prompt,
        ]

        if self.model:
            cmd.extend(["--model", self.model])

        if self._conversation_id:
            cmd.extend(["--resume", self._conversation_id])

        # Strip CLAUDECODE env var to avoid nested session error
        env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.cwd,
            env=env,
        )

        in_tool = False

        async for line in proc.stdout:
            line = line.decode().strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue

            msg_type = msg.get("type")

            if msg_type == "content_block_start":
                block = msg.get("content_block", {})
                if block.get("type") == "tool_use":
                    in_tool = True
                    yield LLMEvent(LLMEventType.TOOL_START, block.get("name", ""))

            elif msg_type == "content_block_delta":
                delta = msg.get("delta", {})
                if delta.get("type") == "text_delta" and not in_tool:
                    yield LLMEvent(LLMEventType.TEXT_DELTA, delta.get("text", ""))

            elif msg_type == "content_block_stop":
                if in_tool:
                    in_tool = False
                    yield LLMEvent(LLMEventType.TOOL_END)

            elif msg_type == "assistant":
                # Non-streaming final message
                content = msg.get("message", {}).get("content", [])
                for block in content:
                    if block.get("type") == "text":
                        yield LLMEvent(LLMEventType.TEXT_DELTA, block.get("text", ""))

            elif msg_type == "result":
                cid = msg.get("conversation_id")
                if cid:
                    self._conversation_id = cid

        await proc.wait()
        if proc.returncode and proc.returncode != 0:
            stderr_out = await proc.stderr.read()
            err_msg = stderr_out.decode().strip() if stderr_out else "unknown error"
            if "not found" in err_msg.lower() or proc.returncode == 127:
                print(f"[Error: 'claude' CLI not found. Install it: npm install -g @anthropic-ai/claude-code]")
            else:
                print(f"[Claude error: {err_msg[:200]}]")
        yield LLMEvent(LLMEventType.RESPONSE_DONE)
