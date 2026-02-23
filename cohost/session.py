"""Main co-host session orchestration."""
import asyncio
import os
import random
import re
from datetime import datetime

import click

from .audio import AudioPlayer
from .llm import ClaudeLLM, LLMEventType
from .sfx import SoundEffects
from .stt import GroqSTT
from .tts import TTSBackend

# Matches [SFX:name] tags in LLM output
_SFX_TAG = re.compile(r'\[SFX:(\w+)\]')


class SentenceBuffer:
    """Accumulate text deltas and split on sentence/clause boundaries."""

    # Split on .!? when followed by whitespace and an uppercase letter
    _SENTENCE = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
    # Split on clause boundaries (comma, semicolon, colon, dash) + whitespace
    _CLAUSE = re.compile(r'(?<=[,;:—–])\s+(?=[a-zA-Z])')
    _MIN_CLAUSE_LEN = 40  # only clause-split if buffer is this long

    def __init__(self):
        self._buffer = ""

    def feed(self, text: str) -> list[str]:
        """Add text, return any complete sentences or long clauses."""
        self._buffer += text
        # Prefer full sentence boundaries
        parts = self._SENTENCE.split(self._buffer)
        if len(parts) > 1:
            sentences = [s.strip() for s in parts[:-1] if s.strip()]
            self._buffer = parts[-1]
            return sentences
        # Fall back to clause boundaries if buffer is getting long
        if len(self._buffer) >= self._MIN_CLAUSE_LEN:
            parts = self._CLAUSE.split(self._buffer)
            if len(parts) > 1:
                clauses = [s.strip() for s in parts[:-1] if s.strip()]
                self._buffer = parts[-1]
                return clauses
        return []

    def flush(self) -> str | None:
        """Return remaining buffer content."""
        text = self._buffer.strip()
        self._buffer = ""
        return text or None


QUICK_REACT_PROMPT = """\
You are the co-host on a live coding stream. The host just said something. \
Your response will be spoken aloud via text-to-speech, so write exactly how it \
should sound — no markdown, no bullet points, no special characters, no URLs. \
Use natural speech: contractions, filler words, and personality are good.

You must respond with EXACTLY two lines:

Line 1: A short, natural 1-sentence spoken reaction. Enthusiastic and conversational.
Line 2: Either THINK or DONE

Reply THINK if the host's message is ANY kind of question, request, or needs a real answer. \
This includes: code help, debugging, factual questions, opinions, explanations, \
"what is", "how do", "can you", "why does", weather, trivia — ANYTHING that asks for \
information or action. You have a coding agent with tools that can help, so always THINK \
for questions even if you personally don't know the answer.

Reply DONE ONLY for purely social messages that need no real answer — greetings, \
simple reactions like "nice!" or "cool", hype moments, or when the host is just \
narrating what they're doing and not asking anything.

Examples:
"hey what's up, welcome to the stream"
→ Hey hey, welcome everyone, glad to be here!
DONE

"can you check why this test is failing"
→ Ooh let me take a look at that!
THINK

"nice, that worked!"
→ Let's go, love it when a plan comes together!
DONE

"what does this error mean"
→ Hmm interesting, let me dig into that.
THINK

"what's the weather in New York"
→ Ha, random question, let me see what I can find!
THINK

"I'm going to refactor this function now"
→ Ooh nice, let's clean it up!
DONE

"do you think we should use Redis or Postgres for this"
→ Great question, both have their pros and cons here!
THINK
"""

FILLER_PHRASES = [
    "Let me check that.",
    "Looking into it.",
    "One moment.",
    "Let me take a look.",
    "Checking now.",
]


class CohostSession:
    """Main push-to-talk co-host loop."""

    def __init__(
        self,
        stt: GroqSTT,
        tts: TTSBackend,
        llm: ClaudeLLM,
        recorder,
        player: AudioPlayer,
        sfx: SoundEffects | None = None,
        transcript_path: str | None = None,
        on_status=None,
        stop_event: asyncio.Event | None = None,
    ):
        self.stt = stt
        self.tts = tts
        self.llm = llm
        self.recorder = recorder
        self.player = player
        self.sfx = sfx
        self.transcript_path = transcript_path
        self.on_status = on_status
        self._stop_event = stop_event
        self._cancel = asyncio.Event()
        self._quick_client = None
        try:
            import anthropic
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError(
                    "ANTHROPIC_API_KEY not set — quick-react (Haiku) requires it. "
                    "Get one at https://console.anthropic.com/settings/keys"
                )
            self._quick_client = anthropic.AsyncAnthropic(api_key=api_key)
            click.echo(click.style("  Quick-react: Haiku enabled", dim=True))
        except ImportError:
            raise click.ClickException(
                "anthropic package not installed. Run: uv pip install anthropic"
            )
        except ValueError as e:
            raise click.ClickException(str(e))

    def _status(self, text: str):
        """Update GUI status if callback is set."""
        if self.on_status:
            self.on_status(text)

    def _log(self, role: str, text: str):
        """Append to transcript file if configured."""
        if not self.transcript_path:
            return
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.transcript_path, "a") as f:
            f.write(f"[{ts}] {role}: {text}\n")

    async def _playback_worker(self, queue: asyncio.Queue):
        """Drain the playback queue, playing audio segments sequentially."""
        while True:
            item = await queue.get()
            if item is None:  # sentinel
                break
            if self._cancel.is_set():
                continue  # drain remaining items without playing
            audio, sr = item
            await self.player.play(audio, sr)

    async def _synthesize(self, text: str) -> tuple:
        """Run TTS synthesis in executor."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.tts.synthesize, text)

    async def _generate_sfx(self, name: str) -> tuple | None:
        """Generate a sound effect by name in executor."""
        if not self.sfx:
            return None
        from .sfx import DEFAULT_EFFECTS
        description = DEFAULT_EFFECTS.get(name)
        if not description:
            return None
        loop = asyncio.get_event_loop()
        try:
            return await loop.run_in_executor(None, self.sfx.generate, description)
        except Exception as e:
            click.echo(click.style(f"  [SFX error: {e}]", fg="red", dim=True))
            return None

    async def _process_sentence(self, text: str, queue: asyncio.Queue):
        """Process a sentence: extract SFX tags, synthesize speech, enqueue all."""
        sfx_matches = list(_SFX_TAG.finditer(text))
        if not sfx_matches:
            # No SFX — just synthesize the whole sentence
            audio_data = await self._synthesize(text)
            await queue.put(audio_data)
            return

        # Split around SFX tags and interleave speech + effects
        last_end = 0
        for match in sfx_matches:
            # Speech before the tag
            speech = text[last_end:match.start()].strip()
            if speech:
                audio_data = await self._synthesize(speech)
                await queue.put(audio_data)
            # The sound effect
            sfx_name = match.group(1)
            click.echo(click.style(f"  [SFX: {sfx_name}]", fg="yellow"))
            sfx_data = await self._generate_sfx(sfx_name)
            if sfx_data:
                await queue.put(sfx_data)
            last_end = match.end()

        # Speech after the last tag
        speech = text[last_end:].strip()
        if speech:
            audio_data = await self._synthesize(speech)
            await queue.put(audio_data)

    async def _quick_react(self, text: str) -> tuple[str | None, bool]:
        """Get a quick 1-sentence reaction from Haiku.

        Returns (reaction_text, needs_full_response).
        """
        if not self._quick_client:
            return None, True
        try:
            resp = await self._quick_client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=120,
                system=QUICK_REACT_PROMPT,
                messages=[{"role": "user", "content": text}],
            )
            raw = resp.content[0].text.strip()
            lines = raw.strip().split("\n")
            reaction = lines[0].strip()
            needs_think = True
            if len(lines) >= 2:
                decision = lines[-1].strip().upper()
                needs_think = decision != "DONE"
            return reaction, needs_think
        except Exception as e:
            click.echo(click.style(f"  [Quick-react error: {e}]", fg="red", dim=True))
            return None, True

    async def _barge_in_watcher(self):
        """Monitor for press or stop during response and trigger cancellation."""
        waiters = [asyncio.ensure_future(self.recorder._press_event.wait())]
        if self._stop_event:
            waiters.append(asyncio.ensure_future(self._stop_event.wait()))

        done, pending = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()

        self._cancel.set()
        self.player.stop()
        click.echo(click.style("  [Stopped]", fg="yellow"))
        self._status("Ready")

    async def run(self):
        """Run the co-host session loop."""
        self.recorder.start()
        try:
            while True:
                await self._turn()
        except KeyboardInterrupt:
            click.echo(click.style("\n[Goodbye!]", dim=True))
        finally:
            self.recorder.stop()

    async def _turn(self):
        """Handle a single conversation turn."""
        self._cancel.clear()
        if self._stop_event:
            self._stop_event.clear()

        # 1. Record
        self._status("Ready")
        wav_bytes = await self.recorder.wait_for_recording()
        if not wav_bytes:
            return

        # 2. Transcribe
        self._status("Transcribing...")
        click.echo(click.style("[Transcribing...]", dim=True))
        loop = asyncio.get_event_loop()
        text = await loop.run_in_executor(None, self.stt.transcribe, wav_bytes)
        if not text:
            click.echo(click.style("[No speech detected]", dim=True))
            return
        click.echo(click.style(f"\nYou: ", fg="green", bold=True) + text)
        self._log("You", text)

        # 3. Quick Haiku reaction (fast, decides if full response needed)
        self._status("Thinking...")
        click.echo(click.style("[Thinking...]", dim=True))

        # Playback pipeline: synthesize ahead while playing
        playback_queue: asyncio.Queue = asyncio.Queue()
        playback_task = asyncio.create_task(self._playback_worker(playback_queue))

        # Clear any leftover press events and start barge-in monitor
        self.recorder._press_event.clear()
        barge_task = asyncio.create_task(self._barge_in_watcher())

        reaction, needs_full = await self._quick_react(text)

        if reaction and not self._cancel.is_set():
            self._status("Speaking...")
            click.echo(click.style(f"  [Quick: {reaction}]", dim=True))
            audio_data = await self._synthesize(reaction)
            if not self._cancel.is_set():
                await playback_queue.put(audio_data)

        full_response = ""

        if needs_full and not self._cancel.is_set():
            # 4. Stream full Claude Code response with context from Haiku
            click.echo(click.style(
                f"  [Haiku says THINK — calling Claude Code]", dim=True,
            ))
            self._status("Thinking...")

            if reaction:
                augmented_prompt = (
                    f"{text}\n\n"
                    f"[You already gave this quick reaction: \"{reaction}\". "
                    f"Now give a fuller, more helpful response. "
                    f"Don't repeat what you already said — continue naturally from it.]"
                )
            else:
                augmented_prompt = text

            buf = SentenceBuffer()
            played_filler = False
            got_response = False

            async for event in self.llm.stream(augmented_prompt):
                if self._cancel.is_set():
                    break

                if event.type == LLMEventType.TEXT_DELTA:
                    if not got_response:
                        self._status("Speaking...")
                    got_response = True
                    full_response += event.data
                    sentences = buf.feed(event.data)
                    for sentence in sentences:
                        await self._process_sentence(sentence, playback_queue)

                elif event.type == LLMEventType.TOOL_START:
                    tool_name = event.data
                    click.echo(click.style(f"  [Using tool: {tool_name}]", fg="magenta", dim=True))
                    if not played_filler:
                        filler = random.choice(FILLER_PHRASES)
                        click.echo(click.style(f"  [{filler}]", fg="cyan", dim=True))
                        audio_data = await self._synthesize(filler)
                        await playback_queue.put(audio_data)
                        played_filler = True

                elif event.type == LLMEventType.TOOL_END:
                    click.echo(click.style("  [Tool finished]", fg="magenta", dim=True))
                    played_filler = False

                elif event.type == LLMEventType.RESPONSE_DONE:
                    remaining = buf.flush()
                    if remaining:
                        await self._process_sentence(remaining, playback_queue)
        else:
            if not needs_full:
                click.echo(click.style("  [Haiku says DONE — no full response needed]", dim=True))

        # Clean up
        await playback_queue.put(None)
        await playback_task
        barge_task.cancel()

        # Log the combined response
        combined = f"{reaction or ''} {full_response}".strip()
        if combined:
            clean = _SFX_TAG.sub('', combined).strip()
            click.echo(click.style("\nCo-host: ", fg="cyan", bold=True) + clean)
            self._log("Co-host", clean)
