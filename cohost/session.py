"""Main co-host session orchestration."""
import asyncio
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
You are the co-host on a live coding stream. React to what the user just said \
in ONE short, natural sentence. Be enthusiastic and conversational. No markdown. \
This is a quick acknowledgment before your fuller response.\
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
    ):
        self.stt = stt
        self.tts = tts
        self.llm = llm
        self.recorder = recorder
        self.player = player
        self.sfx = sfx
        self.transcript_path = transcript_path
        self.on_status = on_status
        self._cancel = asyncio.Event()
        self._quick_client = None
        try:
            import anthropic
            self._quick_client = anthropic.AsyncAnthropic()
        except (ImportError, Exception):
            pass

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

    async def _quick_react(self, text: str) -> str | None:
        """Get a quick 1-sentence reaction from Haiku."""
        if not self._quick_client:
            return None
        try:
            resp = await self._quick_client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=80,
                system=QUICK_REACT_PROMPT,
                messages=[{"role": "user", "content": text}],
            )
            return resp.content[0].text
        except Exception:
            return None

    async def _play_quick_react(self, text: str, queue: asyncio.Queue):
        """Get Haiku reaction, synthesize, and enqueue for playback."""
        try:
            react = await self._quick_react(text)
            if react and not self._cancel.is_set():
                self._status("Speaking...")
                audio_data = await self._synthesize(react)
                if not self._cancel.is_set():
                    await queue.put(audio_data)
                    click.echo(click.style(f"  [Quick: {react}]", dim=True))
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def _barge_in_watcher(self):
        """Monitor for button press during response and trigger cancellation."""
        await self.recorder._press_event.wait()
        self._cancel.set()
        self.player.stop()
        click.echo(click.style("  [Interrupted]", fg="yellow"))
        self._status("Hold to talk")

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

        # 1. Record
        self._status("Hold to talk")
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

        # 3. Stream LLM response with pipelined TTS
        self._status("Thinking...")
        click.echo(click.style("[Thinking...]", dim=True))
        buf = SentenceBuffer()
        full_response = ""
        played_filler = False

        # Playback pipeline: synthesize ahead while playing
        playback_queue: asyncio.Queue = asyncio.Queue()
        playback_task = asyncio.create_task(self._playback_worker(playback_queue))

        # Clear any leftover press events and start barge-in monitor
        self.recorder._press_event.clear()
        barge_task = asyncio.create_task(self._barge_in_watcher())

        # Fire quick Haiku reaction concurrently with the main model
        quick_task = asyncio.create_task(
            self._play_quick_react(text, playback_queue)
        )
        got_response = False

        async for event in self.llm.stream(text):
            if self._cancel.is_set():
                break

            if event.type == LLMEventType.TEXT_DELTA:
                if not got_response:
                    # Main model is talking — cancel Haiku if it hasn't queued yet
                    quick_task.cancel()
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

        # Clean up concurrent tasks
        quick_task.cancel()
        await playback_queue.put(None)
        await playback_task
        barge_task.cancel()

        if full_response:
            # Strip SFX tags from the printed transcript
            clean_response = _SFX_TAG.sub('', full_response).strip()
            click.echo(click.style("\nCo-host: ", fg="cyan", bold=True) + clean_response)
            self._log("Co-host", clean_response)
