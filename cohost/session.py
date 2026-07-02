"""Main co-host session orchestration."""
import asyncio
import contextlib
import os
import random
import re
from datetime import datetime

import click

from .audio import AudioPlayer, ThinkingSound
from .llm import ClaudeLLM, LLMEventType
from .sfx import SoundEffects
from .stt import GroqSTT
from .tts import TTSBackend

# Matches [SFX:name] tags in LLM output
_SFX_TAG = re.compile(r'\[SFX:(\w+)\]')

# Markdown patterns to strip before TTS
_MD_PATTERNS = [
    (re.compile(r'```[\s\S]*?```'), ''),              # fenced code blocks
    (re.compile(r'`([^`]+)`'), r'\1'),                 # inline code
    (re.compile(r'\[([^\]]+)\]\([^)]+\)'), r'\1'),     # [text](url) → text
    (re.compile(r'\[(\d+)\]'), ''),                    # reference markers [1]
    (re.compile(r'^#{1,6}\s+', re.MULTILINE), ''),     # headers
    (re.compile(r'^\s*[-*+]\s+', re.MULTILINE), ''),   # bullet points
    (re.compile(r'^\s*\d+\.\s+', re.MULTILINE), ''),   # numbered lists
    (re.compile(r'^\s*>\s?', re.MULTILINE), ''),        # blockquotes
    (re.compile(r'\*\*([^*]+)\*\*'), r'\1'),           # **bold**
    (re.compile(r'__([^_]+)__'), r'\1'),               # __bold__
    (re.compile(r'\*([^*]+)\*'), r'\1'),               # *italic*
    (re.compile(r'_([^_\s][^_]*)_'), r'\1'),           # _italic_
    (re.compile(r'~~([^~]+)~~'), r'\1'),               # ~~strikethrough~~
    (re.compile(r'^---+$', re.MULTILINE), ''),          # horizontal rules
]


def _clean_for_tts(text: str) -> str:
    """Strip markdown formatting so TTS reads clean natural text."""
    for pattern, replacement in _MD_PATTERNS:
        text = pattern.sub(replacement, text)
    # Collapse multiple whitespace / blank lines into single space
    text = re.sub(r'\n{2,}', '. ', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip()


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
        on_chat=None,
        on_chat_start=None,
        on_chat_append=None,
        on_chat_end=None,
        quick_model: str = "claude-haiku-4-5-20251001",
    ):
        self.stt = stt
        self.tts = tts
        self.llm = llm
        self.recorder = recorder
        self.player = player
        self.sfx = sfx
        self.transcript_path = transcript_path
        self.on_status = on_status
        self.on_chat = on_chat
        self.on_chat_start = on_chat_start
        self.on_chat_append = on_chat_append
        self.on_chat_end = on_chat_end
        self._stop_event = stop_event
        self._cancel = asyncio.Event()
        self._thinking_sound = ThinkingSound()
        self._quick_model = quick_model
        # When True and playback is idle, the playback worker runs the
        # thinking pad (set while waiting on the LLM or a tool call).
        self._thinking_wanted = False
        self._stream_started = False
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

    def _chat(self, role: str, text: str):
        """Send chat message to GUI if callback is set."""
        if self.on_chat:
            self.on_chat(role, text)

    def _log(self, role: str, text: str):
        """Append to transcript file if configured."""
        if not self.transcript_path:
            return
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.transcript_path, "a") as f:
            f.write(f"[{ts}] {role}: {text}\n")

    def _stream_start(self, role: str):
        if self.on_chat_start:
            self.on_chat_start(role)

    def _stream_append(self, text: str):
        if self.on_chat_append:
            self.on_chat_append(text)

    def _stream_end(self):
        if self.on_chat_end:
            self.on_chat_end()

    async def _playback_worker(self, queue: asyncio.Queue):
        """Drain the playback queue, playing audio segments sequentially.

        Also owns the thinking pad and the Thinking/Speaking status: the pad
        runs whenever playback is idle and the LLM is still working, and
        stops (with a short CoreAudio settle) before any speech plays.
        """
        speaking = False
        while True:
            if (queue.empty() and self._thinking_wanted
                    and not self._cancel.is_set()):
                if not self._thinking_sound.active:
                    self._thinking_sound.start()
                    self._status("Thinking...")
                speaking = False
            item = await queue.get()
            if item is None:  # sentinel
                break
            if self._cancel.is_set():
                continue  # drain remaining items without playing
            if self._thinking_sound.active:
                self._thinking_sound.stop()
                await asyncio.sleep(0.05)  # let CoreAudio settle
                speaking = False
            if not speaking:
                self._status("Speaking...")
                speaking = True
            audio, sr = item
            await self.player.play(audio, sr)

    async def _synth_worker(self, sentence_queue: asyncio.Queue,
                            playback_queue: asyncio.Queue):
        """Turn queued sentences into audio without blocking LLM streaming."""
        try:
            while True:
                item = await sentence_queue.get()
                if item is None:  # sentinel
                    break
                if self._cancel.is_set():
                    continue
                try:
                    await self._process_sentence(item, playback_queue)
                except Exception as e:
                    click.echo(click.style(f"  [TTS error: {e}]", fg="red", dim=True))
        finally:
            await playback_queue.put(None)

    async def _emit(self, sentence: str, sentence_queue: asyncio.Queue):
        """Show a sentence in the GUI stream and queue it for synthesis."""
        clean = _SFX_TAG.sub('', sentence).strip()
        if clean:
            if not self._stream_started:
                self._stream_start("Co-host")
                self._stream_started = True
            else:
                self._stream_append(" ")
            self._stream_append(clean)
        await sentence_queue.put(sentence)

    async def _synthesize(self, text: str) -> tuple:
        """Run TTS synthesis in executor."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.tts.synthesize, text)

    async def _generate_sfx(self, name: str) -> tuple | None:
        """Generate a sound effect by name in executor."""
        if not self.sfx:
            return None
        from .sfx import DEFAULT_EFFECTS
        description = DEFAULT_EFFECTS.get(name)
        if not description:
            return None
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(None, self.sfx.generate, description)
        except Exception as e:
            click.echo(click.style(f"  [SFX error: {e}]", fg="red", dim=True))
            return None

    async def _process_sentence(self, text: str, queue: asyncio.Queue):
        """Process a sentence: extract SFX tags, clean markdown, synthesize speech, enqueue all."""
        sfx_matches = list(_SFX_TAG.finditer(text))
        if not sfx_matches:
            # No SFX — clean and synthesize the whole sentence
            clean = _clean_for_tts(text)
            if clean:
                audio_data = await self._synthesize(clean)
                await queue.put(audio_data)
            return

        # Split around SFX tags and interleave speech + effects
        last_end = 0
        for match in sfx_matches:
            # Speech before the tag
            speech = _clean_for_tts(text[last_end:match.start()])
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
        speech = _clean_for_tts(text[last_end:])
        if speech:
            audio_data = await self._synthesize(speech)
            await queue.put(audio_data)

    async def _quick_react(
        self,
        text: str,
        history_context: str | None = None,
    ) -> tuple[str | None, bool]:
        """Get a quick 1-sentence reaction from Haiku.

        Returns (reaction_text, needs_full_response).
        """
        if not self._quick_client:
            return None, True
        try:
            user_content = text
            if history_context:
                user_content = (
                    "Recent transcript context:\n"
                    f"{history_context}\n\n"
                    "Latest host message:\n"
                    f"{text}"
                )
            resp = await self._quick_client.messages.create(
                model=self._quick_model,
                max_tokens=120,
                system=QUICK_REACT_PROMPT,
                messages=[{"role": "user", "content": user_content}],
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
        self._thinking_sound.stop()
        self.player.stop()
        click.echo(click.style("  [Stopped]", fg="yellow"))
        self._status("Ready")

    async def run(self):
        """Run the co-host session loop."""
        self.recorder.start()
        try:
            while True:
                try:
                    await self._turn()
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    # A transient API/audio failure should not kill the show.
                    click.echo(click.style(f"\n[Turn error: {e}]", fg="red"))
                    self._thinking_sound.stop()
                    self.player.stop()
                    self._status("Ready")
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
        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(None, self.stt.transcribe, wav_bytes)
        if not text:
            click.echo(click.style("[No speech detected]", dim=True))
            return
        click.echo(click.style("\nYou: ", fg="green", bold=True) + text)
        self._log("You", text)
        self._chat("You", text)

        # 3. Pipeline: LLM sentences -> synthesis -> playback, all overlapped.
        self._thinking_wanted = True
        self._stream_started = False
        self._status("Thinking...")
        click.echo(click.style("[Thinking...]", dim=True))

        sentence_queue: asyncio.Queue = asyncio.Queue()
        playback_queue: asyncio.Queue = asyncio.Queue()
        playback_task = asyncio.create_task(self._playback_worker(playback_queue))
        synth_task = asyncio.create_task(
            self._synth_worker(sentence_queue, playback_queue),
        )

        # Clear any leftover press events and start barge-in monitor
        self.recorder._press_event.clear()
        barge_task = asyncio.create_task(self._barge_in_watcher())

        reaction = None
        full_parts: list[str] = []
        try:
            history_context = self.llm.history_for_quick_react()
            reaction, needs_full = await self._quick_react(
                text, history_context=history_context,
            )
            if self._cancel.is_set():
                needs_full = False

            if reaction and not self._cancel.is_set():
                click.echo(click.style(f"  [Quick: {reaction}]", dim=True))
                if not needs_full:
                    self._thinking_wanted = False
                await self._emit(reaction, sentence_queue)

            if needs_full and not self._cancel.is_set():
                # 4. Stream the full Claude Code response. This starts while
                # the quick reaction is still being synthesized/played, so the
                # CLI spin-up cost hides behind speech already in flight.
                click.echo(click.style(
                    "  [Haiku says THINK — calling Claude Code]", dim=True,
                ))
                continuation_hint = None
                if reaction:
                    continuation_hint = (
                        f'You already gave this quick reaction: "{reaction}". '
                        "Continue naturally from that without repeating it."
                    )
                consumer = asyncio.create_task(
                    self._consume_llm(text, continuation_hint,
                                      sentence_queue, full_parts),
                )
                cancel_waiter = asyncio.create_task(self._cancel.wait())
                try:
                    done, _ = await asyncio.wait(
                        {consumer, cancel_waiter},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if consumer in done:
                        await consumer  # propagate errors to per-turn handler
                    else:
                        consumer.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await consumer
                finally:
                    cancel_waiter.cancel()
            elif not needs_full and not self._cancel.is_set():
                click.echo(click.style(
                    "  [Haiku says DONE — no full response needed]", dim=True,
                ))
        finally:
            # Drain the pipeline: sentence sentinel -> synth worker forwards a
            # playback sentinel -> playback worker exits.
            self._thinking_wanted = False
            await sentence_queue.put(None)
            await synth_task
            await playback_task
            self._thinking_sound.stop()
            barge_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await barge_task
            if self._stream_started:
                self._stream_end()

        # Log the combined response
        full_response = "".join(full_parts)
        combined = f"{reaction or ''} {full_response}".strip()
        if combined:
            clean = _SFX_TAG.sub('', combined).strip()
            click.echo(click.style("\nCo-host: ", fg="cyan", bold=True) + clean)
            self._log("Co-host", clean)
            # Only use append_chat fallback if streaming is not available
            if not self.on_chat_start:
                self._chat("Co-host", clean)
            self.llm.add_turn("user", text)
            self.llm.add_turn("assistant", clean)
        else:
            self.llm.add_turn("user", text)

    async def _consume_llm(self, text: str, continuation_hint: str | None,
                           sentence_queue: asyncio.Queue,
                           full_parts: list[str]):
        """Stream the Claude Code response into the sentence queue."""
        buf = SentenceBuffer()
        played_filler = False
        got_text_since_tool = False

        gen = self.llm.stream(text, continuation_hint=continuation_hint)
        try:
            async for event in gen:
                if self._cancel.is_set():
                    break

                if event.type == LLMEventType.TEXT_DELTA:
                    got_text_since_tool = True
                    self._thinking_wanted = False
                    full_parts.append(event.data)
                    for sentence in buf.feed(event.data):
                        await self._emit(sentence, sentence_queue)

                elif event.type == LLMEventType.TOOL_START:
                    tool_name = event.data
                    click.echo(click.style(
                        f"  [Using tool: {tool_name}]", fg="magenta", dim=True,
                    ))
                    # Flush any remaining text the agent said before this tool
                    remaining = buf.flush()
                    if remaining:
                        await self._emit(remaining, sentence_queue)
                    # If the agent didn't narrate before the tool, play a
                    # filler (audio only — not shown in the transcript).
                    if not played_filler and not got_text_since_tool:
                        filler = random.choice(FILLER_PHRASES)
                        click.echo(click.style(f"  [{filler}]", fg="cyan", dim=True))
                        await sentence_queue.put(filler)
                        played_filler = True
                    self._thinking_wanted = True

                elif event.type == LLMEventType.TOOL_END:
                    click.echo(click.style("  [Tool finished]", fg="magenta", dim=True))
                    played_filler = False
                    got_text_since_tool = False

                elif event.type == LLMEventType.RESPONSE_DONE:
                    remaining = buf.flush()
                    if remaining:
                        await self._emit(remaining, sentence_queue)
        finally:
            # Closing the generator kills the claude subprocess on barge-in.
            await gen.aclose()
