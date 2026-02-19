"""CLI entry point for the co-host agent."""
import asyncio
from pathlib import Path

import click
from dotenv import load_dotenv

load_dotenv()


@click.command()
@click.option("--tts", "tts_backend", type=click.Choice(["kokoro", "elevenlabs"]),
              default="kokoro", help="TTS backend to use")
@click.option("--voice", default=None, help="Voice name/ID for TTS")
@click.option("--model", default=None, help="Kokoro model override")
@click.option("--language", default="en", help="STT language hint (e.g. 'en', 'fr')")
@click.option("--cwd", default=".", type=click.Path(exists=True),
              help="Working directory for Claude")
@click.option("--speed", default=1.0, type=float, help="TTS speed (Kokoro only)")
@click.option("--key", default="space", help="Push-to-talk key (e.g. 'space', 'ctrl_r', 'f5')")
@click.option("--no-tts", is_flag=True, help="Text-only mode, no audio playback")
@click.option("--sfx", is_flag=True, help="Enable sound effects (requires ELEVENLABS_API_KEY)")
@click.option("--system-prompt", default=None,
              help="Custom system prompt (prefix with @ to read from file)")
@click.option("--transcript", default=None, type=click.Path(),
              help="Path to write conversation transcript")
@click.option("--gui", is_flag=True, help="Floating window PTT (no accessibility permissions needed)")
@click.option("--llm-model", default=None, help="Claude model (e.g. 'haiku', 'sonnet')")
@click.option("--list-voices", is_flag=True, help="List voices for selected backend")
def main(tts_backend, voice, model, language, cwd, speed, key, no_tts, sfx,
         system_prompt, transcript, gui, llm_model, list_voices):
    """Live voice co-host agent. Hold SPACE to talk, release to send."""
    if list_voices:
        _list_voices(tts_backend)
        return

    from .audio import AudioPlayer
    from .llm import ClaudeLLM
    from .session import CohostSession
    from .stt import GroqSTT
    from .tts import NullTTS, create_tts

    # Resolve system prompt
    prompt_text = None
    if system_prompt:
        if system_prompt.startswith("@"):
            prompt_text = Path(system_prompt[1:]).read_text().strip()
        else:
            prompt_text = system_prompt

    # Build TTS
    if no_tts:
        tts = NullTTS()
    else:
        tts_kwargs = {}
        if tts_backend == "kokoro":
            if voice:
                tts_kwargs["voice"] = voice
            if model:
                tts_kwargs["model_name"] = model
            tts_kwargs["speed"] = speed
        elif tts_backend == "elevenlabs":
            if voice:
                tts_kwargs["voice_id"] = voice

        if tts_backend == "kokoro":
            click.echo("Loading Kokoro TTS model...")
        tts = create_tts(tts_backend, **tts_kwargs)

    # Build SFX
    sfx_engine = None
    if sfx:
        from .sfx import SoundEffects
        click.echo("Initializing sound effects...")
        sfx_engine = SoundEffects()

    stt = GroqSTT(language=language)
    llm = ClaudeLLM(cwd=cwd, system_prompt=prompt_text, model=llm_model)
    player = AudioPlayer()

    if gui:
        from .audio import GUIAudioRecorder
        from .gui import run_gui

        def session_factory(press_event, release_event, update_status):
            recorder = GUIAudioRecorder(
                press_event, release_event, on_status=update_status,
            )
            session = CohostSession(
                stt, tts, llm, recorder, player,
                sfx=sfx_engine, transcript_path=transcript,
                on_status=update_status,
            )
            return session.run()

        click.echo(click.style("Co-Host Agent", fg="cyan", bold=True) + " (GUI mode)")
        run_gui(session_factory)
    else:
        from .audio import AudioRecorder

        recorder = AudioRecorder(key=key)
        session = CohostSession(
            stt, tts, llm, recorder, player,
            sfx=sfx_engine, transcript_path=transcript,
        )

        click.echo(click.style("Co-Host Agent", fg="cyan", bold=True) + " ready!")
        mode = "text-only" if no_tts else tts_backend
        extras = []
        if sfx:
            extras.append("SFX on")
        click.echo(click.style(
            f"  TTS: {mode} | Key: {key.upper()} | CWD: {cwd}"
            + (f" | {', '.join(extras)}" if extras else ""),
            dim=True,
        ))
        if transcript:
            click.echo(click.style(f"  Transcript: {transcript}", dim=True))
        asyncio.run(session.run())


def _list_voices(backend: str):
    """List voices for the given backend."""
    if backend == "kokoro":
        from .tts import KokoroTTS
        click.echo("Kokoro voices:")
        KokoroTTS.list_voices()
    elif backend == "elevenlabs":
        from .tts import ElevenLabsTTS
        click.echo("ElevenLabs voices:")
        el = ElevenLabsTTS()
        el.list_voices()
