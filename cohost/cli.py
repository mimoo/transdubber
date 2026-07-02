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
@click.option("--stt", "stt_backend", type=click.Choice(["groq", "elevenlabs"]),
              default="groq", help="STT backend to use")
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
@click.option("--quick-model", default="claude-haiku-4-5-20251001",
              help="Model for the quick-react classifier")
@click.option("--vad", is_flag=True, help="Open-mic mode: start recording on speech (no key press)")
@click.option("--mic", default=None, type=int, help="Input device index (see --list-devices)")
@click.option("--list-voices", is_flag=True, help="List voices for selected backend")
@click.option("--list-devices", is_flag=True, help="List audio input devices")
def main(tts_backend, stt_backend, voice, model, language, cwd, speed, key, no_tts, sfx,
         system_prompt, transcript, gui, llm_model, quick_model, vad, mic,
         list_voices, list_devices):
    """Live voice co-host agent. Hold SPACE to talk, release to send."""
    if list_devices:
        _list_devices()
        return
    if list_voices:
        _list_voices(tts_backend)
        return

    from .audio import AudioPlayer
    from .llm import ClaudeLLM
    from .personalities import (
        DEFAULT_PERSONALITY,
        PERSONALITIES,
        build_personalities_for_voice,
    )
    from .preferences import load as load_prefs, save as save_prefs
    from .session import CohostSession
    from .stt import create_stt
    from .tts import NullTTS, create_tts

    # Load saved preferences (GUI choices from last session)
    prefs = load_prefs()

    # Resolve explicit custom system prompt (if any)
    prompt_text = None
    has_custom_system_prompt = False
    if system_prompt:
        has_custom_system_prompt = True
        if system_prompt.startswith("@"):
            prompt_text = Path(system_prompt[1:]).read_text().strip()
        else:
            prompt_text = system_prompt

    # Apply saved personality (only when no explicit --system-prompt)
    saved_personality = prefs.get("personality", DEFAULT_PERSONALITY)
    if saved_personality not in PERSONALITIES:
        saved_personality = DEFAULT_PERSONALITY
    if not has_custom_system_prompt:
        _, prompt_text = PERSONALITIES[saved_personality]

    # Apply saved voice (CLI flag overrides saved pref)
    if not voice and prefs.get("voice"):
        voice = prefs.get("voice")

    # Apply saved open-mic preference (CLI flag turns it on explicitly)
    vad_enabled = vad or bool(prefs.get("vad", False))

    # Apply saved mic (CLI flag overrides saved pref)
    saved_mic_name = prefs.get("mic_name")
    if mic is None and saved_mic_name:
        try:
            import sounddevice as sd
            for i, dev in enumerate(sd.query_devices()):
                if dev["max_input_channels"] > 0 and dev["name"] == saved_mic_name:
                    mic = i
                    break
        except Exception:
            pass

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
        from .sfx import DEFAULT_EFFECTS, SoundEffects
        click.echo("Initializing sound effects...")
        sfx_engine = SoundEffects()
        click.echo(click.style("  Pre-loading SFX (this may take a moment)...", dim=True))
        sfx_engine.preload(DEFAULT_EFFECTS)
        click.echo(click.style(f"  Cached {len(DEFAULT_EFFECTS)} effects", dim=True))

    if not has_custom_system_prompt:
        startup_personalities = build_personalities_for_voice(tts.get_current_voice())
        _, prompt_text = startup_personalities[saved_personality]

    stt = create_stt(stt_backend, language=language)
    llm = ClaudeLLM(cwd=cwd, system_prompt=prompt_text, model=llm_model)
    player = AudioPlayer()

    if gui:
        from .audio import GUIAudioRecorder
        from .gui import run_gui

        current_personality_key = saved_personality
        using_personality_prompt = not has_custom_system_prompt
        current_personalities = PERSONALITIES
        recorder_holder: dict = {}

        def session_factory(press_event, release_event, stop_event,
                            update_status, update_level, get_device, append_chat,
                            start_chat_stream, append_chat_stream, end_chat_stream,
                            on_mouth=None):
            recorder = GUIAudioRecorder(
                press_event, release_event,
                on_status=update_status, on_level=update_level,
                get_device=get_device,
                vad=vad_enabled,
            )
            recorder_holder["recorder"] = recorder
            if on_mouth:
                player.on_amplitude = on_mouth
            session = CohostSession(
                stt, tts, llm, recorder, player,
                sfx=sfx_engine, transcript_path=transcript,
                on_status=update_status,
                stop_event=stop_event,
                on_chat=append_chat,
                on_chat_start=start_chat_stream,
                on_chat_append=append_chat_stream,
                on_chat_end=end_chat_stream,
                quick_model=quick_model,
            )
            return session.run()

        def on_vad_change(enabled):
            recorder = recorder_holder.get("recorder")
            if recorder:
                recorder.set_vad(enabled)
            save_prefs({"vad": enabled})

        def on_personality_change(key):
            nonlocal current_personality_key, using_personality_prompt
            current_personality_key = key
            _, prompt = current_personalities[key]
            llm.set_system_prompt(prompt)
            using_personality_prompt = True
            save_prefs({"personality": key})

        def on_voice_change(voice_id, voice_name=None):
            nonlocal current_personalities
            tts.set_voice(voice_id)
            current_personalities = build_personalities_for_voice(voice_id, voice_name)
            if using_personality_prompt:
                _, prompt = current_personalities[current_personality_key]
                llm.set_system_prompt(prompt)
            save_prefs({"voice": voice_id})
            return current_personalities, current_personality_key

        def on_mic_change(device_name):
            save_prefs({"mic_name": device_name})

        def on_new_conversation():
            llm.reset()

        click.echo(click.style("Co-Host Agent", fg="cyan", bold=True) + " (GUI mode)")
        click.echo(click.style("  Loading voices...", dim=True))
        voice_list = tts.get_voices()
        voice_name_by_id = {vid: name for vid, name in voice_list}
        current_voice_id = tts.get_current_voice()
        current_voice_name = voice_name_by_id.get(current_voice_id)
        current_personalities = build_personalities_for_voice(
            current_voice_id, current_voice_name,
        )
        if using_personality_prompt:
            _, prompt = current_personalities[current_personality_key]
            llm.set_system_prompt(prompt)
        click.echo(click.style(f"  {len(voice_list)} voices available", dim=True))
        run_gui(
            session_factory,
            initial_device=mic,
            voices=voice_list,
            current_voice=tts.get_current_voice(),
            on_voice_change=on_voice_change,
            personalities=current_personalities,
            current_personality=current_personality_key,
            on_personality_change=on_personality_change,
            on_new_conversation=on_new_conversation,
            on_mic_change=on_mic_change,
            initial_chat=llm.ui_history(),
            initial_vad=vad_enabled,
            on_vad_change=on_vad_change,
        )
    else:
        from .audio import AudioRecorder

        recorder = AudioRecorder(key=key, device=mic, vad=vad_enabled)
        session = CohostSession(
            stt, tts, llm, recorder, player,
            sfx=sfx_engine, transcript_path=transcript,
            quick_model=quick_model,
        )

        click.echo(click.style("Co-Host Agent", fg="cyan", bold=True) + " ready!")
        mode = "text-only" if no_tts else tts_backend
        extras = []
        if sfx:
            extras.append("SFX on")
        if vad_enabled:
            extras.append("open mic")
        click.echo(click.style(
            f"  TTS: {mode} | Key: {key.upper()} | CWD: {cwd}"
            + (f" | {', '.join(extras)}" if extras else ""),
            dim=True,
        ))
        if transcript:
            click.echo(click.style(f"  Transcript: {transcript}", dim=True))
        asyncio.run(session.run())


def _list_devices():
    """List available audio input devices."""
    import sounddevice as sd
    click.echo("Audio input devices:")
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            default = " (default)" if i == sd.default.device[0] else ""
            click.echo(f"  {i:3d}  {dev['name']}{default}")
    click.echo(click.style("\nUse --mic <index> to select a device.", dim=True))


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
