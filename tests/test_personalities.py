"""Tests for personality presets and voice-gender name adaptation."""
from cohost.personalities import (
    DEFAULT_PERSONALITY,
    PERSONALITIES,
    build_personalities_for_voice,
    infer_voice_gender,
    personality_for_voice,
)


def test_default_personality_exists():
    assert DEFAULT_PERSONALITY in PERSONALITIES


def test_infer_voice_gender_from_kokoro_ids():
    assert infer_voice_gender("af_heart") == "female"
    assert infer_voice_gender("bf_emma") == "female"
    assert infer_voice_gender("am_adam") == "male"
    assert infer_voice_gender("bm_george") == "male"


def test_infer_voice_gender_from_name():
    assert infer_voice_gender("xyz", "Rachel (Female)") == "female"
    assert infer_voice_gender("xyz", "Josh - Male narrator") == "male"
    assert infer_voice_gender("xyz", "Mystery Voice") is None


def test_personality_name_adapts_to_voice_gender():
    _, prompt = personality_for_voice("cohost", voice_id="af_heart")
    assert "Your name is Ava." in prompt
    _, prompt = personality_for_voice("cohost", voice_id="am_adam")
    assert "Your name is Alex." in prompt


def test_personality_unchanged_when_gender_unknown():
    display, prompt = personality_for_voice("cohost", voice_id="mystery")
    assert (display, prompt) == PERSONALITIES["cohost"]


def test_build_personalities_covers_all_keys():
    built = build_personalities_for_voice("af_heart")
    assert set(built) == set(PERSONALITIES)


def test_no_markdown_in_voice_rules():
    # every personality must carry the TTS voice rules
    for _, prompt in PERSONALITIES.values():
        assert "VOICE RULES" in prompt
