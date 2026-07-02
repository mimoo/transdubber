"""Tests for preference persistence."""
import cohost.preferences as prefs_mod


def test_save_and_load_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(prefs_mod, "_PREFS_PATH", tmp_path / "prefs.json")
    prefs_mod.save({"voice": "af_heart"})
    prefs_mod.save({"personality": "chill"})
    loaded = prefs_mod.load()
    assert loaded == {"voice": "af_heart", "personality": "chill"}


def test_save_merges_not_replaces(tmp_path, monkeypatch):
    monkeypatch.setattr(prefs_mod, "_PREFS_PATH", tmp_path / "prefs.json")
    prefs_mod.save({"voice": "af_heart", "vad": True})
    prefs_mod.save({"voice": "am_adam"})
    loaded = prefs_mod.load()
    assert loaded["voice"] == "am_adam"
    assert loaded["vad"] is True


def test_load_missing_file_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(prefs_mod, "_PREFS_PATH", tmp_path / "nope.json")
    assert prefs_mod.load() == {}


def test_load_corrupt_file_returns_empty(tmp_path, monkeypatch):
    path = tmp_path / "prefs.json"
    path.write_text("{not json")
    monkeypatch.setattr(prefs_mod, "_PREFS_PATH", path)
    assert prefs_mod.load() == {}
