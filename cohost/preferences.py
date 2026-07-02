"""Persist user preferences (voice, personality, mic) across sessions."""
import json
from pathlib import Path

_PREFS_PATH = Path.home() / ".config" / "cohost" / "preferences.json"


def load() -> dict:
    """Load saved preferences, returning empty dict on any failure."""
    try:
        return json.loads(_PREFS_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def save(prefs: dict):
    """Merge prefs into the saved file."""
    current = load()
    current.update(prefs)
    _PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
    _PREFS_PATH.write_text(json.dumps(current, indent=2) + "\n")
