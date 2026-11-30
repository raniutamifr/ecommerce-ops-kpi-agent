"""The .env file must win over empty shell variables, and the key must never be printed."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opsagent import config  # noqa: E402

FAKE = "AIza" + "x" * 35


def test_env_file_overrides_empty_shell_variable(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(f"LLM_PROVIDER=gemini\nGEMINI_API_KEY={FAKE}\n")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    assert config.load_env(env)
    assert config.gemini_key() == FAKE


def test_placeholder_is_treated_as_missing(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "your-key-here")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert config.gemini_key() is None


def test_status_shows_length_not_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE)
    s = config.key_status()
    assert FAKE not in s and str(len(FAKE)) in s
