"""Configuration: read settings from <repo>/.env.

`.env` values override variables that are already set in the shell. This matters when a shell has an
*empty* GEMINI_API_KEY (e.g. after `export GEMINI_API_KEY=`): without override=True, python-dotenv keeps the
empty value and the key in .env is never read.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLACEHOLDERS = {"", "your-key-here", "changeme"}


def load_env(path: str | Path | None = None) -> bool:
    """Load .env (default: repository root) and override existing variables. Returns True if a file was read."""
    p = Path(path) if path else ROOT / ".env"
    try:
        from dotenv import load_dotenv
    except ImportError:
        return False
    return bool(p.exists() and load_dotenv(p, override=True))


def gemini_key() -> str | None:
    """The Gemini API key, or None if it is missing or still the placeholder from .env.example."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        v = (os.getenv(name) or "").strip().strip('"').strip("'")
        if v not in PLACEHOLDERS:
            return v
    return None


def key_status() -> str:
    """Human-readable status that never reveals the key itself."""
    k = gemini_key()
    return f"GEMINI_API_KEY loaded ({len(k)} characters)" if k else "GEMINI_API_KEY not set"
