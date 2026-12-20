"""Minimal .env reader (KEY=value per line)."""
import os
from pathlib import Path


def load_env():
    root = Path(__file__).resolve().parent
    for path in (root / ".env", root.parent / ".env"):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and value.strip() and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
    for canonical, alias in (("GROQ_API_KEY", "groq_api"), ("HF_TOKEN", "hugging_face")):
        if os.getenv(alias):
            os.environ.setdefault(canonical, os.environ[alias])
