"""Redaction before anything leaves the machine. Always on, never optional.

Secrets that look like keys or tokens are replaced by [REDACTED], the value
of a KEY=VALUE line whose name says it is secret is replaced (the name
stays, so the teacher still sees what the line was), and the user's home
folder becomes ~ (the secret patterns live in songe/redact.py, shared with
what Songe keeps locally). Redaction errs on the side of removing too much: a lost
token costs the teacher a little context, a leaked one costs the user.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..redact import MARK, redact_secrets

__all__ = ["MARK", "home_paths", "redact", "redact_value"]


def home_paths(home: str | None = None) -> list[str]:
    """The spellings of the home folder to hide, longest first."""
    home = home if home is not None else str(Path.home())
    if not home or home in {"/", "\\"}:
        return []
    found = {home.rstrip("/\\")}
    found.add(home.replace("\\", "/").rstrip("/"))
    found.add(home.replace("/", "\\").rstrip("\\"))
    try:
        found.add(os.path.realpath(home).rstrip("/\\"))
    except OSError:
        pass
    return sorted((h for h in found if len(h) > 1), key=len, reverse=True)


def redact(text: str, home: str | None = None) -> str:
    """The text with secrets replaced by [REDACTED] and the home folder by ~."""
    if not isinstance(text, str) or not text:
        return text
    text = redact_secrets(text)
    for path in home_paths(home):
        # Only whole path components: /Users/ann, not /Users/anna.
        text = re.sub(re.escape(path) + r"(?=[/\\\s\"'`:;,)\]}]|$)", "~", text)
    return text


def redact_value(value, home: str | None = None):
    """Every string inside messages, tool calls and their arguments."""
    if isinstance(value, str):
        return redact(value, home)
    if isinstance(value, list):
        return [redact_value(v, home) for v in value]
    if isinstance(value, dict):
        return {k: redact_value(v, home) for k, v in value.items()}
    return value
