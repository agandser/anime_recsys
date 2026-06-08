"""Text normalization helpers for API display fields."""

from __future__ import annotations

from html import unescape


def clean_display_text(value: object) -> str:
    """Normalize HTML entities and common UTF-8 mojibake in MAL titles."""
    text = unescape(str(value))
    if any(marker in text for marker in ("â", "Ã", "\x98", "\x99")):
        try:
            text = text.encode("latin1").decode("utf-8")
        except UnicodeError:
            pass
    return unescape(text)
