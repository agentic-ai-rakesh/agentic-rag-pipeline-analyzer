"""Removing credentials from text before it is shown or sent to a model."""

import re

_SECRET = re.compile(r"(\w+://)[^/\s@]+@|(api[_-]?key|token|password|secret)\s*[=:]\s*\S+", re.I)


def redact_secrets(text):
    """`mongodb://user:pass@host` → `mongodb://***@host`; `api_key=sk-...` → `api_key=***`."""
    return _SECRET.sub(lambda m: (m.group(1) + "***@") if m.group(1) else f"{m.group(2)}=***", str(text))
