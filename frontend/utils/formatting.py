"""Values formatted for display."""

import math


def fmt_seconds(seconds):
    """850 ms, 4.2 s, 3m 07s; "—" when unknown."""
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return "—"
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}m {rest:02d}s"


def money(text):
    """Escape $ so Streamlit's markdown doesn't render a $...$ pair as maths."""
    return str(text).replace("$", "\\$")
