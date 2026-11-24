"""Reading the JSON object a model was asked to reply with."""

import json
import re


def parse_json(text):
    """The first JSON object in a model's reply ({} if there is none or it doesn't parse)."""
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(match.group(0)) if match else {}
    except ValueError:
        return {}
