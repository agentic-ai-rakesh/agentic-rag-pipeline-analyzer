"""
Form helpers of the analyzer stages. Form fields are plain dicts, so any UI
(Streamlit here, React later) can render them:
    {"name", "label", "type", "default", "help", "required",
     "options": [{"value", "label", "help"}],      # select / multiselect
     "min", "max", "step",                          # number / slider
     "accept": [".pdf", ".docx"],                   # file
     "show_if": {"other_field": [values]},          # show only for these values
     "default_by": {"other_field": {value: default}}}  # default depends on another field
"""



from rag_pipeline.analyzer.session import FlowError


def form_field(name, label, type_, default=None, **extra):
    return {"name": name, "label": label, "type": type_, "default": default, **extra}


def form_options(mapping):
    return [{"value": value, "label": value, "help": help_} for value, help_ in mapping.items()]


def with_previous(fields, previous):
    """Pre-fill a form with the values the user submitted last time."""
    for item in fields:
        if item["name"] in previous and item["type"] != "file":
            item["default"] = previous[item["name"]]
            item.pop("default_by", None)
    return fields


def _shown(item, values):
    for other, allowed in (item.get("show_if") or {}).items():
        value = values.get(other)
        chosen = value if isinstance(value, list) else [value]
        if not any(v in allowed for v in chosen):
            return False
    return True


def resolve_params(fields, params):
    """Fill missing params with defaults, drop hidden fields, coerce types."""
    values = {}
    for item in fields:  # first pass: fields other fields depend on
        value = params.get(item["name"], item.get("default"))
        if item["type"] == "checkbox":  # forms may send "true"/"false" strings
            value = value in (True, "true", "True", 1, "1", "on")
        values[item["name"]] = value
    for item in fields:
        name = item["name"]
        if name not in params and item.get("default_by"):
            (other, defaults), = item["default_by"].items()
            values[name] = defaults.get(values.get(other), item.get("default"))
    resolved = {}
    for item in fields:
        if not _shown(item, values) or item["type"] == "file":
            continue
        value = values[item["name"]]
        if item.get("required") and value in (None, "", []):
            raise FlowError(f"{item['label']} is required.")
        try:
            if item["type"] in ("number", "slider") and value is not None:
                value = float(value)
                if item.get("integer"):
                    value = int(value)
                if "min" in item and value < item["min"]:
                    raise FlowError(f"{item['label']} must be at least {item['min']}.")
                if "max" in item and value > item["max"]:
                    raise FlowError(f"{item['label']} must be at most {item['max']}.")
            elif item["type"] == "multiselect":
                value = list(value or [])
                allowed = [option["value"] for option in item.get("options", [])]
                unknown = [v for v in value if v not in allowed]
                if unknown:
                    raise FlowError(f"{item['label']}: unknown value(s) {', '.join(map(str, unknown))}.")
            elif item["type"] == "select" and item.get("options"):
                allowed = [option["value"] for option in item["options"]]
                if value not in allowed:
                    raise FlowError(f"{item['label']} must be one of: {', '.join(map(str, allowed))}.")
        except (TypeError, ValueError) as exc:
            if isinstance(exc, FlowError):
                raise
            raise FlowError(f"{item['label']} has an invalid value: {value!r}.") from exc
        resolved[item["name"]] = value
    return resolved
