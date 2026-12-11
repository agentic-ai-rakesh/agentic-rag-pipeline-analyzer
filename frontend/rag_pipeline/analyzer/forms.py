"""Draws the stage forms the API sends (fields as JSON), and the recommendation line."""

import contextlib

import streamlit as st

from rag_pipeline.utils.rendering import display

def is_shown(item, values):
    for other, allowed in (item.get("show_if") or {}).items():
        value = values.get(other)
        chosen = value if isinstance(value, list) else [value]
        if not any(v in allowed for v in chosen):
            return False
    return True


def use_recommended(step):
    """Button callback: redraw the form with the recommended values."""
    st.session_state.force_recommended = step
    st.session_state.form_version = st.session_state.get("form_version", 0) + 1


def show_recommendation(ask):
    """The advisor's recommended values in one line, with the reasons folded away."""
    rec = ask.get("recommendation") or {}
    if not rec.get("values"):
        return  # tips only: nothing to choose, so nothing to show
    chosen = " · ".join(f"{k.replace('_', ' ')} **{display(v)}**" for k, v in rec["values"].items())
    with st.container(border=True):
        st.markdown(f"⭐ **Recommended:** {chosen}")
        cols = st.columns([1.2, 1], vertical_alignment="center")
        cols[0].button("Use recommended", key=f"use_rec_{ask['step']}",
                       on_click=use_recommended, args=(ask["step"],))
        if rec.get("reasons") or rec.get("notes") or rec.get("signals"):
            with cols[1].expander("Why?"):
                for reason in rec.get("reasons", []):
                    st.markdown(f"- {reason}")
                for note in rec.get("notes", []):
                    st.caption(f"⚠️ {note}")
                if rec.get("signals"):
                    st.table([{"Measured": k, "Value": display(v)} for k, v in rec["signals"].items()])


PANEL_SUMMARY = ["search_mode", "top_k", "min_score", "requery", "reranker"]


def show_panel_summary(ask, prefix, values):
    """One line with the panel's main values, visible even when the panel is collapsed."""
    current = {}
    for item in ask["fields"]:
        if item.get("panel") and item["name"] in PANEL_SUMMARY:
            current[item["name"]] = st.session_state.get(f"{prefix}:{item['name']}", item.get("default"))
    if current:
        st.caption("Using: " + " · ".join(f"{k.replace('_', ' ')} **{display(v)}**"
                                          for k, v in current.items()))


def render_fields(ask):
    """Draw the API's form fields; returns (values, uploaded file)."""
    values, upload = {}, None
    prefix = f"{st.session_state.flow['session_id']}:{ask['step']}:{st.session_state.get('form_version', 0)}"
    recommended = (ask.get("recommendation") or {}).get("values", {})
    force = st.session_state.get("force_recommended") == ask["step"]
    panels = {}
    for item in ask["fields"]:
        if not is_shown(item, values):
            continue
        name, kind, label = item["name"], item["type"], item["label"]
        default, key = item.get("default"), f"{prefix}:{name}"
        if item.get("default_by"):
            (other, defaults), = item["default_by"].items()
            default = defaults.get(values.get(other), default)
            key += f":{values.get(other)}"  # a new widget when the other field changes
        if force and name in recommended:
            default = recommended[name]
        help_ = item.get("help")

        # Fields with a "panel" go in one collapsible expander (the recommendation goes there
        # too); the others, such as the highlighted question, stay always visible.
        panel = item.get("panel")
        if panel and panel not in panels:
            show_panel_summary(ask, prefix, values)
            panels[panel] = st.expander(f"⚙️ {panel}", expanded=False)
            with panels[panel]:
                show_recommendation(ask)
        with panels[panel] if panel else contextlib.nullcontext():
            if kind == "select":
                options = item["options"]
                choices = [o["value"] for o in options]
                labels = {o["value"]: o["label"] + (" ⭐ recommended" if o.get("recommended") else "")
                          for o in options}
                value = st.selectbox(label, choices, index=choices.index(default) if default in choices else 0,
                                     format_func=lambda v: labels[v], key=key, help=help_)
            elif kind == "multiselect":
                options = item.get("options", [])
                labels = {o["value"]: o["label"] + (" ⭐" if o.get("recommended") else "") for o in options}
                value = st.multiselect(label, list(labels), default=[v for v in default or [] if v in labels],
                                       format_func=lambda v: labels[v], key=key, help=help_)
            elif kind == "number":
                integer = item.get("integer")
                cast = int if integer else float
                value = st.number_input(label, min_value=cast(item["min"]) if "min" in item else None,
                                        max_value=cast(item["max"]) if "max" in item else None,
                                        value=cast(default), step=cast(item.get("step", 1)),
                                        key=key, help=help_)
            elif kind == "slider":
                cast = int if item.get("integer") else float
                value = st.slider(label, cast(item["min"]), cast(item["max"]), cast(default),
                                  cast(item.get("step", 1)), key=key, help=help_)
            elif kind == "checkbox":
                value = st.checkbox(label, value=bool(default), key=key, help=help_)
            elif kind == "textarea":
                value = st.text_area(label, value=default or "", placeholder=item.get("placeholder"),
                                     key=key, help=help_)
            elif kind == "file":
                upload = st.file_uploader(label, type=[ext.lstrip(".") for ext in item.get("accept", [])],
                                          key=key, help=help_)
                continue
            elif item.get("highlight"):
                # The main input (the question / prompt): a highlighted label above a tall box,
                # so a long prompt stays readable.
                st.markdown(f'<div class="rag-highlight">💬 {label}</div>', unsafe_allow_html=True)
                value = st.text_area(label, value=default or "", placeholder=item.get("placeholder"),
                                     key=key, help=help_, label_visibility="collapsed",
                                     height=150).strip()
            else:  # text
                # No on_change: a stage (including a search) runs only when its button is clicked.
                value = st.text_input(label, value=default or "", placeholder=item.get("placeholder"),
                                      key=key, help=help_)
            values[name] = value
    return values, upload
