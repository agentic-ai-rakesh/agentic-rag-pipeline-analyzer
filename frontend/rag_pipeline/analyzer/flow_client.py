"""POST /rag/flow: the analyzer's one API call."""

import json

import requests
import streamlit as st

from utils.api_client import API_URL

FLOW_URL = f"{API_URL}/rag/flow"


def call_flow(action, step=None, params=None, upload=None, stepwise=False):
    """POST /rag/flow; stores the new state, or shows the API's error."""
    data = {"action": action, "params": json.dumps(params or {})}
    if action != "start":
        data["session_id"] = st.session_state.flow["session_id"]
    if step:
        data["step"] = step
    if stepwise:  # source with auto_run: run only the source; auto_step runs the rest
        data["stepwise"] = "true"
    files = {"file": (upload.name, upload.getvalue(), upload.type or "application/octet-stream")} \
        if upload is not None else None
    try:
        response = requests.post(FLOW_URL, data=data, files=files, timeout=600)
    except requests.RequestException as exc:
        st.session_state.flow_error = f"Cannot reach the API at {API_URL}: {exc}"
        return
    if action == "end":  # 204, no body
        return
    if response.status_code == 404 and action != "start":
        # The API restarted or the session expired: begin again.
        st.session_state.flow_error = "Your session expired (the API may have restarted). Starting over."
        call_flow("start")
        return
    if not response.ok:
        try:
            st.session_state.flow_error = response.json()["detail"]
        except (ValueError, KeyError):
            st.session_state.flow_error = response.text
        return
    st.session_state.flow = response.json()
    st.session_state.flow_error = ""
    st.session_state.pop("force_recommended", None)
    # New form version: widgets start from the defaults the API just sent.
    st.session_state.form_version = st.session_state.get("form_version", 0) + 1
