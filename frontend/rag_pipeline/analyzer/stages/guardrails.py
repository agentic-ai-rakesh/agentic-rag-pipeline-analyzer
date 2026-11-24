"""Stage 6, Guardrails: the engine and its checks."""

import streamlit as st



def show_guardrails(result):
    if not result.get("enabled"):
        st.info("Guardrails are off: questions and results are not checked.")
        return
    st.markdown(f"**Engine:** {result['engine']} ({result['engine_status']}) · "
                f"warm-up {result['warm_up_seconds']} s")
    st.markdown("\n".join(f"- {check}" for check in result["active_checks"]))
