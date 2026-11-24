"""CSS of the Query/Prompt page (the shared part is in rag_pipeline/utils/rendering.py)."""

CHAT_CSS = """/* Title near the top: Streamlit leaves ~6rem above the page by default. */
/* Right panel: its own scroll bar, and it stays in view while the conversation scrolls.
   The whole column is sticky (its row is as tall as the conversation, so it has room).
   It ends above the pinned question bar (~300px), where the page's scroll area ends. */
[data-testid="stColumn"]:has(.st-key-ask_right_panel) {
    position: sticky; top: 3.9rem; align-self: flex-start;
    max-height: calc(100vh - 3.4rem - 300px); overflow-y: auto; overflow-x: hidden;
    padding-right: 6px; scrollbar-width: thin;
}
/* The small 🗑️ delete-index icon in the pipeline list. */
.st-key-ask_delete_index button { padding: 0 6px; min-height: 1.6rem; border: none; background: transparent; }
.st-key-ask_delete_index button:hover { background: #fdecec; }
/* The 📋 copy icon under each question. */
.rag-copy {
    background: transparent; border: 1px solid #c9d6ef; border-radius: 6px; cursor: pointer;
    font-size: 0.85rem; padding: 1px 6px; float: right; opacity: 0.75;
}
.rag-copy:hover { opacity: 1; background: #ffffff; }
/* Conversation: your questions on the right (avatar on the right), answers on the left. */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse; margin-left: auto; max-width: 80%; width: fit-content;
    background: #eef4ff; border-radius: 14px; padding: 8px 12px;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stChatMessageContent"] { text-align: right; }
"""
