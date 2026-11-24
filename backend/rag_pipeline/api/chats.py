"""Chat sessions of the Query/Prompt page, stored in MongoDB (rag_pipeline/chat/chat_store.py)."""

from typing import Optional

from fastapi import APIRouter

from rag_pipeline.chat import chat_store
from rag_pipeline.api.schemas import ChatRename
from utils.api_errors import call_or_http_error

router = APIRouter(prefix="/rag/chats", tags=["RAG pipeline: chat history"])


@router.get("")
def chat_sessions():
    """Chat sessions (projects), most recently used first."""
    return {"sessions": call_or_http_error(chat_store.list_sessions)}


@router.post("")
def new_chat_session(body: Optional[ChatRename] = None):
    """Start a session; named "Session <n>" unless a name is given."""
    return call_or_http_error(chat_store.create_session, body.name if body else None)


@router.delete("")
def delete_all_chat_sessions(confirm: bool = False):
    """
    Permanently delete the whole chat history: every session and every question.
    Needs ?confirm=true, so it can't happen by accident.
    """
    if not confirm:
        return call_or_http_error(_refuse)
    return call_or_http_error(chat_store.delete_all)


def _refuse():
    raise ValueError("This deletes the whole chat history and can't be undone: call it with ?confirm=true.")


@router.get("/{chat_id}")
def chat_session(chat_id: str):
    """A session with all its questions, answers, parameters and timings."""
    return call_or_http_error(chat_store.get_session, chat_id)


@router.delete("/{chat_id}")
def delete_chat_session(chat_id: str):
    """Permanently delete a session and all its questions."""
    return call_or_http_error(chat_store.delete_session, chat_id)


@router.patch("/{chat_id}")
def rename_chat_session(chat_id: str, body: ChatRename):
    """Rename a session (project) at any time."""
    return call_or_http_error(chat_store.rename_session, chat_id, body.name)
