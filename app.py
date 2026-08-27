"""
Streamlit chat interface: multi-user group chat, voice input (with replay),
streaming responses, and a tool-calling LangGraph agent.
"""

import logging
import os
import re
import uuid

import langchain_core.messages
import streamlit as st
from langgraph.errors import GraphInterrupt
from langgraph.types import Command

from src.config import config
from src.db.chat_db import add_message, create_room, get_messages, init_db, list_rooms
from src.graph.build_graph import build_agent_graph
from src.ingestion.chunker import semantic_chunk_documents
from src.ingestion.embeddings import get_embedding_model
from src.ingestion.loader import load_documents, save_uploaded_files
from src.llm.llm_provider import summarize_content
from src.vectorstore.chroma_store import build_vectorstore
from src.voice.transcriber import transcribe_audio

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("rag_chatbot.app")

mic_recorder = None
try:
    import importlib

    mic_recorder = importlib.import_module("streamlit_mic_recorder").mic_recorder
except ImportError:
    mic_recorder = None

st.set_page_config(page_title="Group RAG Chatbot", page_icon="💬", layout="wide")

init_db()

AUDIO_STORAGE_DIR = "audio_messages"
os.makedirs(AUDIO_STORAGE_DIR, exist_ok=True)


@st.cache_resource
def get_graph():
    return build_agent_graph()


graph = get_graph()


def clean_display_text(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"```.*?```", "", str(text), flags=re.DOTALL)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def is_email_like(content: str) -> bool:
    if not content:
        return False
    lowered = str(content).lower()
    return any(token in lowered for token in ["subject:", "from:", "to:", "reply", "dear ", "sincerely"]) or len(str(content)) > 800


def render_message_content(content: str, sender: str | None = None, subject: str | None = None) -> str:
    if not content:
        return ""
    content_text = clean_display_text(content)
    if is_email_like(content_text):
        try:
            summarized = summarize_content(content_text, sender=sender, subject=subject)
            return clean_display_text(summarized) or content_text[:800]
        except Exception as exc:
            logger.warning("Summarization failed for UI rendering: %s", exc)
            return clean_display_text(content_text[:800])
    return content_text


def extract_last_content(result) -> str:
    messages = result.get("messages", []) if isinstance(result, dict) else []
    for message in reversed(messages):
        content = getattr(message, "content", None)
        if content:
            return str(content)
    return ""


# ---------- Sidebar ----------
st.sidebar.title("💬 Chat Rooms")

if "user_name" not in st.session_state:
    st.session_state.user_name = ""
if "email_status" not in st.session_state:
    st.session_state.email_status = ""

st.session_state.user_name = st.sidebar.text_input(
    "Your name", value=st.session_state.user_name or "User"
)

rooms = list_rooms()
room_names = {r["room_name"]: r["room_id"] for r in rooms}

new_room_name = st.sidebar.text_input("Create a new room")
if st.sidebar.button("Create Room") and new_room_name:
    room_id = str(uuid.uuid4())[:8]
    create_room(room_id, new_room_name)
    st.rerun()

selected_room_name = st.sidebar.selectbox(
    "Select a room", options=list(room_names.keys()) if room_names else ["No rooms yet"]
)
current_room_id = room_names.get(selected_room_name)

if st.sidebar.button("🔍 Show Graph Structure"):
    try:
        graph_image = graph.get_graph().draw_mermaid_png()
        st.sidebar.image(graph_image, caption="LangGraph Agent Flow")
    except Exception as exc:
        st.sidebar.error(f"Could not render graph image: {exc}")
        st.sidebar.text(graph.get_graph().draw_ascii())

st.sidebar.markdown("---")
st.sidebar.write("Upload documents in the chat input area")

st.title(f"🤖 {selected_room_name if current_room_id else 'Create a room to start'}")

if not current_room_id:
    st.info("Create or select a room from the sidebar to start chatting.")
    st.stop()

if st.session_state.email_status:
    st.success(st.session_state.email_status)
    st.session_state.email_status = ""

# Document ingestion now handled inline in the chat input area.

# ---------- Human-in-the-loop approval UI ----------
# ---------- Human-in-the-loop approval UI ----------
pending = st.session_state.get("pending_approval")
if pending and pending["room_id"] == current_room_id:
    info = pending["info"]
    st.warning(
        f"⚠️ **Approval needed:** The assistant wants to call **{info['tool_name']}** "
        f"with these details: `{info['tool_args']}`"
    )
    col_approve, col_deny = st.columns(2)

    with col_approve:
        if st.button("✅ Approve"):
            try:
                with st.spinner("Processing approval..."):
                    result = graph.invoke(
                        Command(resume="approve"),
                        config={
                            "configurable": {"thread_id": current_room_id},
                            "metadata": {"user_name": st.session_state.user_name, "room_id": current_room_id},
                            "tags": [current_room_id],
                        },
                    )
                final_answer = extract_last_content(result)
                add_message(current_room_id, "assistant", "assistant", final_answer)
                st.session_state.pending_approval = None
                st.rerun()
            except Exception as e:
                st.error(f"Error during approval: {e}")
                import traceback
                st.code(traceback.format_exc())

    with col_deny:
        if st.button("❌ Deny"):
            try:
                with st.spinner("Processing denial..."):
                    result = graph.invoke(
                        Command(resume="deny"),
                        config={"configurable": {"thread_id": current_room_id}},
                    )
                final_answer = extract_last_content(result)
                add_message(current_room_id, "assistant", "assistant", final_answer)
                st.session_state.pending_approval = None
                st.rerun()
            except Exception as e:
                st.error(f"Error during denial: {e}")
                import traceback
                st.code(traceback.format_exc())

    st.stop()

# ---------- Display chat history ----------
history = get_messages(current_room_id)
for msg in history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            display_content = render_message_content(msg.get("content", ""), sender=msg.get("sender"))
            st.markdown(f"**{msg['sender']}:** {display_content}")
            if msg.get("audio_path") and os.path.exists(msg["audio_path"]):
                st.audio(msg["audio_path"])
        else:
            st.markdown(render_message_content(msg.get("content", "")))

# ---------- Input area ----------
col1, col2 = st.columns([5, 1])

with col1:
    # File uploader moved into the chat input area for ChatGPT-like UX
    uploaded_files = st.file_uploader(
        "Attach PDF, TXT or CSV files",
        type=["pdf", "txt", "csv"],
        accept_multiple_files=True,
        key="chat_uploader",
    )
    ingest_docs_inline = st.button("Upload & ingest files")
    text_input = st.chat_input("Write a message or ask a question (voice input below)", key="chat_input")

with col2:
    audio = None
    if mic_recorder is not None:
        audio = mic_recorder(
            start_prompt="🎤",
            stop_prompt="⏹️",
            just_once=True,
            key="voice_recorder",
        )

user_message = None
saved_audio_path = None

if text_input:
    user_message = text_input
elif audio and audio.get("bytes"):
    saved_audio_path = os.path.join(AUDIO_STORAGE_DIR, f"{uuid.uuid4()}.wav")
    with open(saved_audio_path, "wb") as f:
        f.write(audio["bytes"])

    with st.spinner("Transcribing voice message..."):
        user_message = transcribe_audio(saved_audio_path)

# If the user requested ingestion via the inline button, handle it now
if ingest_docs_inline and uploaded_files:
    with st.spinner("Saving and ingesting uploaded documents..."):
        try:
            saved_paths = save_uploaded_files(uploaded_files, config.RAW_DATA_DIR)
            documents = load_documents(config.RAW_DATA_DIR)
            if documents:
                embedding_model = get_embedding_model()
                chunks = semantic_chunk_documents(documents, embedding_model)
                build_vectorstore(chunks, embedding_model)
                st.success(f"Ingested {len(saved_paths)} files and updated the knowledge base.")
            else:
                st.warning("No documents were loaded from the uploaded files.")
        except Exception as exc:
            st.error(f"Document ingestion failed: {exc}")
            st.exception(exc)

# ---------- Process message through the agent graph, with streaming ----------
if user_message:
    # Quick dev-mode: detect explicit email requests in the user's message
    email_match = None
    try:
        import re as _re

        email_match = _re.search(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", user_message, _re.IGNORECASE)
    except Exception:
        email_match = None

    if email_match:
        # Show an immediate approval UI so you can test email delivery from the app.
        to_addr = email_match.group(0)
        st.warning(f"Email request detected for {to_addr}. Approve to send.")
        col_yes, col_no = st.columns([1, 1])
        with col_yes:
            if st.button("✅ Approve and send email"):
                # Use the existing tool interface to send email synchronously for testing.
                from src.tools.email_tool import send_email

                subject = "Email from chatbot"
                subj_match = _re.search(r"subject\s+([^,\n]+)", user_message, _re.IGNORECASE)
                if subj_match:
                    subject = subj_match.group(1).strip()

                body = user_message
                body_match = _re.search(r"body\s+(.+)$", user_message, _re.IGNORECASE)
                if body_match:
                    body = body_match.group(1).strip()

                result = send_email.invoke({"to_address": to_addr, "subject": subject, "body": body})
                add_message(current_room_id, st.session_state.user_name, "user", user_message, saved_audio_path)
                add_message(current_room_id, "assistant", "assistant", str(result))
                st.session_state.email_status = str(result)
                st.rerun()

        with col_no:
            if st.button("❌ Cancel email request"):
                add_message(current_room_id, st.session_state.user_name, "user", user_message, saved_audio_path)
                add_message(current_room_id, "assistant", "assistant", "Email request cancelled by user.")
                st.rerun()

        st.stop()

    add_message(current_room_id, st.session_state.user_name, "user", user_message, saved_audio_path)

    with st.chat_message("user"):
        st.markdown(f"**{st.session_state.user_name}:** {user_message}")
        if saved_audio_path:
            st.audio(saved_audio_path)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        streamed_text = ""

        lc_messages = []
        for msg in get_messages(current_room_id):
            if msg["role"] == "user":
                lc_messages.append(langchain_core.messages.HumanMessage(content=f"{msg['sender']}: {msg['content']}"))
            else:
                lc_messages.append(langchain_core.messages.AIMessage(content=msg["content"]))

        try:
            for chunk, _metadata in graph.stream(
                {
                    "messages": lc_messages,
                    "room_id": current_room_id,
                    "user_name": st.session_state.user_name,
                },
                config={"configurable": {"thread_id": current_room_id}},
                stream_mode="messages",
            ):
                if isinstance(chunk, langchain_core.messages.AIMessageChunk) and chunk.content:
                    streamed_text += chunk.content
                    placeholder.markdown(streamed_text + "▌")

            final_answer = clean_display_text(streamed_text) or "I’m ready to help with your next request."
            placeholder.markdown(final_answer)
        except GraphInterrupt as exc:
            payload = getattr(exc, "value", {}) or {}
            st.session_state.pending_approval = {
                "room_id": current_room_id,
                "info": {
                    "tool_name": payload.get("tool_name", "a sensitive action"),
                    "tool_args": payload.get("tool_args", {}),
                },
            }
            logger.info("Graph paused for approval: %s", payload)
            final_answer = "Approval is required before continuing."
            placeholder.markdown(final_answer)
            st.rerun()
        except Exception as exc:
            logger.exception("Graph execution failed")
            final_answer = f"Sorry, I ran into an issue: {exc}"
            placeholder.markdown(final_answer)

    add_message(current_room_id, "assistant", "assistant", final_answer)
    st.rerun()