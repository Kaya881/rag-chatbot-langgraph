# 🤖 RAG Chatbot with LangGraph Agent

A production-style conversational AI system combining Retrieval-Augmented Generation (RAG), multi-tool agentic capabilities, human-in-the-loop safety controls, and voice input — built with LangGraph, LangChain, Streamlit, and ChromaDB.

## Features

- **Agentic tool-calling**: weather lookup, calculator, web search, calendar event creation, email sending, design template links, and internal knowledge base search
- **Semantic RAG pipeline**: documents are chunked using embedding-based semantic chunking (not fixed-size), embedded via Nomic Embed Text (Ollama), and stored in ChromaDB
- **Multi-pattern agent architecture**:
  - **Routing** — classifies queries as simple vs. complex
  - **Orchestrator-Workers + Parallelization** — complex queries are dynamically broken into sub-questions, answered in parallel, then synthesized
  - **Prompt Chaining** — sequential synthesis of parallel worker results
  - **Evaluator-Optimizer** — a self-critique loop that retries weak answers before finalizing
- **Human-in-the-loop safety**: sensitive actions (e.g. sending email) pause execution and require explicit human approval before proceeding
- **Fault tolerance**: SQLite-backed checkpointing means conversations can resume after a crash or restart, without losing state
- **Voice input**: WhatsApp-style voice messages, transcribed via WhisperX, with playback support
- **Group chat**: multiple users can join the same room and interact with the assistant together
- **Observability**: full tracing and monitoring via LangSmith

## Architecture
START → master_router → [simple: agent ↔ tools] or [complex: orchestrator → parallel workers → synthesize]
↓ ↓
human_approval (sensitive tools) evaluator (quality check, retry loop)
↓ ↓
finalize ← ← ← ← ← ← ← ← ← ← ← ← ←


## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph |
| LLM Framework | LangChain |
| Primary LLM | Groq (Llama 3.3 70B) |
| Fallback LLM | Google Gemini |
| Embeddings | Nomic Embed Text (via Ollama) |
| Vector Store | ChromaDB |
| UI | Streamlit |
| Voice Transcription | WhisperX |
| Email (dev/testing) | Mailtrap SMTP sandbox |
| Observability | LangSmith |
| Persistence | SQLite (checkpoints + chat history) |

## Setup

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com) installed locally
- API keys: [Groq](https://console.groq.com), [Google AI Studio](https://aistudio.google.com), [LangSmith](https://smith.langchain.com)
- [Mailtrap](https://mailtrap.io) account (for email testing sandbox)

### Installation

```bash
git clone https://github.com/<Kaya881>/rag-chatbot-langgraph.git
cd rag-chatbot-langgraph

pip install -r requirements.txt

ollama pull nomic-embed-text
```

### Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

### Ingest your data

Place documents (PDF/TXT/CSV) in `data/raw/`, then run:

```bash
python ingest.py
```

### Run the chatbot

```bash
streamlit run app.py
```

### Run the agentic patterns demo (optional)

A standalone playground for exploring Prompt Chaining, Routing, Parallelization, Orchestrator-Workers, and Evaluator-Optimizer independently:

```bash
streamlit run patterns_demo.py
```

## Project Structure
rag_chatbot/
├── app.py # Main Streamlit chatbot interface
├── patterns_demo.py # Standalone demo of agentic design patterns
├── ingest.py # One-time data ingestion pipeline
├── test_checkpointer.py # Standalone script to verify checkpointer persistence
├── src/
│ ├── config.py # Centralized configuration
│ ├── ingestion/ # Document loading, chunking, embeddings
│ ├── vectorstore/ # ChromaDB wrapper
│ ├── llm/ # LLM provider setup
│ ├── tools/ # Agent tools (weather, calculator, email, etc.)
│ ├── voice/ # WhisperX transcription bridge
│ ├── db/ # SQLite chat history
│ ├── graph/ # LangGraph state, nodes, and graph assembly
│ └── patterns/ # Standalone agentic pattern implementations

## Key Design Decisions

- **LLM never executes sensitive actions directly.** The LLM only decides *what* to do and generates structured tool-call instructions; deterministic Python code performs the actual action (e.g. sending an email via SMTP). This separation is what makes the human-in-the-loop approval step possible.
- **Checkpointing is required for human-in-the-loop.** LangGraph's `interrupt()` pauses execution and persists state via a SQLite checkpointer; approval/denial resumes the graph exactly where it left off.
- **Routing before depth.** Simple queries skip the heavier orchestrator-workers pipeline entirely, keeping response times low for everyday requests.

## License

MIT