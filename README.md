# Local vector-RAG chatbot

A small **CLI-first** chatbot that runs on your machine: documents are chunked, embedded with **Ollama**, stored in **Chroma**, and retrieved at query time with **LlamaIndex**. Optional **ReAct** mode exposes retrieval as a tool so the model can search more than once per answer.

## Prerequisites

1. **Python 3.10+**
2. **[Ollama](https://ollama.com)** installed and running (default URL: `http://127.0.0.1:11434`)

Pull models once (adjust names if you prefer others):

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

## Setup

```bash
cd /path/to/chatbot-rag
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

## Usage

1. Put **Markdown, plain text, or PDF** files under [`data/docs/`](data/docs/).

2. **Ingest** (rebuilds the Chroma collection each time):

   ```bash
   python -m chatbot_rag ingest
   ```

3. **Chat** — standard RAG (retrieve + context chat):

   ```bash
   python -m chatbot_rag chat
   ```

4. **Agentic RAG** — ReAct agent with a `knowledge_base` retrieval tool:

   ```bash
   python -m chatbot_rag chat --agent
   ```

Use `exit` or `quit` to leave the REPL, or press Ctrl+D / Ctrl+C.

### Environment overrides

| Variable | Default | Purpose |
|----------|---------|---------|
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama API |
| `OLLAMA_MODEL` | `llama3.2` | Chat model |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `CHATBOT_RAG_DATA_DIR` | `<project>/data/docs` | Document folder |
| `CHATBOT_RAG_CHROMA_PATH` | `<project>/storage/chroma` | Chroma persistence |
| `CHATBOT_RAG_CHUNK_SIZE` | `512` | Chunk size (characters, SentenceSplitter) |
| `CHATBOT_RAG_CHUNK_OVERLAP` | `64` | Chunk overlap |
| `CHATBOT_RAG_TOP_K` | `5` | Retrieved chunks per query |

The Chroma database path is gitignored; run `ingest` again after changing documents.

## Adding a web UI later

Keep `engine.py` as the single place that builds the index and chat engine. A **Streamlit** or **Gradio** app can import `load_index`, `build_context_chat_engine`, and optionally `build_react_agent` from the same package without duplicating RAG logic.

## Project layout

- `src/chatbot_rag/settings.py` — paths and hyperparameters
- `src/chatbot_rag/ingest.py` — directory ingestion into Chroma
- `src/chatbot_rag/engine.py` — Ollama models, index load, context chat engine
- `src/chatbot_rag/agent.py` — ReAct agent + `QueryEngineTool`
- `src/chatbot_rag/cli.py` — Typer CLI
