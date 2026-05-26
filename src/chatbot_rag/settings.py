"""Paths and hyperparameters (override with environment variables)."""

from __future__ import annotations

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("CHATBOT_RAG_DATA_DIR", _PROJECT_ROOT / "data" / "docs"))
CHROMA_PATH = Path(os.environ.get("CHATBOT_RAG_CHROMA_PATH", _PROJECT_ROOT / "storage" / "chroma"))
COLLECTION_NAME = os.environ.get("CHATBOT_RAG_COLLECTION", "chatbot_rag")

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_LLM = os.environ.get("OLLAMA_MODEL", "llama3.2")
OLLAMA_EMBED = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")

CHUNK_SIZE = int(os.environ.get("CHATBOT_RAG_CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.environ.get("CHATBOT_RAG_CHUNK_OVERLAP", "64"))
SIMILARITY_TOP_K = int(os.environ.get("CHATBOT_RAG_TOP_K", "5"))

CHAT_MEMORY_TOKEN_LIMIT = int(os.environ.get("CHATBOT_RAG_MEMORY_TOKENS", "3900"))
