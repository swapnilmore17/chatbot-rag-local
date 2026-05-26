"""LlamaIndex RAG: configure models, load index, chat."""

from __future__ import annotations

import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.chat_engine.types import BaseChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from chatbot_rag.settings import (
    CHAT_MEMORY_TOKEN_LIMIT,
    CHROMA_PATH,
    COLLECTION_NAME,
    OLLAMA_BASE_URL,
    OLLAMA_EMBED,
    OLLAMA_LLM,
    SIMILARITY_TOP_K,
)


def configure_models() -> None:
    Settings.llm = Ollama(
        model=OLLAMA_LLM,
        base_url=OLLAMA_BASE_URL,
        request_timeout=120.0,
    )
    Settings.embed_model = OllamaEmbedding(
        model_name=OLLAMA_EMBED,
        base_url=OLLAMA_BASE_URL,
    )


def _get_vector_store() -> ChromaVectorStore:
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    return ChromaVectorStore(chroma_collection=collection)


def index_has_vectors() -> bool:
    """Return True if the Chroma collection contains at least one row."""
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    try:
        col = chroma_client.get_collection(COLLECTION_NAME)
    except Exception:
        return False
    return col.count() > 0


def load_index() -> VectorStoreIndex:
    configure_models()
    vector_store = _get_vector_store()
    return VectorStoreIndex.from_vector_store(
        vector_store,
        embed_model=Settings.embed_model,
    )


def build_context_chat_engine(index: VectorStoreIndex) -> BaseChatEngine:
    memory = ChatMemoryBuffer.from_defaults(token_limit=CHAT_MEMORY_TOKEN_LIMIT)
    return index.as_chat_engine(
        chat_mode="context",
        memory=memory,
        system_prompt=(
            "You are a helpful assistant. Use the retrieved context when it is relevant. "
            "If the context does not contain enough information, say so and answer only "
            "from what is supported by the context."
        ),
        similarity_top_k=SIMILARITY_TOP_K,
    )
