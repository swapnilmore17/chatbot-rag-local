"""Load documents from DATA_DIR, chunk, embed with Ollama, persist to Chroma."""

from __future__ import annotations

import chromadb
from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

from chatbot_rag.engine import configure_models
from chatbot_rag.settings import (
    CHROMA_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
)


def run_ingest() -> int:
    configure_models()

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {DATA_DIR}")

    reader = SimpleDirectoryReader(
        input_dir=str(DATA_DIR),
        recursive=True,
    )
    documents = reader.load_data()
    if not documents:
        raise ValueError(
            f"No documents found under {DATA_DIR}. Add .md, .txt, or .pdf files and retry."
        )

    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = chroma_client.get_or_create_collection(COLLECTION_NAME)

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=Settings.embed_model,
        transformations=[splitter],
        show_progress=True,
    )

    print(
        f"Ingested {len(documents)} file(s) into Chroma at {CHROMA_PATH} "
        f"(collection={COLLECTION_NAME})."
    )
    return 0
